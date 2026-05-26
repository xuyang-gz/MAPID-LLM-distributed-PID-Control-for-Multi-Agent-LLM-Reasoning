from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List

import yaml

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from analyze_pid_trace import analyze_pid_trace
from summarize_results import (
    summarize_result_file,
    write_summary_csv,
    write_summary_jsonl,
)


def _load_yaml(path: Path) -> Dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding='utf-8')) or {}


def _dump_yaml(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
        encoding='utf-8',
    )


def _merge_dict(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = _merge_dict(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _build_run_config(
    base_config_path: Path,
    overrides: Dict[str, Any],
    result_path: Path,
    pid_log_path: Path,
) -> Dict[str, Any]:
    config = _load_yaml(base_config_path)
    config = _merge_dict(config, overrides)
    if overrides.get('llm'):
        for agent in config.get('agents', []):
            if isinstance(agent, dict):
                agent['model'] = overrides['llm']
    output = dict(config.get('output', {}))
    output['format'] = output.get('format', 'jsonl')
    output['file_path'] = str(result_path)
    config['output'] = output

    pid = dict(config.get('pid', {}))
    if pid:
        pid['log_path'] = str(pid_log_path)
    config['pid'] = pid
    return config


def _run_single_config(
    config_path: Path,
    repo_root: Path,
) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, '-m', 'marble.main', '--config_path', str(config_path)]
    env = dict(os.environ)
    existing_pythonpath = env.get('PYTHONPATH', '')
    env['PYTHONPATH'] = (
        str(repo_root)
        if not existing_pythonpath
        else str(repo_root) + os.pathsep + existing_pythonpath
    )
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace',
        check=False,
        cwd=str(repo_root),
        env=env,
    )


def _row_from_run(run: Dict[str, Any], result_path: Path, pid_log_path: Path) -> Dict[str, Any]:
    return {
        'run_name': run['name'],
        'model': run.get('model', ''),
        'method': run.get('method', ''),
        'seed': run.get('seed', ''),
        'scenario': run.get('scenario', ''),
        'status': run['status'],
        'config_path': run['resolved_config_path'],
        'result_path': str(result_path),
        'task': run.get('task', ''),
        'coordination_mode': run.get('coordination_mode', ''),
        'iteration_count': run.get('iteration_count'),
        'token_usage': run.get('token_usage'),
        'planning_score_mean': run.get('planning_score_mean'),
        'communication_score_mean': run.get('communication_score_mean'),
        'pid_enabled': run.get('pid_enabled'),
        'reference_sync': run.get('reference_sync', ''),
        'pid_trace_path': str(pid_log_path),
        'pid_analysis_round_csv': run.get('pid_analysis_round_csv', ''),
        'pid_analysis_summary_json': run.get('pid_analysis_summary_json', ''),
        'final_mean_error_norm': run.get('final_mean_error_norm'),
        'final_mean_tracking_error_norm': run.get('final_mean_tracking_error_norm'),
        'final_control_consensus_gap': run.get('final_control_consensus_gap'),
        'final_reference_consensus_gap': run.get('final_reference_consensus_gap'),
        'mean_local_score_variance': run.get('mean_local_score_variance'),
        'error_norm_reduction': run.get('error_norm_reduction'),
        'tracking_error_reduction': run.get('tracking_error_reduction'),
        'bounded_error_proxy': run.get('bounded_error_proxy'),
        'consensus_improved': run.get('consensus_improved'),
        'reference_consensus_improved': run.get('reference_consensus_improved'),
        'stable_and_convergent_proxy': run.get('stable_and_convergent_proxy'),
        'final_summary_length': run.get('final_summary_length'),
        'final_continue_simulation': run.get('final_continue_simulation'),
        'code_quality_instruction_following': run.get(
            'code_quality_instruction_following'
        ),
        'code_quality_executability': run.get('code_quality_executability'),
        'code_quality_consistency': run.get('code_quality_consistency'),
        'code_quality_quality': run.get('code_quality_quality'),
        'task_evaluation_json': run.get('task_evaluation_json', ''),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run a batch of MARBLE experiments.')
    parser.add_argument(
        '--manifest',
        type=str,
        required=True,
        help='YAML manifest describing the experiment runs.',
    )
    parser.add_argument(
        '--batch_name',
        type=str,
        default='batch_run',
        help='Folder name under result/experiments/.',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest).resolve()
    manifest = _load_yaml(manifest_path)
    runs: List[Dict[str, Any]] = manifest.get('runs', [])
    if not runs:
        raise ValueError(f'No runs found in manifest: {manifest_path}')

    repo_root = Path(__file__).resolve().parents[2]
    batch_root = repo_root / 'result' / 'experiments' / args.batch_name
    config_root = batch_root / 'configs'
    output_root = batch_root / 'outputs'
    log_root = batch_root / 'logs'
    summary_csv = batch_root / 'summary.csv'
    summary_jsonl = batch_root / 'summary.jsonl'
    resolved_manifest_path = batch_root / 'resolved_manifest.yaml'

    config_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)

    summarized_rows: List[Dict[str, Any]] = []
    resolved_runs: List[Dict[str, Any]] = []

    for index, run in enumerate(runs, start=1):
        name = str(run['name'])
        base_config = (manifest_path.parent / run['base_config']).resolve()
        overrides = dict(run.get('overrides', {}))
        result_path = output_root / f'{index:02d}_{name}.jsonl'
        pid_log_path = log_root / f'{index:02d}_{name}_pid_trace.jsonl'
        pid_round_csv_path = log_root / f'{index:02d}_{name}_pid_round_metrics.csv'
        pid_summary_json_path = log_root / f'{index:02d}_{name}_pid_analysis.json'
        resolved_config_path = config_root / f'{index:02d}_{name}.yaml'

        config = _build_run_config(
            base_config_path=base_config,
            overrides=overrides,
            result_path=result_path,
            pid_log_path=pid_log_path,
        )
        seed = run.get('seed', config.get('seed', overrides.get('seed', '')))
        if seed != '':
            config['seed'] = seed
        _dump_yaml(resolved_config_path, config)

        completed = _run_single_config(resolved_config_path, repo_root)
        resolved_run = {
            'name': name,
            'base_config': str(base_config),
            'resolved_config_path': str(resolved_config_path),
            'result_path': str(result_path),
            'pid_log_path': str(pid_log_path),
            'pid_analysis_round_csv': str(pid_round_csv_path),
            'pid_analysis_summary_json': str(pid_summary_json_path),
            'status': 'completed' if completed.returncode == 0 else 'failed',
            'returncode': completed.returncode,
            'stdout_path': str(log_root / f'{index:02d}_{name}_stdout.log'),
            'stderr_path': str(log_root / f'{index:02d}_{name}_stderr.log'),
            'model': str(run.get('model', run.get('backbone', config.get('llm', '')))),
            'method': str(run.get('method', '')),
            'seed': str(seed),
            'scenario': str(run.get('scenario', '')),
        }
        Path(resolved_run['stdout_path']).write_text(completed.stdout, encoding='utf-8')
        Path(resolved_run['stderr_path']).write_text(completed.stderr, encoding='utf-8')

        if completed.returncode == 0 and result_path.exists():
            summary_row = summarize_result_file(
                result_path=result_path,
                run_name=name,
                config_path=resolved_config_path,
                status='completed',
            )
            if pid_log_path.exists():
                analysis_summary = analyze_pid_trace(
                    trace_path=pid_log_path,
                    round_csv_path=pid_round_csv_path,
                    summary_json_path=pid_summary_json_path,
                )
                summary_row.update(analysis_summary)
                summary_row['pid_analysis_round_csv'] = str(pid_round_csv_path)
                summary_row['pid_analysis_summary_json'] = str(pid_summary_json_path)
            summary_row.update(
                {
                    'model': resolved_run['model'],
                    'method': resolved_run['method'],
                    'seed': resolved_run['seed'],
                    'scenario': resolved_run['scenario'] or summary_row.get('scenario', ''),
                }
            )
            summarized_rows.append(summary_row)
            resolved_run.update(summary_row)
        else:
            summarized_rows.append(_row_from_run(resolved_run, result_path, pid_log_path))

        resolved_runs.append(resolved_run)

    resolved_manifest = {
        'manifest': str(manifest_path),
        'batch_name': args.batch_name,
        'runs': resolved_runs,
    }
    _dump_yaml(resolved_manifest_path, resolved_manifest)
    write_summary_csv(summarized_rows, summary_csv)
    write_summary_jsonl(summarized_rows, summary_jsonl)


if __name__ == '__main__':
    main()
