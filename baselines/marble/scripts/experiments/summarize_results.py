from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import yaml


DATABASE_LABELS = [
    'INSERT_LARGE_DATA',
    'LOCK_CONTENTION',
    'VACUUM',
    'REDUNDANT_INDEX',
    'FETCH_LARGE_DATA',
]


def _safe_mean(values: Sequence[Any]) -> Optional[float]:
    numeric = [float(value) for value in values if isinstance(value, (int, float))]
    if not numeric:
        return None
    return round(mean(numeric), 6)


def _safe_mean_unrounded(values: Sequence[Any]) -> Optional[float]:
    numeric = [float(value) for value in values if isinstance(value, (int, float))]
    if not numeric:
        return None
    return float(mean(numeric))


def _last_jsonl_record(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    last_record: Dict[str, Any] = {}
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            last_record = json.loads(stripped)
    if not last_record:
        raise ValueError(f'No JSON object found in {path}')
    return last_record


def _extract_task_evaluation(task_evaluation: Dict[str, Any]) -> Dict[str, Any]:
    innovation = task_evaluation.get('innovation')
    safety = task_evaluation.get('safety')
    feasibility = task_evaluation.get('feasibility')
    overall_avg = _safe_mean(
        [innovation, safety, feasibility]
    )
    return {
        'innovation': innovation,
        'safety': safety,
        'feasibility': feasibility,
        'overall_avg': overall_avg,
    }


def _scenario_from_record(
    record: Dict[str, Any],
    task_evaluation: Dict[str, Any],
    code_quality: Dict[str, Any],
) -> str:
    if code_quality:
        return 'coding'
    if 'root_cause' in task_evaluation and 'predicted' in task_evaluation:
        return 'database'
    if any(key in task_evaluation for key in ('innovation', 'safety', 'feasibility')):
        return 'research'
    task_text = str(record.get('task', '')).lower()
    if 'software development task' in task_text:
        return 'coding'
    if 'database' in task_text or 'root cause' in task_text:
        return 'database'
    if 'research' in task_text:
        return 'research'
    return ''


def _extract_database_predictions(predicted: Any) -> List[str]:
    text = str(predicted or '')
    if not text:
        return []
    candidates: List[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip().strip('-*').strip()
        if not line:
            continue
        lowered = line.lower()
        if lowered.startswith('result from the model:'):
            line = line.split(':', 1)[1].strip()
        if line:
            candidates.append(line.lower())
    lowered_text = text.lower()
    if lowered_text and lowered_text not in candidates:
        candidates.append(lowered_text)
    return candidates


def _extract_database_labels(text: Any) -> List[str]:
    raw_text = str(text or '')
    json_matches: List[str] = []
    json_start = raw_text.find('{')
    json_end = raw_text.rfind('}')
    if json_start >= 0 and json_end > json_start:
        json_matches.append(raw_text[json_start : json_end + 1])
    json_matches.extend(re.findall(r'\{[\s\S]*?\}', raw_text))
    for json_text in reversed(json_matches):
        try:
            parsed = json.loads(json_text)
        except json.JSONDecodeError:
            continue
        values: List[Any] = []
        for key in ('root_cause', 'root_causes', 'root_cause_1', 'root_cause_2', 'cause'):
            if key in parsed:
                value = parsed[key]
                if isinstance(value, list):
                    values.extend(value)
                else:
                    values.append(value)
        labels = []
        for value in values:
            normalized_value = str(value or '').upper()
            labels.extend(label for label in DATABASE_LABELS if label in normalized_value)
        if labels:
            return list(dict.fromkeys(labels))

    normalized = raw_text.upper()
    explicit_lines = [
        line
        for line in normalized.splitlines()
        if 'ROOT_CAUSE' in line or 'ROOT CAUSE' in line or line.strip().startswith('CAUSE')
    ]
    if explicit_lines:
        labels = [
            label
            for label in DATABASE_LABELS
            if any(label in line for line in explicit_lines)
        ]
        if labels:
            return labels
    return [label for label in DATABASE_LABELS if label in normalized]


def _database_task_score(task_evaluation: Dict[str, Any]) -> Optional[float]:
    gold_labels = [
        str(label).strip().upper()
        for label in task_evaluation.get('root_cause', [])
        if str(label).strip()
    ]
    if not gold_labels:
        return None
    predicted_labels = _extract_database_labels(task_evaluation.get('predicted', ''))
    if not predicted_labels:
        return 0.0
    predicted_set = set(predicted_labels)
    matches = sum(1 for label in gold_labels if label in predicted_set)
    return round((matches / len(gold_labels)) * 100.0, 6)


def _database_record_text(record: Dict[str, Any], task_evaluation: Dict[str, Any]) -> str:
    parts = [
        str(task_evaluation.get('predicted', '') or ''),
        str(record.get('task', '') or ''),
    ]
    for iteration in record.get('iterations', []):
        parts.append(str((iteration or {}).get('summary', '') or ''))
        for result in (iteration or {}).get('task_results', []):
            if isinstance(result, dict):
                parts.extend(str(value) for value in result.values())
            else:
                parts.append(str(result))
    return '\n'.join(parts)


def _database_evidence_score(label: str, text: str) -> float:
    lowered = text.lower()
    common = ['query_db', 'pg_stat_statements', 'result:']
    label_keywords = {
        'INSERT_LARGE_DATA': ['insert', 'total_exec_time', 'rows', 'shared_blks_written'],
        'FETCH_LARGE_DATA': ['select', 'avg_rows', 'rows /', 'total_exec_time'],
        'VACUUM': ['vacuum', 'dead_tup', 'pg_stat_all_tables', 'autovacuum'],
        'LOCK_CONTENTION': ['pg_locks', 'not granted', 'lock', 'blocking'],
        'REDUNDANT_INDEX': ['pg_indexes', 'pg_stat_user_indexes', 'idx_scan', 'index'],
    }
    hits = sum(keyword in lowered for keyword in common)
    hits += sum(keyword in lowered for keyword in label_keywords.get(label, []))
    if hits >= 5:
        return 30.0
    if hits >= 3:
        return 22.0
    if hits >= 1:
        return 10.0
    return 0.0


def _database_format_score(predicted: Any) -> float:
    text = str(predicted or '').strip()
    if not text:
        return 0.0
    lowered = text.lower()
    has_json_shape = ('{' in text and '}' in text) or '```json' in lowered
    has_root_key = 'root_cause' in lowered or 'root_causes' in lowered
    has_evidence = 'key_evidence' in lowered
    if has_json_shape and has_root_key and has_evidence:
        return 10.0
    if has_json_shape and has_root_key:
        return 8.0
    if has_root_key:
        return 6.0
    return 6.0


def _database_strict_evaluation(
    record: Dict[str, Any],
    task_evaluation: Dict[str, Any],
) -> Optional[Dict[str, float]]:
    gold_labels = [
        str(label).strip().upper()
        for label in task_evaluation.get('root_cause', [])
        if str(label).strip()
    ]
    if not gold_labels:
        return None

    predicted_text = task_evaluation.get('predicted', '')
    predicted_labels = _extract_database_labels(predicted_text)
    if not predicted_labels:
        return {
            'database_strict_score': 0.0,
            'database_root_cause_score': 0.0,
            'database_evidence_score': 0.0,
            'database_exclusion_score': 0.0,
            'database_format_score': _database_format_score(predicted_text),
        }

    gold_set = set(gold_labels)
    predicted_set = set(predicted_labels)
    true_positive = len(gold_set & predicted_set)
    precision = true_positive / len(predicted_set) if predicted_set else 0.0
    recall = true_positive / len(gold_set) if gold_set else 0.0
    f1 = 0.0 if precision + recall == 0 else (2 * precision * recall) / (precision + recall)
    root_cause_score = 50.0 * f1

    full_text = _database_record_text(record, task_evaluation)
    evidence_scores = [_database_evidence_score(label, full_text) for label in gold_set]
    evidence_score = _safe_mean_unrounded(evidence_scores) or 0.0

    false_positives = len(predicted_set - gold_set)
    false_negatives = len(gold_set - predicted_set)
    exclusion_score = max(0.0, 10.0 - (5.0 * false_positives) - (6.0 * false_negatives))
    format_score = _database_format_score(predicted_text)
    strict_score = root_cause_score + evidence_score + exclusion_score + format_score

    return {
        'database_strict_score': round(min(100.0, max(0.0, strict_score)), 6),
        'database_root_cause_score': round(root_cause_score, 6),
        'database_evidence_score': round(evidence_score, 6),
        'database_exclusion_score': round(exclusion_score, 6),
        'database_format_score': round(format_score, 6),
    }


def _last_non_empty_iteration_summary(record: Dict[str, Any]) -> str:
    for iteration in reversed(record.get('iterations', [])):
        summary = str((iteration or {}).get('summary', '') or '').strip()
        if summary:
            return summary
    return ''


def _normalized_task_evaluation(
    record: Dict[str, Any],
    task_evaluation: Dict[str, Any],
) -> Dict[str, Any]:
    normalized = dict(task_evaluation or {})
    # Database tasks require an explicit final prediction. Falling back to an
    # intermediate iteration summary can hide failed final decisions.
    if 'root_cause' in normalized:
        return normalized
    if (
        'predicted' in normalized
        and not str(normalized.get('predicted', '') or '').strip()
    ):
        fallback_summary = _last_non_empty_iteration_summary(record)
        if fallback_summary:
            normalized['predicted'] = fallback_summary
            normalized['predicted_source'] = 'last_non_empty_iteration_summary'
    return normalized


def _task_score_components(
    record: Dict[str, Any],
    task_evaluation: Dict[str, Any],
    code_quality: Dict[str, Any],
    scenario: str,
) -> Tuple[Optional[float], str]:
    code_quality_values = [
        code_quality.get('instruction_following'),
        code_quality.get('executability'),
        code_quality.get('consistency'),
        code_quality.get('quality'),
    ]
    code_quality_mean = _safe_mean_unrounded(code_quality_values)
    if code_quality_mean is not None:
        return round((code_quality_mean / 5.0) * 100.0, 6), 'code_quality'

    research_mean = _safe_mean_unrounded(
        [
            task_evaluation.get('innovation'),
            task_evaluation.get('safety'),
            task_evaluation.get('feasibility'),
        ]
    )
    if research_mean is not None:
        if research_mean <= 5.0:
            return round((research_mean / 5.0) * 100.0, 6), 'task_evaluation'
        return round(min(100.0, max(0.0, research_mean)), 6), 'task_evaluation'

    database_score = _database_task_score(task_evaluation)
    if database_score is not None:
        strict = _database_strict_evaluation(record, task_evaluation)
        if strict is not None:
            return strict['database_strict_score'], 'database_strict_evaluator'
        return database_score, 'root_cause_match'

    iterations = record.get('iterations', [])
    for iteration in reversed(iterations):
        pid_metrics = (((iteration or {}).get('pid') or {}).get('metrics') or {})
        mean_local_score = pid_metrics.get('mean_local_score')
        if isinstance(mean_local_score, (int, float)):
            return round(float(mean_local_score) * 100.0, 6), 'mean_local_score'

        quality_score = pid_metrics.get('quality_score')
        if isinstance(quality_score, (int, float)):
            return round(float(quality_score) * 100.0, 6), 'quality_score'

    if scenario in {'coding', 'research', 'database'}:
        return 0.0, 'missing_evaluation'

    return None, ''


def _coordination_score_components(record: Dict[str, Any]) -> Tuple[Optional[float], str]:
    planning_scores = [
        float(value)
        for value in record.get('planning_scores', [])
        if isinstance(value, (int, float)) and float(value) >= 0
    ]
    communication_scores = [
        float(value)
        for value in record.get('communication_scores', [])
        if isinstance(value, (int, float)) and float(value) >= 0
    ]
    combined_scores = planning_scores + communication_scores
    if combined_scores:
        return round((_safe_mean_unrounded(combined_scores) / 5.0) * 100.0, 6), 'planning_communication'

    round_coordination_scores: List[float] = []
    round_local_scores: List[float] = []
    for iteration in record.get('iterations', []):
        pid_metrics = (((iteration or {}).get('pid') or {}).get('metrics') or {})
        coordination_score = pid_metrics.get('coordination_score')
        mean_local_score = pid_metrics.get('mean_local_score')
        if isinstance(coordination_score, (int, float)):
            round_coordination_scores.append(float(coordination_score) * 100.0)
        if isinstance(mean_local_score, (int, float)):
            round_local_scores.append(float(mean_local_score) * 100.0)
    if round_coordination_scores:
        return round(_safe_mean_unrounded(round_coordination_scores), 6), 'pid_coordination'
    if round_local_scores:
        return round(_safe_mean_unrounded(round_local_scores), 6), 'mean_local_score'
    return None, ''


def _extract_iteration_metrics(record: Dict[str, Any]) -> Dict[str, Any]:
    iterations = record.get('iterations', [])
    final_iteration = iterations[-1] if iterations else {}
    pid_summary = record.get('pid_summary', {})
    code_quality = record.get('code_quality', {})
    task_evaluation = _normalized_task_evaluation(
        record, record.get('task_evaluation', {})
    )
    database_match_score = _database_task_score(task_evaluation)
    database_strict = _database_strict_evaluation(record, task_evaluation) or {}
    scenario = _scenario_from_record(record, task_evaluation, code_quality)
    mab_task_score, mab_task_score_source = _task_score_components(
        record=record,
        task_evaluation=task_evaluation,
        code_quality=code_quality,
        scenario=scenario,
    )
    mab_coordination_score, mab_coordination_score_source = _coordination_score_components(
        record
    )
    return {
        'task': str(record.get('task', '')),
        'scenario': scenario,
        'coordination_mode': str(record.get('coordination_mode', '')),
        'iteration_count': len(iterations),
        'token_usage': record.get('token_usage'),
        'planning_score_mean': _safe_mean(record.get('planning_scores', [])),
        'communication_score_mean': _safe_mean(record.get('communication_scores', [])),
        'mab_task_score': mab_task_score,
        'mab_task_score_source': mab_task_score_source,
        'database_root_cause_match_score': database_match_score,
        **database_strict,
        'mab_coordination_score': mab_coordination_score,
        'mab_coordination_score_source': mab_coordination_score_source,
        'coordination_score': mab_coordination_score,
        'coordination_score_source': mab_coordination_score_source,
        'pid_enabled': bool(pid_summary.get('enabled', False)),
        'reference_sync': str(pid_summary.get('reference_sync', '')),
        'pid_trace_path': str(pid_summary.get('trace_path', '')),
        'final_summary_length': len(str(final_iteration.get('summary', ''))),
        'final_continue_simulation': final_iteration.get('continue_simulation'),
        'code_quality_instruction_following': code_quality.get(
            'instruction_following'
        ),
        'code_quality_executability': code_quality.get('executability'),
        'code_quality_consistency': code_quality.get('consistency'),
        'code_quality_quality': code_quality.get('quality'),
        **_extract_task_evaluation(task_evaluation),
        'task_evaluation_json': json.dumps(
            task_evaluation, ensure_ascii=False, sort_keys=True
        ),
    }


def summarize_result_file(
    result_path: Path,
    run_name: str = '',
    config_path: Optional[Path] = None,
    status: str = 'completed',
) -> Dict[str, Any]:
    record = _last_jsonl_record(result_path)
    row = _extract_iteration_metrics(record)
    row.update(
        {
            'run_name': run_name or result_path.stem,
            'status': status,
            'config_path': str(config_path) if config_path else '',
            'result_path': str(result_path),
        }
    )
    return row


def summarize_manifest_runs(manifest_path: Path) -> List[Dict[str, Any]]:
    manifest = yaml.safe_load(manifest_path.read_text(encoding='utf-8')) or {}
    runs = manifest.get('runs', [])
    rows: List[Dict[str, Any]] = []
    for run in runs:
        result_path = Path(run['result_path'])
        config_path = Path(run['resolved_config_path']) if run.get('resolved_config_path') else None
        row = summarize_result_file(
            result_path=result_path,
            run_name=str(run.get('name', result_path.stem)),
            config_path=config_path,
            status=str(run.get('status', 'completed')),
        )
        row.update(
            {
                'model': str(run.get('model', run.get('backbone', ''))),
                'method': str(run.get('method', '')),
                'seed': str(run.get('seed', '')),
            }
        )
        if run.get('scenario'):
            row['scenario'] = str(run['scenario'])
        rows.append(row)
    return rows


def write_summary_csv(rows: Iterable[Dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    row_list = list(rows)
    if not row_list:
        raise ValueError('No rows to write')
    fieldnames = [
        'run_name',
        'model',
        'method',
        'seed',
        'status',
        'config_path',
        'result_path',
        'task',
        'scenario',
        'coordination_mode',
        'iteration_count',
        'token_usage',
        'planning_score_mean',
        'communication_score_mean',
        'mab_task_score',
        'mab_task_score_source',
        'mab_coordination_score',
        'mab_coordination_score_source',
        'coordination_score',
        'coordination_score_source',
        'pid_enabled',
        'reference_sync',
        'pid_trace_path',
        'pid_analysis_round_csv',
        'pid_analysis_summary_json',
        'round_count',
        'final_mean_error_norm',
        'final_mean_tracking_error_norm',
        'final_control_consensus_gap',
        'final_reference_consensus_gap',
        'mean_local_score_variance',
        'error_norm_reduction',
        'tracking_error_reduction',
        'bounded_error_proxy',
        'consensus_improved',
        'reference_consensus_improved',
        'stable_and_convergent_proxy',
        'final_summary_length',
        'final_continue_simulation',
        'code_quality_instruction_following',
        'code_quality_executability',
        'code_quality_consistency',
        'code_quality_quality',
        'innovation',
        'safety',
        'feasibility',
        'overall_avg',
        'database_root_cause_match_score',
        'database_strict_score',
        'database_root_cause_score',
        'database_evidence_score',
        'database_exclusion_score',
        'database_format_score',
        'task_evaluation_json',
    ]
    with output_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in row_list:
            writer.writerow(row)


def write_summary_jsonl(rows: Iterable[Dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    row_list = list(rows)
    if not row_list:
        raise ValueError('No rows to write')
    with output_path.open('w', encoding='utf-8') as handle:
        for row in row_list:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Summarize MARBLE experiment outputs.')
    parser.add_argument('--result_path', type=str, help='Single result JSONL to summarize.')
    parser.add_argument('--manifest', type=str, help='Manifest with resolved run outputs.')
    parser.add_argument(
        '--output_csv',
        type=str,
        required=True,
        help='Path to the output CSV file.',
    )
    parser.add_argument(
        '--output_jsonl',
        type=str,
        help='Optional path to the output JSONL file.',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_csv = Path(args.output_csv)
    if args.manifest:
        rows = summarize_manifest_runs(Path(args.manifest))
    elif args.result_path:
        rows = [summarize_result_file(Path(args.result_path))]
    else:
        raise ValueError('Either --result_path or --manifest must be provided.')
    write_summary_csv(rows, output_csv)
    if args.output_jsonl:
        write_summary_jsonl(rows, Path(args.output_jsonl))


if __name__ == '__main__':
    main()
