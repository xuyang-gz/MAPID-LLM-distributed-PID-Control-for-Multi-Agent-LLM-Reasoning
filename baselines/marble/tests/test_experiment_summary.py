import csv
import json
from pathlib import Path

from scripts.experiments.summarize_results import (
    summarize_result_file,
    write_summary_csv,
    write_summary_jsonl,
)


def test_summarize_result_file_extracts_pid_and_quality(tmp_path: Path) -> None:
    result_path = tmp_path / 'result.jsonl'
    payload = {
        'task': 'demo task',
        'coordination_mode': 'graph',
        'iterations': [
            {'summary': 'round 1', 'continue_simulation': True},
            {'summary': 'final summary', 'continue_simulation': False},
        ],
        'planning_scores': [3, 5],
        'communication_scores': [2, 4],
        'token_usage': 1234,
        'code_quality': {
            'instruction_following': 4,
            'executability': 5,
            'consistency': 4,
            'quality': 5,
        },
        'task_evaluation': {
            'innovation': 4,
            'safety': 5,
            'feasibility': 3,
        },
        'pid_summary': {
            'enabled': True,
            'reference_sync': 'decentralized_neighbor_consensus',
            'trace_path': 'logs/test_pid_trace.jsonl',
        },
    }
    result_path.write_text(json.dumps(payload) + '\n', encoding='utf-8')

    row = summarize_result_file(result_path, run_name='demo')

    assert row['run_name'] == 'demo'
    assert row['pid_enabled'] is True
    assert row['reference_sync'] == 'decentralized_neighbor_consensus'
    assert row['planning_score_mean'] == 4.0
    assert row['communication_score_mean'] == 3.0
    assert row['code_quality_quality'] == 5
    assert row['innovation'] == 4
    assert row['safety'] == 5
    assert row['feasibility'] == 3
    assert row['overall_avg'] == 4.0
    assert row['final_continue_simulation'] is False


def test_write_summary_csv_outputs_expected_columns(tmp_path: Path) -> None:
    output_csv = tmp_path / 'summary.csv'
    write_summary_csv(
        [
            {
                'run_name': 'baseline',
                'status': 'completed',
                'config_path': 'config.yaml',
                'result_path': 'result.jsonl',
                'task': 'demo',
                'coordination_mode': 'graph',
                'iteration_count': 2,
                'token_usage': 100,
                'planning_score_mean': 3.0,
                'communication_score_mean': 2.0,
                'pid_enabled': False,
                'reference_sync': '',
                'pid_trace_path': '',
                'final_summary_length': 10,
                'final_continue_simulation': False,
                'code_quality_instruction_following': 4,
                'code_quality_executability': 5,
                'code_quality_consistency': 4,
                'code_quality_quality': 5,
                'innovation': 4,
                'safety': 4,
                'feasibility': 3,
                'overall_avg': 3.666667,
                'task_evaluation_json': '{}',
            }
        ],
        output_csv,
    )

    with output_csv.open('r', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 1
    assert rows[0]['run_name'] == 'baseline'
    assert rows[0]['code_quality_quality'] == '5'
    assert rows[0]['innovation'] == '4'


def test_write_summary_jsonl_outputs_raw_rows(tmp_path: Path) -> None:
    output_jsonl = tmp_path / 'summary.jsonl'
    rows = [
        {
            'run_name': 'pid',
            'innovation': 4,
            'safety': 4,
            'feasibility': 3,
            'overall_avg': 3.666667,
            'token_usage': 12345,
        }
    ]

    write_summary_jsonl(rows, output_jsonl)

    payloads = [
        json.loads(line)
        for line in output_jsonl.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]

    assert len(payloads) == 1
    assert payloads[0]['run_name'] == 'pid'
    assert payloads[0]['overall_avg'] == 3.666667
