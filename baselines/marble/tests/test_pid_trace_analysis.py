import json
from pathlib import Path

from scripts.experiments.analyze_pid_trace import analyze_pid_trace


def test_analyze_pid_trace_outputs_summary_and_round_csv(tmp_path: Path) -> None:
    trace_path = tmp_path / "pid_trace.jsonl"
    round_csv_path = tmp_path / "pid_round_metrics.csv"
    summary_json_path = tmp_path / "pid_analysis.json"

    records = [
        {
            "round": 1,
            "agent_id": "agent1",
            "control_vector": [0.5, 0.5, 0.5, 0.5],
            "error_vector": [0.4, 0.2, 0.1, 0.0],
            "control_update": [0.1, 0.1, 0.05, 0.0],
            "local_score": 0.4,
            "target": {
                "raw_reference": [0.7, 0.6, 0.5, 0.5],
                "reference_estimate": [0.65, 0.6, 0.55, 0.5],
            },
        },
        {
            "round": 1,
            "agent_id": "agent2",
            "control_vector": [0.6, 0.6, 0.55, 0.5],
            "error_vector": [0.3, 0.2, 0.05, 0.0],
            "control_update": [0.08, 0.08, 0.03, 0.0],
            "local_score": 0.5,
            "target": {
                "raw_reference": [0.68, 0.62, 0.56, 0.5],
                "reference_estimate": [0.66, 0.61, 0.56, 0.5],
            },
        },
        {
            "round": 2,
            "agent_id": "agent1",
            "control_vector": [0.62, 0.58, 0.54, 0.5],
            "error_vector": [0.15, 0.1, 0.04, 0.0],
            "control_update": [0.03, 0.02, 0.01, 0.0],
            "local_score": 0.7,
            "target": {
                "raw_reference": [0.66, 0.6, 0.56, 0.5],
                "reference_estimate": [0.64, 0.59, 0.55, 0.5],
            },
        },
        {
            "round": 2,
            "agent_id": "agent2",
            "control_vector": [0.63, 0.59, 0.55, 0.5],
            "error_vector": [0.14, 0.08, 0.03, 0.0],
            "control_update": [0.02, 0.02, 0.01, 0.0],
            "local_score": 0.74,
            "target": {
                "raw_reference": [0.65, 0.6, 0.56, 0.5],
                "reference_estimate": [0.64, 0.59, 0.55, 0.5],
            },
        },
    ]
    trace_path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )

    summary = analyze_pid_trace(
        trace_path=trace_path,
        round_csv_path=round_csv_path,
        summary_json_path=summary_json_path,
    )

    assert round_csv_path.exists()
    assert summary_json_path.exists()
    assert summary["round_count"] == 2
    assert summary["error_norm_reduction"] > 0.0
    assert summary["final_control_consensus_gap"] >= 0.0
    assert "stable_and_convergent_proxy" in summary
