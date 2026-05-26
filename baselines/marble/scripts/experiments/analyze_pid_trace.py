from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, variance
from typing import Any, Dict, Iterable, List, Sequence, Tuple


def _l2_norm(values: Sequence[float]) -> float:
    return math.sqrt(sum(float(value) * float(value) for value in values))


def _vector_distance(left: Sequence[float], right: Sequence[float]) -> float:
    dims = min(len(left), len(right))
    if dims == 0:
        return 0.0
    return math.sqrt(
        sum((float(left[index]) - float(right[index])) ** 2 for index in range(dims))
    )


def _safe_mean(values: Iterable[float]) -> float:
    value_list = list(values)
    if not value_list:
        return 0.0
    return float(mean(value_list))


def _pairwise_mean_distance(vectors: Sequence[Sequence[float]]) -> float:
    if len(vectors) < 2:
        return 0.0
    distances: List[float] = []
    for left_index in range(len(vectors)):
        for right_index in range(left_index + 1, len(vectors)):
            distances.append(_vector_distance(vectors[left_index], vectors[right_index]))
    return _safe_mean(distances)


def load_pid_trace(trace_path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with trace_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(json.loads(stripped))
    return records


def analyze_records(records: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    by_round: Dict[int, List[Dict[str, Any]]] = {}
    for record in records:
        round_idx = int(record.get("round", 0))
        by_round.setdefault(round_idx, []).append(record)

    round_rows: List[Dict[str, Any]] = []
    for round_idx in sorted(by_round.keys()):
        round_records = by_round[round_idx]
        error_norms = [
            _l2_norm(record.get("error_vector", []))
            for record in round_records
        ]
        control_update_norms = [
            _l2_norm(record.get("control_update", []))
            for record in round_records
        ]
        tracking_errors = [
            _vector_distance(
                record.get("control_vector", []),
                record.get("target", {}).get("reference_estimate", []),
            )
            for record in round_records
        ]
        raw_reference_errors = [
            _vector_distance(
                record.get("target", {}).get("raw_reference", []),
                record.get("target", {}).get("reference_estimate", []),
            )
            for record in round_records
        ]
        control_vectors = [record.get("control_vector", []) for record in round_records]
        reference_vectors = [
            record.get("target", {}).get("reference_estimate", [])
            for record in round_records
        ]
        local_scores = [float(record.get("local_score", 0.0)) for record in round_records]
        round_rows.append(
            {
                "round": round_idx,
                "agent_count": len(round_records),
                "mean_error_norm": round(_safe_mean(error_norms), 6),
                "max_error_norm": round(max(error_norms) if error_norms else 0.0, 6),
                "mean_control_update_norm": round(_safe_mean(control_update_norms), 6),
                "mean_tracking_error_norm": round(_safe_mean(tracking_errors), 6),
                "mean_reference_alignment_gap": round(_safe_mean(raw_reference_errors), 6),
                "control_consensus_gap": round(
                    _pairwise_mean_distance(control_vectors), 6
                ),
                "reference_consensus_gap": round(
                    _pairwise_mean_distance(reference_vectors), 6
                ),
                "mean_local_score": round(_safe_mean(local_scores), 6),
                "local_score_variance": round(
                    variance(local_scores) if len(local_scores) >= 2 else 0.0, 6
                ),
            }
        )

    final_row = round_rows[-1] if round_rows else {}
    initial_row = round_rows[0] if round_rows else {}
    summary = {
        "round_count": len(round_rows),
        "final_mean_error_norm": final_row.get("mean_error_norm", 0.0),
        "final_mean_tracking_error_norm": final_row.get(
            "mean_tracking_error_norm", 0.0
        ),
        "final_control_consensus_gap": final_row.get("control_consensus_gap", 0.0),
        "final_reference_consensus_gap": final_row.get(
            "reference_consensus_gap", 0.0
        ),
        "mean_local_score_variance": round(
            _safe_mean(row["local_score_variance"] for row in round_rows), 6
        )
        if round_rows
        else 0.0,
        "error_norm_reduction": round(
            float(initial_row.get("mean_error_norm", 0.0))
            - float(final_row.get("mean_error_norm", 0.0)),
            6,
        )
        if round_rows
        else 0.0,
        "tracking_error_reduction": round(
            float(initial_row.get("mean_tracking_error_norm", 0.0))
            - float(final_row.get("mean_tracking_error_norm", 0.0)),
            6,
        )
        if round_rows
        else 0.0,
        "bounded_error_proxy": bool(
            final_row.get("max_error_norm", 0.0) <= max(1.0, 1.5 * initial_row.get("max_error_norm", 0.0))
        )
        if round_rows
        else False,
        "consensus_improved": bool(
            float(final_row.get("control_consensus_gap", 0.0))
            <= float(initial_row.get("control_consensus_gap", 0.0))
        )
        if len(round_rows) >= 2
        else True,
        "reference_consensus_improved": bool(
            float(final_row.get("reference_consensus_gap", 0.0))
            <= float(initial_row.get("reference_consensus_gap", 0.0))
        )
        if len(round_rows) >= 2
        else True,
    }
    summary["stable_and_convergent_proxy"] = bool(
        summary["bounded_error_proxy"]
        and summary["consensus_improved"]
        and summary["reference_consensus_improved"]
        and summary["error_norm_reduction"] >= 0.0
    )
    return round_rows, summary


def write_round_csv(round_rows: Sequence[Dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "round",
        "agent_count",
        "mean_error_norm",
        "max_error_norm",
        "mean_control_update_norm",
        "mean_tracking_error_norm",
        "mean_reference_alignment_gap",
        "control_consensus_gap",
        "reference_consensus_gap",
        "mean_local_score",
        "local_score_variance",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in round_rows:
            writer.writerow(row)


def write_summary_json(summary: Dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def analyze_pid_trace(
    trace_path: Path,
    round_csv_path: Path | None = None,
    summary_json_path: Path | None = None,
) -> Dict[str, Any]:
    records = load_pid_trace(trace_path)
    round_rows, summary = analyze_records(records)
    if round_csv_path is not None:
        write_round_csv(round_rows, round_csv_path)
    if summary_json_path is not None:
        write_summary_json(summary, summary_json_path)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze MARBLE PID trace logs.")
    parser.add_argument("--trace_path", type=str, required=True)
    parser.add_argument("--round_csv", type=str, required=True)
    parser.add_argument("--summary_json", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    analyze_pid_trace(
        trace_path=Path(args.trace_path),
        round_csv_path=Path(args.round_csv),
        summary_json_path=Path(args.summary_json),
    )


if __name__ == "__main__":
    main()
