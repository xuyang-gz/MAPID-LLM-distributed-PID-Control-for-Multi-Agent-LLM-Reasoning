from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, Iterable, List, Optional, Tuple

try:
    from docx import Document
except Exception:  # pragma: no cover
    Document = None


BASELINE_METHOD = "without MAPID"
MAPID_METHOD = "MARBLE + MAPID-LLM"
METRICS = [
    ("Task Score", "mab_task_score"),
    ("Coordination Score", "mab_coordination_score"),
]


def _read_summary(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _float_or_none(value: str) -> Optional[float]:
    try:
        if value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _mean_std(values: Iterable[float]) -> Tuple[Optional[float], Optional[float]]:
    clean = list(values)
    if not clean:
        return None, None
    if len(clean) == 1:
        return mean(clean), 0.0
    return mean(clean), stdev(clean)


def _fmt(mean_value: Optional[float], std_value: Optional[float]) -> str:
    if mean_value is None:
        return ""
    return f"{mean_value:.1f} ± {(std_value or 0.0):.1f}"


def _fmt_delta(value: Optional[float]) -> str:
    if value is None:
        return ""
    return f"{value:+.1f}"


def _write_csv(path: Path, headers: List[str], rows: List[List[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)


def _add_table(document: Document, headers: List[str], rows: List[List[str]]) -> None:
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for idx, header in enumerate(headers):
        table.rows[0].cells[idx].text = header
    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].text = value


def _aggregate_metric(
    rows: List[Dict[str, str]], metric_key: str
) -> Tuple[List[List[str]], Dict[Tuple[str, str, str], Tuple[Optional[float], Optional[float]]]]:
    grouped: Dict[Tuple[str, str, str], List[float]] = defaultdict(list)
    for row in rows:
        model = row.get("model") or row.get("backbone") or "DeepSeek-R1"
        scenario = row.get("scenario") or ""
        method = row.get("method") or ""
        value = _float_or_none(row.get(metric_key, ""))
        if scenario and method and value is not None:
            grouped[(model, scenario, method)].append(value)

    stats = {key: _mean_std(values) for key, values in grouped.items()}
    output_rows: List[List[str]] = []
    keys = sorted({(model, scenario) for model, scenario, _ in stats})
    for model, scenario in keys:
        baseline_mean, baseline_std = stats.get((model, scenario, BASELINE_METHOD), (None, None))
        mapid_mean, mapid_std = stats.get((model, scenario, MAPID_METHOD), (None, None))
        improvement = None
        if baseline_mean is not None and mapid_mean is not None:
            improvement = mapid_mean - baseline_mean
        output_rows.append(
            [
                model,
                scenario,
                _fmt(baseline_mean, baseline_std),
                _fmt(mapid_mean, mapid_std),
                _fmt_delta(improvement),
            ]
        )
    return output_rows, stats


def _scenario_summary(
    stats_by_metric: Dict[str, Dict[Tuple[str, str, str], Tuple[Optional[float], Optional[float]]]]
) -> List[List[str]]:
    rows: List[List[str]] = []
    scenarios = sorted(
        {
            scenario
            for stats in stats_by_metric.values()
            for _, scenario, _ in stats
            if scenario
        }
    )
    for scenario in scenarios + ["Average"]:
        for metric_name, _ in METRICS:
            stats = stats_by_metric[metric_name]
            if scenario == "Average":
                baseline_values = [
                    mean_value
                    for (_, scenario_name, method), (mean_value, _) in stats.items()
                    if scenario_name in scenarios and method == BASELINE_METHOD and mean_value is not None
                ]
                mapid_values = [
                    mean_value
                    for (_, scenario_name, method), (mean_value, _) in stats.items()
                    if scenario_name in scenarios and method == MAPID_METHOD and mean_value is not None
                ]
            else:
                baseline_values = [
                    mean_value
                    for (_, scenario_name, method), (mean_value, _) in stats.items()
                    if scenario_name == scenario and method == BASELINE_METHOD and mean_value is not None
                ]
                mapid_values = [
                    mean_value
                    for (_, scenario_name, method), (mean_value, _) in stats.items()
                    if scenario_name == scenario and method == MAPID_METHOD and mean_value is not None
                ]
            baseline_mean, baseline_std = _mean_std(baseline_values)
            mapid_mean, mapid_std = _mean_std(mapid_values)
            improvement = None
            if baseline_mean is not None and mapid_mean is not None:
                improvement = mapid_mean - baseline_mean
            rows.append(
                [
                    scenario,
                    metric_name,
                    _fmt(baseline_mean, baseline_std),
                    _fmt(mapid_mean, mapid_std),
                    _fmt_delta(improvement),
                ]
            )
    return rows


def _per_seed_rows(rows: List[Dict[str, str]]) -> List[List[str]]:
    grouped: Dict[Tuple[str, str, str], Dict[str, str]] = defaultdict(dict)
    for row in rows:
        key = (
            row.get("model") or row.get("backbone") or "DeepSeek-R1",
            row.get("scenario", ""),
            row.get("method", ""),
        )
        seed = row.get("seed", "")
        value = _float_or_none(row.get("mab_task_score", ""))
        if seed and value is not None:
            grouped[key][seed] = f"{value:.1f}"

    output: List[List[str]] = []
    for (model, scenario, method), by_seed in sorted(grouped.items()):
        values = [_float_or_none(by_seed.get(seed, "")) for seed in ("42", "123", "456")]
        mean_value, std_value = _mean_std([value for value in values if value is not None])
        output.append(
            [
                model,
                scenario,
                method,
                by_seed.get("42", ""),
                by_seed.get("123", ""),
                by_seed.get("456", ""),
                _fmt(mean_value, std_value),
            ]
        )
    return output


def aggregate(summary_csvs: List[Path], output_dir: Path, output_docx: Optional[Path]) -> None:
    rows: List[Dict[str, str]] = []
    for summary_csv in summary_csvs:
        rows.extend(_read_summary(summary_csv))
    stats_by_metric = {}
    task_rows: List[List[str]] = []
    coordination_rows: List[List[str]] = []
    for metric_name, metric_key in METRICS:
        metric_rows, stats = _aggregate_metric(rows, metric_key)
        stats_by_metric[metric_name] = stats
        if metric_name == "Task Score":
            task_rows = metric_rows
        else:
            coordination_rows = metric_rows

    headers = ["Model", "Scenario", BASELINE_METHOD, MAPID_METHOD, "Improvement"]
    _write_csv(output_dir / "table1_task_score.csv", headers, task_rows)
    _write_csv(output_dir / "table2_coordination_score.csv", headers, coordination_rows)
    _write_csv(
        output_dir / "table3_scenario_summary.csv",
        ["Scenario", "Metric", BASELINE_METHOD, MAPID_METHOD, "Improvement"],
        _scenario_summary(stats_by_metric),
    )
    _write_csv(
        output_dir / "table4_per_seed_task_score.csv",
        ["Model", "Scenario", "Method", "Seed 42", "Seed 123", "Seed 456", "Mean ± Std"],
        _per_seed_rows(rows),
    )

    if output_docx:
        if Document is None:
            raise RuntimeError("python-docx is not installed; cannot write DOCX.")
        document = Document()
        document.add_heading("MAB Main Experiment Results", level=0)
        document.add_heading("Table 1. MultiAgentBench Main Results: Task Score", level=1)
        _add_table(document, headers, task_rows)
        document.add_heading("Table 2. MultiAgentBench Main Results: Coordination Score", level=1)
        _add_table(document, headers, coordination_rows)
        document.add_heading("Table 3. Scenario-Level Summary on MultiAgentBench", level=1)
        _add_table(
            document,
            ["Scenario", "Metric", BASELINE_METHOD, MAPID_METHOD, "Improvement"],
            _scenario_summary(stats_by_metric),
        )
        document.add_heading("Table 4. Per-Seed Reporting Template", level=1)
        _add_table(
            document,
            ["Model", "Scenario", "Method", "Seed 42", "Seed 123", "Seed 456", "Mean ± Std"],
            _per_seed_rows(rows),
        )
        output_docx.parent.mkdir(parents=True, exist_ok=True)
        document.save(output_docx)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate MAB main experiment results.")
    parser.add_argument(
        "--summary_csv",
        required=True,
        nargs="+",
        help="One or more batch summary.csv paths.",
    )
    parser.add_argument("--output_dir", required=True, help="Directory for table CSV files.")
    parser.add_argument("--output_docx", help="Optional DOCX output path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    aggregate(
        summary_csvs=[Path(path) for path in args.summary_csv],
        output_dir=Path(args.output_dir),
        output_docx=Path(args.output_docx) if args.output_docx else None,
    )


if __name__ == "__main__":
    main()
