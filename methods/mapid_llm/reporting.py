from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean, stdev
from typing import Iterable


def _num(value):
    try:
        return float(value)
    except Exception:
        return None


def aggregate_jsonl_scores(paths: Iterable[str | Path], output_csv: str | Path) -> Path:
    """Small generic aggregator for JSONL result files.

    It collects common MAPID fields when available. Benchmark-specific scripts in
    `benchmarks/*/scripts` remain the source of truth for official tables.
    """

    rows = []
    for path in paths:
        p = Path(path)
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                rows.append(
                    {
                        "source": str(p),
                        "task_id": item.get("task_id", item.get("source", "")),
                        "method": item.get("method", item.get("mode", "")),
                        "score": item.get("score", item.get("composite_score", item.get("mab_task_score", ""))),
                        "coordination_score": item.get("coordination_score", item.get("mab_coordination_score", "")),
                        "pid_enabled": item.get("pid_enabled", ""),
                    }
                )
    out = Path(output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["source", "task_id", "method", "score", "coordination_score", "pid_enabled"])
        writer.writeheader()
        writer.writerows(rows)
    return out
