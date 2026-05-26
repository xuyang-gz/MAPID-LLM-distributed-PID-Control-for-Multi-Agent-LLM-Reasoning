#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for _ in path.open("r", encoding="utf-8", errors="ignore") if _.strip())

def load_bigcode_full_count(path: Path) -> int | None:
    info_path = path / "dataset_info.json"
    if not info_path.exists():
        return None
    info = json.loads(info_path.read_text(encoding="utf-8"))
    return (((info.get("splits") or {}).get("v0.1.4") or {}).get("num_examples"))

def main() -> int:
    entries = []
    mab = ROOT / "benchmarks" / "multiagentbench" / "tasks"
    for scenario in ["coding", "research", "database"]:
        main_file = mab / scenario / f"{scenario}_main.jsonl"
        entries.append({
            "benchmark": "MultiAgentBench",
            "scenario": scenario,
            "path": str(main_file.relative_to(ROOT)),
            "examples": count_jsonl(main_file),
            "paper_role": "MAB scenario used for TS/CS",
        })
    math_file = ROOT / "benchmarks" / "math" / "data" / "math_dataset.jsonl"
    entries.append({
        "benchmark": "MATH",
        "path": str(math_file.relative_to(ROOT)),
        "examples": count_jsonl(math_file),
        "problems_file": "benchmarks/math/data/problems.txt",
        "solutions_file": "benchmarks/math/data/solutions.txt",
    })
    bcb_full = ROOT / "benchmarks" / "bigcodebench" / "data" / "v0.1.4"
    bcb_subset = ROOT / "benchmarks" / "bigcodebench" / "data" / "subsets" / "full_easy80_v0.1.4.jsonl"
    sr_subset = ROOT / "benchmarks" / "bigcodebench" / "data" / "tasks" / "bigcodebench_80" / "bigcodebench_80.jsonl"
    entries.append({
        "benchmark": "BigCodeBench",
        "full_save_to_disk_path": str(bcb_full.relative_to(ROOT)),
        "full_examples_from_dataset_info": load_bigcode_full_count(bcb_full),
        "subset_path": str(bcb_subset.relative_to(ROOT)),
        "subset_examples": count_jsonl(bcb_subset),
        "self_refine_subset_path": str(sr_subset.relative_to(ROOT)),
        "self_refine_subset_examples": count_jsonl(sr_subset),
    })
    print(json.dumps(entries, ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
