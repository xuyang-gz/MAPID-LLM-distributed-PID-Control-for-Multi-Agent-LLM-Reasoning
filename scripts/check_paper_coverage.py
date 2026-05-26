#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_SEEDS = {42, 123, 456}
REQUIRED_BACKBONES = {"Qwen3-8B", "Qwen3-235B-A22B", "DeepSeek-V3"}
MAIN_GROUPS = {
    ("multiagentbench", "MARBLE"): 54,
    ("math", "Full-MAPID"): 18,
    ("bigcodebench", "Full-MAPID"): 18,
    ("math", "MAD"): 18,
    ("bigcodebench", "MAD"): 18,
    ("math", "Self-Refine"): 18,
    ("bigcodebench", "Self-Refine"): 18,
}
CONTROL_GROUPS = {
    ("multiagentbench", "MARBLE-Control"): 39,
}


def load_registry(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def count_jsonl(path: Path) -> int:
    return sum(1 for line in path.open("r", encoding="utf-8", errors="ignore") if line.strip()) if path.exists() else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate paper coverage: seeds, backbones, benchmark data, expanded registry, and runnable entrypoints.")
    parser.add_argument("--registry", default="configs/generated/paper_run_registry.jsonl")
    args = parser.parse_args()
    registry = load_registry(ROOT / args.registry)
    problems: list[str] = []
    counts = Counter((r["benchmark"], r["protocol"]) for r in registry)

    for key, expected in {**MAIN_GROUPS, **CONTROL_GROUPS}.items():
        if counts.get(key, 0) != expected:
            problems.append(f"Registry count for {key} is {counts.get(key, 0)}, expected {expected}")

    # Every main result group in Table 1 should have every seed/backbone and both variants.
    by_group: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in registry:
        by_group[(r["benchmark"], r["protocol"])].append(r)
    for key in MAIN_GROUPS:
        rows = by_group.get(key, [])
        seeds = {int(r["seed"]) for r in rows if str(r.get("seed", "")).isdigit()}
        backbones = {r.get("backbone") for r in rows}
        variants = {r.get("variant") for r in rows}
        if seeds != REQUIRED_SEEDS:
            problems.append(f"{key} seed set is {sorted(seeds)}, expected {sorted(REQUIRED_SEEDS)}")
        if backbones != REQUIRED_BACKBONES:
            problems.append(f"{key} backbone set is {sorted(backbones)}, expected {sorted(REQUIRED_BACKBONES)}")
        if not {"baseline", "mapid"}.issubset(variants):
            problems.append(f"{key} variants are {sorted(variants)}, expected baseline and mapid")

    # Control analysis is Qwen3-8B Coding only and should cover ablation, direction, and alpha sweep.
    ctrl = by_group.get(("multiagentbench", "MARBLE-Control"), [])
    ctrl_variants = {r.get("variant") for r in ctrl}
    expected_ctrl = {"full_pid", "only_p", "only_d", "p_i", "p_d", "i_d_no_p", "good", "neutral", "bad", "alpha_0_2", "alpha_0_4", "alpha_0_6", "alpha_0_8"}
    if ctrl_variants != expected_ctrl:
        problems.append(f"Control analysis variants are {sorted(ctrl_variants)}, expected {sorted(expected_ctrl)}")
    if {r.get("backbone") for r in ctrl} - {"Qwen3-8B"}:
        problems.append("Control analysis should only use Qwen3-8B")

    # Data checks.
    for scenario in ["coding", "research", "database"]:
        p = ROOT / "benchmarks" / "multiagentbench" / "tasks" / scenario / f"{scenario}_main.jsonl"
        if count_jsonl(p) != 100:
            problems.append(f"MAB {scenario} expected 100 rows, found {count_jsonl(p)} at {p}")
    math_p = ROOT / "benchmarks" / "math" / "data" / "math_dataset.jsonl"
    if count_jsonl(math_p) <= 0:
        problems.append("MATH dataset is empty or missing")
    bcb_info = ROOT / "benchmarks" / "bigcodebench" / "data" / "v0.1.4" / "dataset_info.json"
    if not bcb_info.exists():
        problems.append("BigCodeBench full dataset_info.json missing")
    else:
        info = json.loads(bcb_info.read_text(encoding="utf-8"))
        n = (((info.get("splits") or {}).get("v0.1.4") or {}).get("num_examples"))
        if n != 1140:
            problems.append(f"BigCodeBench v0.1.4 expected 1140 examples from metadata, found {n}")

    # Registry path checks.
    for r in registry:
        data_path = ROOT / str(r.get("data_path", ""))
        if r.get("data_path") and not data_path.exists():
            problems.append(f"Data path missing for {r['run_id']}: {r['data_path']}")
        cwd = ROOT / str(r.get("cwd", "."))
        if not cwd.exists():
            problems.append(f"CWD missing for {r['run_id']}: {r['cwd']}")

    print(json.dumps({
        "ok": not problems,
        "registry_rows": len(registry),
        "counts_by_benchmark_protocol": {f"{k[0]}::{k[1]}": v for k, v in sorted(counts.items())},
        "required_main_groups": {f"{k[0]}::{k[1]}": v for k, v in MAIN_GROUPS.items()},
        "control_groups": {f"{k[0]}::{k[1]}": v for k, v in CONTROL_GROUPS.items()},
        "problems": problems,
    }, ensure_ascii=False, indent=2))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
