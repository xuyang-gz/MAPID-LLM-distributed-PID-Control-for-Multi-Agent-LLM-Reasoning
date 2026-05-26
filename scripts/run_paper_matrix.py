#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")

def expand(value: str) -> str:
    def repl(m):
        return os.environ.get(m.group(1), m.group(2) or "")
    return ENV_PATTERN.sub(repl, value)

def load_registry(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

def main() -> int:
    parser = argparse.ArgumentParser(description="Print or execute expanded MAPID-LLM paper run registry.")
    parser.add_argument("--registry", default="configs/generated/paper_run_registry.jsonl")
    parser.add_argument("--benchmark", choices=["multiagentbench", "math", "bigcodebench"], default=None)
    parser.add_argument("--protocol", choices=["MARBLE", "MAD", "Self-Refine", "Full-MAPID", "MARBLE-Control"], default=None)
    parser.add_argument("--variant", choices=["baseline", "mapid"], default=None)
    parser.add_argument("--backbone", default=None, help="Backbone display name or key fragment, e.g. Qwen3-8B or deepseek")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Print/execute only first N matching rows")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    rows = load_registry(ROOT / args.registry)
    selected = []
    for row in rows:
        if args.benchmark and row["benchmark"] != args.benchmark:
            continue
        if args.protocol and row["protocol"] != args.protocol:
            continue
        if args.variant and row["variant"] != args.variant:
            continue
        if args.seed is not None and int(row["seed"]) != args.seed:
            continue
        if args.backbone and args.backbone.lower() not in str(row["backbone"]).lower() and args.backbone.lower() not in str(row.get("run_id", "")).lower():
            continue
        selected.append(row)
    if args.limit is not None:
        selected = selected[: args.limit]
    for row in selected:
        cwd = ROOT / row["cwd"]
        argv = [expand(str(x)) for x in row["argv"]]
        print(f"[{row['run_id']}] cwd={cwd}")
        print(" ".join(argv))
        if args.execute:
            env = dict(os.environ)
            env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
            rc = subprocess.call(argv, cwd=str(cwd), env=env)
            if rc != 0:
                return rc
    print(f"matched_rows={len(selected)}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
