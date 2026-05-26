#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mapid_llm.reporting import aggregate_jsonl_scores


def main() -> int:
    parser = argparse.ArgumentParser(description="Generic JSONL result aggregator; benchmark scripts remain official.")
    parser.add_argument("paths", nargs="+", help="JSONL result files")
    parser.add_argument("--output", default="results/summary.csv")
    args = parser.parse_args()
    out = aggregate_jsonl_scores(args.paths, args.output)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
