#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))

from mapid_llm.experiment_spec import list_experiments, load_spec
from mapid_llm.runners import build_command, run_command

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand_env(value):
    if isinstance(value, str):
        def repl(match):
            key, default = match.group(1), match.group(2)
            return os.environ.get(key, default or "")
        return _ENV_PATTERN.sub(repl, value)
    if isinstance(value, list):
        return [_expand_env(x) for x in value]
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run or print MAPID-LLM paper experiments.")
    parser.add_argument("experiment", nargs="?", help="Experiment id from configs/paper_experiments.yaml")
    parser.add_argument("--spec", default=str(ROOT / "configs" / "paper_experiments.yaml"), help="Experiment spec YAML")
    parser.add_argument("--list", action="store_true", help="List available experiment ids")
    parser.add_argument("--execute", action="store_true", help="Actually run the command; default only prints it")
    parser.add_argument("--dry-run", action="store_true", help="Use dry-run backend when supported")
    parser.add_argument("--limit", type=int, default=None, help="Limit task count when supported")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    spec = _expand_env(load_spec(args.spec))
    if args.list or not args.experiment:
        print("Available experiments:")
        for name in list_experiments(spec):
            desc = (spec.get("experiments", {}).get(name, {}) or {}).get("description", "")
            print(f"- {name}: {desc}")
        return 0
    cmd = build_command(args.experiment, spec, dry_run=args.dry_run, limit=args.limit)
    return run_command(cmd, execute=args.execute)


if __name__ == "__main__":
    raise SystemExit(main())
