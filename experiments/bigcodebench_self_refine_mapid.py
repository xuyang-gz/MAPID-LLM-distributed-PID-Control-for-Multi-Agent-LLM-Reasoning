#!/usr/bin/env python3
"""Convenience wrapper for `self_refine_bigcode_mapid`.

Use the top-level runner for full control:
    python scripts/run_experiment.py self_refine_bigcode_mapid --execute
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cmd = [sys.executable, str(ROOT / "scripts" / "run_experiment.py"), "self_refine_bigcode_mapid", *sys.argv[1:]]
raise SystemExit(subprocess.call(cmd, cwd=str(ROOT)))
