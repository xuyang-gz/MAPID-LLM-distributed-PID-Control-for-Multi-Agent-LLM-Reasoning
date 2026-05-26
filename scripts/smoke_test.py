#!/usr/bin/env python3
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mapid_llm.controls import render_directives
from mapid_llm.pid import ControlBox, DistributedPID, PIDGains


def test_core_pid() -> None:
    controller = DistributedPID(PIDGains.paper_default(), ControlBox.from_scalars(4), alpha=0.6)
    state = controller.initialize_state([0.5, 0.5, 0.5, 0.5])
    next_state, trace = controller.step(state, reference_control=[0.8, 0.7, 0.6, 0.9], neighbor_controls=[[0.55, 0.45, 0.50, 0.60]])
    assert len(next_state.c) == 4
    assert all(0.1 <= x <= 1.0 for x in next_state.c)
    assert len(trace["u_sat"]) == 4
    print(render_directives(next_state.c))


def test_self_refine_dry_run() -> None:
    cmd = [
        sys.executable,
        "-m",
        "src.pid_sr_bigcodebench.runner",
        "--config",
        "configs/pid_self_refine_bigcodebench.yaml",
        "--dataset_path",
        "data/tasks/bigcodebench_80/bigcodebench_80.jsonl",
        "--mode",
        "pid",
        "--num_tasks",
        "1",
        "--dry_run",
        "--max_iters",
        "1",
    ]
    completed = subprocess.run(cmd, cwd=str(ROOT / "baselines" / "self_refine"), text=True, capture_output=True, check=False)
    print(completed.stdout)
    if completed.returncode != 0:
        print(completed.stderr, file=sys.stderr)
    assert completed.returncode == 0
    payload = json.loads(completed.stdout)
    assert (ROOT / "baselines" / "self_refine" / payload["summary_path"]).exists()


def main() -> int:
    test_core_pid()
    test_self_refine_dry_run()
    print("smoke_test: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
