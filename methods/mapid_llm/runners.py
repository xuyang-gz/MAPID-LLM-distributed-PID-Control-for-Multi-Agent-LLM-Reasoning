from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from .experiment_spec import ExperimentCommand


ROOT = Path(__file__).resolve().parents[2]


def _python() -> str:
    return sys.executable or "python"


def build_command(name: str, spec: dict[str, Any], *, dry_run: bool = False, limit: int | None = None) -> ExperimentCommand:
    experiments = spec.get("experiments") or {}
    if name not in experiments:
        raise KeyError(f"Unknown experiment {name!r}. Available: {', '.join(sorted(experiments))}")
    cfg = experiments[name]
    kind = cfg["kind"]
    env = {str(k): str(v) for k, v in (cfg.get("env") or {}).items()}

    if kind == "mab_batch":
        cwd = ROOT / cfg.get("repo", "benchmarks/mab")
        argv = [
            _python(),
            "scripts/experiments/run_batch.py",
            "--manifest",
            cfg.get("manifest", "scripts/experiments/configs/mab_deepseek_main_manifest.yaml"),
            "--batch_name",
            cfg.get("batch_name", name),
        ]
    elif kind == "mad_math":
        cwd = ROOT / cfg.get("repo", "benchmarks/mad")
        argv = [
            _python(),
            "code/run_math_baseline.py",
            "--output-dir",
            cfg.get("output_dir", f"results/{name}"),
            "--model-name",
            cfg.get("model", "deepseek-chat"),
            "--max-round",
            str(cfg.get("max_round", 3)),
            "--min-round-before-stop",
            str(cfg.get("min_round_before_stop", 3)),
            "--resume",
        ]
        if cfg.get("seed") is not None:
            argv += ["--seed", str(cfg.get("seed"))]
        if cfg.get("use_pid", False):
            argv += _pid_cli_args(cfg)
    elif kind == "mad_bigcodebench":
        cwd = ROOT / cfg.get("repo", "benchmarks/mad")
        argv = [
            _python(),
            "code/run_bigcodebench_baseline.py",
            "--output-dir",
            cfg.get("output_dir", f"results/{name}"),
            "--model-name",
            cfg.get("model", "deepseek-chat"),
            "--max-round",
            str(cfg.get("max_round", 3)),
            "--min-round-before-stop",
            str(cfg.get("min_round_before_stop", 2)),
            "--resume",
        ]
        if cfg.get("dataset_local_path"):
            argv += ["--dataset-local-path", str(cfg["dataset_local_path"])]
        if cfg.get("split"):
            argv += ["--split", str(cfg["split"])]
        if cfg.get("subset"):
            argv += ["--subset", str(cfg["subset"])]
        if cfg.get("seed") is not None:
            argv += ["--seed", str(cfg.get("seed"))]
        if cfg.get("run_evaluator", False):
            argv += ["--run-evaluator", "--execution", str(cfg.get("execution", "local"))]
        if limit is not None:
            argv += ["--limit", str(limit)]
        if cfg.get("use_pid", False):
            argv += _pid_cli_args(cfg)
    elif kind in {"self_refine_bigcodebench", "self_refine_math"}:
        cwd = ROOT / cfg.get("repo", "baselines/self_refine")
        module = "src.pid_sr_bigcodebench.runner" if kind == "self_refine_bigcodebench" else "src.pid_sr_math.runner"
        default_config = "configs/pid_self_refine_bigcodebench.yaml" if kind == "self_refine_bigcodebench" else "configs/pid_self_refine_math.yaml"
        default_dataset = "../../benchmarks/bigcodebench/data/v0.1.4" if kind == "self_refine_bigcodebench" else "../../benchmarks/math/data/math_dataset.jsonl"
        argv = [
            _python(),
            "-m",
            module,
            "--config",
            cfg.get("config", default_config),
            "--dataset_path",
            cfg.get("dataset_path", default_dataset),
            "--mode",
            cfg.get("mode", "pid"),
        ]
        if limit is not None:
            argv += ["--num_tasks", str(limit)]
        elif cfg.get("all_tasks", False):
            argv.append("--all_tasks")
        else:
            argv += ["--num_tasks", str(cfg.get("num_tasks", 1))]
        if cfg.get("seed") is not None:
            argv += ["--seed", str(cfg.get("seed"))]
        if cfg.get("llm_engine"):
            argv += ["--llm_engine", str(cfg.get("llm_engine"))]
        if cfg.get("temperature") is not None:
            argv += ["--temperature", str(cfg.get("temperature"))]
        if cfg.get("save_dir"):
            argv += ["--save_dir", str(cfg.get("save_dir"))]
        if dry_run or cfg.get("dry_run", False):
            argv.append("--dry_run")
    elif kind == "full_mapid":
        cwd = ROOT / cfg.get("repo", ".")
        argv = [
            _python(),
            "-m",
            "mapid_llm.full_mapid_runner",
            "--benchmark",
            cfg.get("benchmark", "math"),
            "--dataset-path",
            cfg.get("dataset_path", "benchmarks/math/data/math_dataset.jsonl"),
            "--mode",
            cfg.get("mode", "mapid"),
            "--model-name",
            cfg.get("model", "deepseek-chat"),
            "--seed",
            str(cfg.get("seed", 42)),
            "--output-dir",
            cfg.get("output_dir", f"results/{name}"),
            "--max-rounds",
            str(cfg.get("max_rounds", 3)),
        ]
        if limit is not None:
            argv += ["--limit", str(limit)]
        if dry_run or cfg.get("dry_run", False):
            argv.append("--dry-run")
    else:
        raise ValueError(f"Unsupported experiment kind: {kind}")

    return ExperimentCommand(
        name=name,
        cwd=cwd,
        argv=[str(x) for x in argv],
        env=env,
        description=str(cfg.get("description", "")),
    )


def _pid_cli_args(cfg: dict[str, Any]) -> list[str]:
    pid = cfg.get("pid", {}) or {}
    args = [
        "--use-pid",
        "--pid-kp",
        str(pid.get("kp", 0.3)),
        "--pid-ki",
        str(pid.get("ki", 0.05)),
        "--pid-kd",
        str(pid.get("kd", 0.1)),
        "--pid-output-limit",
        str(pid.get("output_limit", 1.2)),
        "--pid-integral-limit",
        str(pid.get("integral_limit", 4.0)),
    ]
    for key, value in sorted((pid.get("targets") or {}).items()):
        args.extend([f"--pid-target-{key.replace('_', '-')}", str(value)])
    if "reasoning_step_target" in pid:
        args.extend(["--reasoning-step-target", str(pid["reasoning_step_target"])])
    return args


def run_command(command: ExperimentCommand, *, execute: bool = False) -> int:
    env = dict(os.environ)
    env.update(command.env)
    existing = env.get("PYTHONPATH", "")
    src_path = str(ROOT / "src")
    env["PYTHONPATH"] = src_path if not existing else src_path + os.pathsep + existing
    print(f"[{command.name}] cwd={command.cwd}")
    print(command.shell())
    if not execute:
        return 0
    completed = subprocess.run(command.argv, cwd=str(command.cwd), env=env, check=False)
    return int(completed.returncode)
