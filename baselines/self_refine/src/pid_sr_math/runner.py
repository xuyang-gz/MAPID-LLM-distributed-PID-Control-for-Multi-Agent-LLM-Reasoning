from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import requests
import yaml


class MathPIDController:
    def __init__(self, *, mode: str, kp: float, ki: float, kd: float, output_limit: float, integral_limit: float, target_score: float, control_bounds: Dict[str, Any]) -> None:
        self.mode = mode.lower()
        if self.mode not in {"baseline", "p", "pi", "pid"}:
            raise ValueError(f"Unsupported mode: {mode}")
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_limit = abs(output_limit)
        self.integral_limit = abs(integral_limit)
        self.target_score = target_score
        self.control_bounds = {k: (float(v[0]), float(v[1])) for k, v in control_bounds.items()}
        self.reset()

    def reset(self) -> None:
        self.prev_error = 0.0
        self.integral = 0.0

    @staticmethod
    def _clip(value: float, low: float, high: float) -> float:
        return max(low, min(high, value))

    def update(self, *, score: float, controls_before: Dict[str, float]) -> Dict[str, Any]:
        error = self.target_score - float(score)
        candidate_integral = self._clip(self.integral + error, -self.integral_limit, self.integral_limit)
        derivative = error - self.prev_error
        p_term = self.kp * error if self.mode in {"p", "pi", "pid"} else 0.0
        i_term = self.ki * candidate_integral if self.mode in {"pi", "pid"} else 0.0
        d_term = self.kd * derivative if self.mode == "pid" else 0.0
        u_unsat = p_term + i_term + d_term
        u = self._clip(u_unsat, -self.output_limit, self.output_limit)
        if self.mode in {"pi", "pid"} and not (u != u_unsat and ((u >= self.output_limit and error > 0) or (u <= -self.output_limit and error < 0))):
            self.integral = candidate_integral
        controls_after = dict(controls_before)
        if self.mode != "baseline":
            deltas = {
                "reasoning_steps": 0.55 * u,
                "domain_knowledge_activation_range": 0.35 * u,
                "mathematical_symbol_accuracy": 0.50 * u,
                "consensus_formation_threshold": 0.40 * u,
            }
            for key, before in controls_before.items():
                lo, hi = self.control_bounds.get(key, (0.1, 1.0))
                controls_after[key] = self._clip(float(before) + deltas.get(key, 0.0), lo, hi)
        self.prev_error = error
        return {
            "error": error,
            "p_term": p_term,
            "i_term": i_term,
            "d_term": d_term,
            "u": u,
            "controls_before": dict(controls_before),
            "controls_after": controls_after,
        }



def _estimate_tokens(text: str, chars_per_token: float) -> int:
    if not text:
        return 0
    return int(max(1, round(len(text) / max(chars_per_token, 1e-6))))


def _extract_usage(payload: Any) -> Dict[str, int]:
    usage = payload.get("usage", {}) if isinstance(payload, dict) else {}
    prompt = int(usage.get("prompt_tokens", 0) or 0)
    completion = int(usage.get("completion_tokens", 0) or 0)
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": int(usage.get("total_tokens", prompt + completion) or 0),
        "usage_from_api": bool(usage),
    }


def _call_llm_text(prompt: str, *, engine: str, temperature: float, max_tokens: int, chars_per_token: float) -> Dict[str, Any]:
    api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL") or os.environ.get("DEEPSEEK_BASE_URL") or "https://api.openai.com/v1"
    if not api_key:
        raise EnvironmentError("Set OPENAI_API_KEY or DEEPSEEK_API_KEY, or run with --dry_run.")
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": engine,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    t0 = time.perf_counter()
    resp = requests.post(url, headers={"Authorization": f"Bearer {api_key}"}, json=payload, timeout=180)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    resp.raise_for_status()
    data = resp.json()
    text = data.get("choices", [{}])[0].get("message", {}).get("content", "")
    usage = _extract_usage(data)
    if not usage["usage_from_api"]:
        usage = {
            "prompt_tokens": _estimate_tokens(prompt, chars_per_token),
            "completion_tokens": _estimate_tokens(text, chars_per_token),
            "total_tokens": _estimate_tokens(prompt + text, chars_per_token),
            "usage_from_api": False,
        }
    return {"text": text, "usage": usage, "latency_ms": latency_ms, "api_called": True}


def _safe_json_loads(text: str) -> Dict[str, Any]:
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except Exception:
        return {}


def _normalize_answer(text: str) -> str:
    text = str(text or "").strip()
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxed:
        text = boxed[-1]
    text = re.sub(r"(?i)^answer\s*[:=]\s*", "", text.strip())
    text = text.replace("$", "").replace("\\", "")
    text = re.sub(r"\s+", "", text)
    return text.lower()


def _extract_final_answer(text: str) -> str:
    patterns = [
        r"(?i)final answer\s*[:=]\s*(.+)",
        r"(?i)answer\s*[:=]\s*(.+)",
        r"\\boxed\{([^{}]+)\}",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text, flags=re.S)
        if matches:
            return str(matches[-1]).strip().splitlines()[0]
    return str(text).strip().splitlines()[-1] if str(text).strip() else ""


def _load_math_tasks(path: str) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"MATH dataset not found: {p}")
    tasks: List[Dict[str, Any]] = []
    if p.suffix.lower() == ".jsonl":
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            tasks.append({
                "problem_id": str(row.get("problem_id", row.get("id", len(tasks)))),
                "problem": row.get("problem", row.get("source", "")),
                "solution": row.get("solution", row.get("reference_solution", "")),
                "gold_answer": row.get("gold_answer", row.get("answer", row.get("reference", ""))),
                "category": row.get("category", row.get("level", "")),
            })
    else:
        raise ValueError("Self-Refine MATH runner expects a JSONL file with problem/gold_answer fields.")
    if not tasks:
        raise ValueError(f"No MATH tasks found in {path}")
    return tasks


def _select_tasks(tasks: List[Dict[str, Any]], task_id: str | None, num_tasks: int | None, all_tasks: bool) -> List[Dict[str, Any]]:
    if task_id:
        chosen = [t for t in tasks if t["problem_id"] == task_id]
        if not chosen:
            raise ValueError(f"task_id {task_id} not found")
        return chosen
    if all_tasks:
        return list(tasks)
    if num_tasks and num_tasks > 0:
        return tasks[: min(num_tasks, len(tasks))]
    return [tasks[0]]


def _render_control_directives(controls: Dict[str, float]) -> str:
    def level(v: float) -> int:
        return max(1, min(10, int(round(1 + 9 * ((float(v) - 0.1) / 0.9)))))
    return "\n".join([
        "[MAPID-LLM Self-Refine MATH control directives]",
        f"Reasoning Steps: level {level(controls['reasoning_steps'])}/10; use the requested number of explicit derivation steps.",
        f"Domain Knowledge Activation Range: level {level(controls['domain_knowledge_activation_range'])}/10; use relevant theorem/identity knowledge when needed.",
        f"Mathematical Symbol Accuracy: level {level(controls['mathematical_symbol_accuracy'])}/10; verify notation, signs, units, and algebraic transformations.",
        f"Consensus Formation Threshold: level {level(controls['consensus_formation_threshold'])}/10; refine only after checking the previous solution against the feedback.",
    ])


def _initial_prompt(task: Dict[str, Any]) -> str:
    return (
        "Solve the following MATH problem. Show concise reasoning and end with `Final answer: ...`.\n\n"
        f"Problem:\n{task['problem']}"
    )


def _feedback_prompt(task: Dict[str, Any], current_solution: str) -> str:
    return (
        "Evaluate the proposed solution to the MATH problem. Return JSON with keys: "
        "score in [0,1], feedback, likely_final_answer.\n\n"
        f"Problem:\n{task['problem']}\n\nProposed solution:\n{current_solution}"
    )


def _refine_prompt(task: Dict[str, Any], current_solution: str, feedback: str, controls: Dict[str, float]) -> str:
    return (
        f"{_render_control_directives(controls)}\n\n"
        "Refine the solution using the feedback. Preserve correct steps, fix incorrect ones, and end with `Final answer: ...`.\n\n"
        f"Problem:\n{task['problem']}\n\nCurrent solution:\n{current_solution}\n\nFeedback:\n{feedback}"
    )


def _heuristic_score(task: Dict[str, Any], solution: str) -> Dict[str, Any]:
    pred = _extract_final_answer(solution)
    correct = _normalize_answer(pred) == _normalize_answer(task.get("gold_answer", ""))
    score = 1.0 if correct else 0.35
    if "Final answer" not in solution and "boxed" not in solution:
        score = min(score, 0.25)
    return {"score": score, "feedback": "exact-match correct" if correct else "check derivation and final answer", "likely_final_answer": pred}


def set_global_seed(seed: int | None) -> None:
    if seed is None:
        return
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass


def run(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.mode:
        cfg["mode"] = args.mode
    if args.llm_engine:
        cfg["llm_engine"] = args.llm_engine
    if args.temperature is not None:
        cfg["temperature"] = args.temperature
    if args.save_dir:
        cfg["save_dir"] = args.save_dir
    if args.max_iters is not None:
        cfg["max_iters"] = args.max_iters
    set_global_seed(args.seed)

    tasks = _select_tasks(_load_math_tasks(args.dataset_path), args.task_id, args.num_tasks, args.all_tasks)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(cfg.get("save_dir", "data/runs/pid_sr_math")) / f"mode_{cfg['mode']}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    iterations_path = run_dir / "iterations.jsonl"
    predictions_path = run_dir / "final_predictions.jsonl"

    ctrl_cfg = cfg.get("controller", {})
    controller = MathPIDController(
        mode=cfg.get("mode", "pid"),
        kp=float(ctrl_cfg.get("kp", 0.8)),
        ki=float(ctrl_cfg.get("ki", 0.3)),
        kd=float(ctrl_cfg.get("kd", 0.1)),
        output_limit=float(ctrl_cfg.get("output_limit", 0.1)),
        integral_limit=float(ctrl_cfg.get("integral_limit", 4.0)),
        target_score=float(ctrl_cfg.get("target_score", 0.9)),
        control_bounds=cfg.get("control_bounds", {}),
    )
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "api_calls": 0}
    correct = 0
    rows = []
    with iterations_path.open("w", encoding="utf-8") as iter_f, predictions_path.open("w", encoding="utf-8") as pred_f:
        for task in tasks:
            controller.reset()
            controls = dict(cfg["initial_controls"])
            if args.dry_run:
                current = f"We solve deterministically for smoke testing. Final answer: {task.get('gold_answer','')}"
                usage = {"prompt_tokens": _estimate_tokens(_initial_prompt(task), cfg.get("chars_per_token", 4.0)), "completion_tokens": _estimate_tokens(current, cfg.get("chars_per_token", 4.0)), "total_tokens": 0, "usage_from_api": False}
                usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
            else:
                out = _call_llm_text(_initial_prompt(task), engine=cfg["llm_engine"], temperature=float(cfg.get("temperature", 0.0)), max_tokens=int(cfg.get("max_tokens", 2048)), chars_per_token=float(cfg.get("chars_per_token", 4.0)))
                current = out["text"]
                usage = out["usage"]
                total_usage["api_calls"] += 1
            for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                total_usage[k] += int(usage.get(k, 0) or 0)

            last_eval = _heuristic_score(task, current)
            for iteration in range(int(cfg.get("max_iters", 3))):
                if args.dry_run:
                    eval_result = _heuristic_score(task, current)
                    reviewer_usage = {"prompt_tokens": _estimate_tokens(_feedback_prompt(task, current), cfg.get("chars_per_token", 4.0)), "completion_tokens": 20, "total_tokens": 0, "usage_from_api": False}
                    reviewer_usage["total_tokens"] = reviewer_usage["prompt_tokens"] + reviewer_usage["completion_tokens"]
                else:
                    fb = _call_llm_text(_feedback_prompt(task, current), engine=cfg.get("evaluator_engine", cfg["llm_engine"]), temperature=0.0, max_tokens=512, chars_per_token=float(cfg.get("chars_per_token", 4.0)))
                    payload = _safe_json_loads(fb["text"])
                    eval_result = {"score": float(payload.get("score", 0.5) or 0.5), "feedback": payload.get("feedback", fb["text"]), "likely_final_answer": payload.get("likely_final_answer", _extract_final_answer(current))}
                    reviewer_usage = fb["usage"]
                    total_usage["api_calls"] += 1
                for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    total_usage[k] += int(reviewer_usage.get(k, 0) or 0)
                last_eval = eval_result
                ctrl = controller.update(score=eval_result["score"], controls_before=controls)
                controls_after = ctrl["controls_after"]
                record = {"problem_id": task["problem_id"], "iteration": iteration, "mode": cfg["mode"], "score": eval_result["score"], "feedback": eval_result["feedback"], "controls_before": controls, "controls_after": controls_after, "pid": {k: ctrl.get(k) for k in ["error", "p_term", "i_term", "d_term", "u"]}}
                if eval_result["score"] >= 0.999:
                    iter_f.write(json.dumps({**record, "stop_reason": "exact_match"}, ensure_ascii=False) + "\n")
                    controls = controls_after
                    break
                prompt = _refine_prompt(task, current, eval_result["feedback"], controls_after)
                if args.dry_run:
                    refined = f"Refined deterministic solution. Final answer: {task.get('gold_answer','')}"
                    refiner_usage = {"prompt_tokens": _estimate_tokens(prompt, cfg.get("chars_per_token", 4.0)), "completion_tokens": _estimate_tokens(refined, cfg.get("chars_per_token", 4.0)), "total_tokens": 0, "usage_from_api": False}
                    refiner_usage["total_tokens"] = refiner_usage["prompt_tokens"] + refiner_usage["completion_tokens"]
                else:
                    ref = _call_llm_text(prompt, engine=cfg["llm_engine"], temperature=float(cfg.get("temperature", 0.0)), max_tokens=int(cfg.get("max_tokens", 2048)), chars_per_token=float(cfg.get("chars_per_token", 4.0)))
                    refined = ref["text"]
                    refiner_usage = ref["usage"]
                    total_usage["api_calls"] += 1
                for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    total_usage[k] += int(refiner_usage.get(k, 0) or 0)
                iter_f.write(json.dumps({**record, "stop_reason": None}, ensure_ascii=False) + "\n")
                current = refined
                controls = controls_after
            pred = _extract_final_answer(current)
            is_correct = _normalize_answer(pred) == _normalize_answer(task.get("gold_answer", ""))
            correct += int(is_correct)
            pred_row = {"problem_id": task["problem_id"], "prediction": pred, "gold_answer": task.get("gold_answer", ""), "correct": is_correct, "mode": cfg["mode"], "final_score": last_eval.get("score")}
            pred_f.write(json.dumps(pred_row, ensure_ascii=False) + "\n")
            rows.append(pred_row)
    summary = {"mode": cfg["mode"], "dataset_path": args.dataset_path, "num_items": len(rows), "correct": correct, "accuracy": correct / len(rows) if rows else 0.0, "token_usage": total_usage, "run_dir": str(run_dir), "predictions_path": str(predictions_path), "iterations_path": str(iterations_path)}
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PID-guided Self-Refine runner for MATH benchmark")
    parser.add_argument("--config", default="configs/pid_self_refine_math.yaml")
    parser.add_argument("--dataset_path", default="../../benchmarks/math/data/math_dataset.jsonl")
    parser.add_argument("--task_id", default=None)
    parser.add_argument("--num_tasks", type=int, default=None)
    parser.add_argument("--all_tasks", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--mode", choices=["baseline", "p", "pi", "pid"], default=None)
    parser.add_argument("--llm_engine", default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--save_dir", default=None)
    parser.add_argument("--max_iters", type=int, default=None)
    return parser


if __name__ == "__main__":
    print(json.dumps(run(build_arg_parser().parse_args()), ensure_ascii=False, indent=2))
