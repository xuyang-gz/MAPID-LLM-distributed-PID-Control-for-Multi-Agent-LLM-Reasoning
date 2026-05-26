from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from typing import Any, Dict, List

import requests
import yaml

from src.pid_sr_bigcodebench.controllers.pid_controller import PIDController
from src.pid_sr_bigcodebench.evaluators.code_quality_evaluator import CodeQualityEvaluator
from src.pid_sr_bigcodebench.logging_utils import JsonlLogger
from src.pid_sr_bigcodebench.prompting.refine_prompt_renderer import render_refine_prompt


def _estimate_tokens(text: str, chars_per_token: float) -> int:
    if not text:
        return 0
    return int(max(1, round(len(text) / max(1e-6, chars_per_token))))


def _extract_usage(api_output: Any) -> Dict[str, int]:
    usage = {}
    if isinstance(api_output, dict):
        usage = api_output.get("usage", {}) or {}
    prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(usage.get("completion_tokens", 0) or 0)
    total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens) or 0)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "usage_from_api": bool(usage),
    }


def _call_llm_text(
    *,
    prompt: str,
    engine: str,
    max_tokens: int,
    temperature: float,
    chars_per_token: float,
) -> Dict[str, Any]:
    last_exc: Exception | None = None
    use_prompt_lib = os.environ.get("PID_SR_USE_PROMPT_LIB", "0").strip().lower() in {"1", "true", "yes"}
    if use_prompt_lib:
        try:
            from prompt_lib.backends import openai_api

            output = openai_api.OpenaiAPIWrapper.call(
                prompt=prompt,
                engine=engine,
                max_tokens=max_tokens,
                stop_token=None,
                temperature=temperature,
            )
            text = openai_api.OpenaiAPIWrapper.get_first_response(output).strip()
            usage = _extract_usage(output)
            if not usage["total_tokens"]:
                usage = {
                    "prompt_tokens": _estimate_tokens(prompt, chars_per_token),
                    "completion_tokens": _estimate_tokens(text, chars_per_token),
                    "total_tokens": _estimate_tokens(prompt + text, chars_per_token),
                    "usage_from_api": False,
                }
            return {"text": text, "token_usage": usage, "api_called": True}
        except Exception as exc:
            last_exc = exc

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "LLM backend unavailable: prompt_lib failed and OPENAI_API_KEY is not set."
        ) from last_exc
    base_url = os.environ.get("OPENAI_API_BASE", "https://api.openai.com/v1").rstrip("/")
    url = f"{base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": engine,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=120)
    except Exception as exc:
        raise RuntimeError(f"Fallback chat request failed: {exc}") from last_exc
    if response.status_code >= 400:
        detail = response.text[:500]
        raise RuntimeError(f"Fallback chat request failed ({response.status_code}): {detail}") from last_exc

    data = response.json()
    choices = data.get("choices") or []
    text = ""
    if choices:
        message = choices[0].get("message") or {}
        text = (message.get("content") or "").strip()
    usage = _extract_usage(data)
    if not usage["total_tokens"]:
        usage = {
            "prompt_tokens": _estimate_tokens(prompt, chars_per_token),
            "completion_tokens": _estimate_tokens(text, chars_per_token),
            "total_tokens": _estimate_tokens(prompt + text, chars_per_token),
            "usage_from_api": False,
        }
    return {"text": text, "token_usage": usage, "api_called": True}


class Reviewer:
    """Reviewer outputs natural language feedback only."""

    def __init__(self, dry_run: bool, llm_engine: str | None = None, temperature: float = 0.0) -> None:
        self.dry_run = dry_run
        self.llm_engine = llm_engine
        self.temperature = temperature

    @staticmethod
    def _estimate_tokens(text: str, chars_per_token: float) -> int:
        return _estimate_tokens(text, chars_per_token)

    @staticmethod
    def _extract_usage(api_output: Any) -> Dict[str, int]:
        return _extract_usage(api_output)

    def review(
        self, task: Dict[str, Any], code_text: str, chars_per_token: float = 4.0
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if self.dry_run:
            notes: List[str] = []
            if "pass" in code_text:
                notes.append("Implementation is incomplete (contains pass).")
            entry = task.get("entry_point", "task_func")
            if f"def {entry}" not in code_text:
                notes.append(f"Missing expected entry point `{entry}`.")
            if "TODO" in code_text:
                notes.append("Contains TODO marker; replace with executable logic.")
            if not notes:
                notes.append("Focus on hidden edge cases, consistency, and test alignment.")
            feedback_text = " ".join(notes)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "feedback_text": feedback_text,
                "latency_ms": latency_ms,
                "api_called": False,
                "token_usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": self._estimate_tokens(feedback_text, chars_per_token),
                    "total_tokens": self._estimate_tokens(feedback_text, chars_per_token),
                    "usage_from_api": False,
                },
            }

        prompt = (
            "You are a strict code reviewer.\n"
            f"Task instruction:\n{task.get('instruct_prompt', '')}\n\n"
            "Review the code and provide concrete bug-fix feedback only:\n"
            f"```python\n{code_text}\n```"
        )
        llm_result = _call_llm_text(
            prompt=prompt,
            engine=self.llm_engine or "gpt-3.5-turbo",
            max_tokens=300,
            temperature=self.temperature,
            chars_per_token=chars_per_token,
        )
        feedback_text = llm_result["text"]
        usage = llm_result["token_usage"]
        api_called = bool(llm_result.get("api_called", False))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "feedback_text": feedback_text,
            "latency_ms": latency_ms,
            "api_called": api_called,
            "token_usage": usage,
        }


class Refiner:
    """Refiner generates next code using rendered prompt."""

    def __init__(self, dry_run: bool, llm_engine: str | None = None, temperature: float = 0.0) -> None:
        self.dry_run = dry_run
        self.llm_engine = llm_engine
        self.temperature = temperature

    def _dry_refine(self, task: Dict[str, Any], current_code: str, rendered_prompt: str) -> str:
        # Dry-run backend: deterministic behavior for smoke-test closure validation.
        if "pass" in current_code and task.get("canonical_solution"):
            return f"{task.get('code_prompt', '').rstrip()}\n{task['canonical_solution']}\n"
        if "return" not in current_code and task.get("entry_point"):
            return current_code + "\n    return None\n"
        return current_code

    @staticmethod
    def _estimate_tokens(text: str, chars_per_token: float) -> int:
        return _estimate_tokens(text, chars_per_token)

    @staticmethod
    def _extract_usage(api_output: Any) -> Dict[str, int]:
        return _extract_usage(api_output)

    def refine(
        self,
        task: Dict[str, Any],
        current_code: str,
        rendered_prompt: str,
        chars_per_token: float = 4.0,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if self.dry_run:
            refined = self._dry_refine(task=task, current_code=current_code, rendered_prompt=rendered_prompt)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "refined_code": refined,
                "latency_ms": latency_ms,
                "api_called": False,
                "token_usage": {
                    "prompt_tokens": self._estimate_tokens(rendered_prompt, chars_per_token),
                    "completion_tokens": self._estimate_tokens(refined, chars_per_token),
                    "total_tokens": self._estimate_tokens(rendered_prompt + refined, chars_per_token),
                    "usage_from_api": False,
                },
            }

        llm_result = _call_llm_text(
            prompt=rendered_prompt,
            engine=self.llm_engine or "gpt-3.5-turbo",
            max_tokens=800,
            temperature=self.temperature,
            chars_per_token=chars_per_token,
        )
        refined = llm_result["text"]
        usage = llm_result["token_usage"]
        api_called = bool(llm_result.get("api_called", False))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {"refined_code": refined, "latency_ms": latency_ms, "api_called": api_called, "token_usage": usage}


def _load_tasks(dataset_path: str) -> List[Dict[str, Any]]:
    """Load BigCodeBench tasks from JSONL or a HuggingFace datasets save_to_disk directory."""
    path = os.path.abspath(dataset_path)
    tasks: List[Dict[str, Any]] = []
    if os.path.isdir(path):
        try:
            from datasets import load_from_disk
        except Exception as exc:
            raise RuntimeError(
                "Loading a BigCodeBench dataset directory requires the `datasets` and `pyarrow` packages. "
                "Install with `pip install -r requirements.txt`."
            ) from exc
        dataset = load_from_disk(path)
        for row in dataset:
            item = dict(row)
            # Keep the JSONL task schema used by the Self-Refine runner.
            tasks.append({
                "task_id": item.get("task_id", ""),
                "complete_prompt": item.get("complete_prompt", ""),
                "instruct_prompt": item.get("instruct_prompt", ""),
                "canonical_solution": item.get("canonical_solution", ""),
                "code_prompt": item.get("code_prompt", ""),
                "test": item.get("test", ""),
                "entry_point": item.get("entry_point", ""),
                "doc_struct": item.get("doc_struct", ""),
                "libs": item.get("libs", ""),
            })
    else:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                tasks.append(json.loads(line))
    if not tasks:
        raise ValueError(f"No tasks found in {dataset_path}")
    return tasks


def _select_tasks(
    all_tasks: List[Dict[str, Any]],
    task_id: str | None,
    num_tasks: int | None,
    all_tasks_flag: bool,
) -> List[Dict[str, Any]]:
    if task_id:
        chosen = [t for t in all_tasks if t.get("task_id") == task_id]
        if not chosen:
            raise ValueError(f"task_id {task_id} not found in dataset")
        return chosen
    if all_tasks_flag:
        return list(all_tasks)
    if num_tasks is not None and num_tasks > 0:
        return all_tasks[: min(num_tasks, len(all_tasks))]
    return [all_tasks[0]]


def _code_hash(code_text: str) -> str:
    return hashlib.sha256(code_text.encode("utf-8")).hexdigest()[:16]


def _load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _initial_controls(cfg: Dict[str, Any]) -> Dict[str, float]:
    return dict(cfg["initial_controls"])


def _initial_draft(task: Dict[str, Any], dry_run: bool) -> str:
    if dry_run:
        return f"{task.get('code_prompt', '').rstrip()}\n    pass\n"
    return task.get("complete_prompt", task.get("code_prompt", ""))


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
    cfg = _load_config(args.config)
    if args.seed is not None:
        set_global_seed(args.seed)
    if args.llm_engine:
        cfg["llm_engine"] = args.llm_engine
    if args.temperature is not None:
        cfg["temperature"] = args.temperature
    if args.save_dir:
        cfg["save_dir"] = args.save_dir
    if args.mode:
        cfg["mode"] = args.mode
    if args.max_iters is not None:
        cfg["max_iters"] = args.max_iters

    all_tasks = _load_tasks(args.dataset_path)
    tasks = _select_tasks(
        all_tasks=all_tasks,
        task_id=args.task_id,
        num_tasks=args.num_tasks,
        all_tasks_flag=args.all_tasks,
    )

    evaluator = CodeQualityEvaluator(weights=cfg["evaluator_weights"])
    controller = PIDController(
        mode=cfg["mode"],
        kp=float(cfg["kp"]),
        ki=float(cfg["ki"]),
        kd=float(cfg["kd"]),
        integral_clip=tuple(cfg["integral_clip"]),
        output_clip=tuple(cfg["output_clip"]),
        use_ema_smoothing=bool(cfg.get("use_ema_smoothing", False)),
        ema_alpha=float(cfg.get("ema_alpha", 0.3)),
        anti_windup=bool(cfg.get("anti_windup", True)),
        control_bounds={k: tuple(v) for k, v in cfg["control_bounds"].items()},
    )
    reviewer = Reviewer(
        dry_run=args.dry_run,
        llm_engine=cfg.get("llm_engine"),
        temperature=float(cfg.get("temperature", 0.0)),
    )
    refiner = Refiner(
        dry_run=args.dry_run,
        llm_engine=cfg.get("llm_engine"),
        temperature=float(cfg.get("temperature", 0.0)),
    )
    logger = JsonlLogger(save_dir=cfg["save_dir"], run_name=f"mode_{cfg['mode']}")
    final_solutions: List[Dict[str, Any]] = []
    total_reviewer_prompt_tokens = 0
    total_reviewer_completion_tokens = 0
    total_refiner_prompt_tokens = 0
    total_refiner_completion_tokens = 0
    total_reviewer_latency_ms = 0.0
    total_refiner_latency_ms = 0.0
    total_reviewer_api_calls = 0
    total_refiner_api_calls = 0

    chars_per_token = float(cfg.get("token_counting", {}).get("chars_per_token", 4.0))
    costing_cfg = cfg.get("costing", {})
    costing_enabled = bool(costing_cfg.get("enabled", False))
    prompt_cost_per_1k = float(costing_cfg.get("prompt_cost_per_1k", 0.0))
    completion_cost_per_1k = float(costing_cfg.get("completion_cost_per_1k", 0.0))

    min_delta = float(cfg["stop_conditions"]["min_improvement_delta"])
    patience = int(cfg["stop_conditions"]["no_improvement_patience"])
    require_all_tests = bool(cfg["stop_conditions"]["all_visible_tests_passed"])

    for task in tasks:
        task_id = task.get("task_id", "unknown")
        controller.reset()
        controls = _initial_controls(cfg)
        current_code = _initial_draft(task=task, dry_run=args.dry_run)
        prev_score = None
        stagnant_rounds = 0
        stop_reason = "max_iters_reached"

        for iteration in range(int(cfg["max_iters"])):
            review_result = reviewer.review(
                task=task,
                code_text=current_code,
                chars_per_token=chars_per_token,
            )
            feedback_text = review_result["feedback_text"]
            reviewer_latency_ms = float(review_result.get("latency_ms", 0.0))
            reviewer_api_called = bool(review_result.get("api_called", False))
            reviewer_usage = review_result.get("token_usage", {})
            evaluator_scores = evaluator.evaluate(task=task, code_text=current_code)
            target_scores = {"composite_score": float(cfg["target_score"])}

            ctrl = controller.update(
                score_dict=evaluator_scores,
                target_dict=target_scores,
                controls_before=controls,
            )
            controls_after = ctrl["controls_after"]

            rendered_prompt = render_refine_prompt(
                task=task,
                current_code=current_code,
                feedback_text=feedback_text,
                controls=controls_after,
            )

            improvement = 0.0 if prev_score is None else evaluator_scores["composite_score"] - prev_score
            prev_score = evaluator_scores["composite_score"]
            if improvement < min_delta:
                stagnant_rounds += 1
            else:
                stagnant_rounds = 0

            iter_record = {
                "task_id": task_id,
                "iteration": iteration,
                "code_hash": _code_hash(current_code),
                "feedback_text": feedback_text,
                "evaluator_scores": evaluator_scores,
                "target_scores": target_scores,
                "error": ctrl["error"],
                "p_term": ctrl["p_term"],
                "i_term": ctrl["i_term"],
                "d_term": ctrl["d_term"],
                "u": ctrl["u"],
                "controls_before": ctrl["controls_before"],
                "controls_after": controls_after,
                "rendered_prompt": rendered_prompt,
                "reviewer_latency_ms": reviewer_latency_ms,
                "reviewer_token_usage": reviewer_usage,
                "reviewer_api_called": reviewer_api_called,
                "refiner_latency_ms": None,
                "refiner_token_usage": None,
                "refiner_api_called": None,
                "iteration_cost_usd": None,
                "stop_reason": None,
            }

            rev_prompt_tok = int(reviewer_usage.get("prompt_tokens", 0) or 0)
            rev_comp_tok = int(reviewer_usage.get("completion_tokens", 0) or 0)
            total_reviewer_prompt_tokens += rev_prompt_tok
            total_reviewer_completion_tokens += rev_comp_tok
            total_reviewer_latency_ms += reviewer_latency_ms
            total_reviewer_api_calls += int(reviewer_api_called)

            should_stop = False
            if require_all_tests and evaluator_scores["visible_test_pass_rate"] >= 1.0:
                stop_reason = "all_visible_tests_passed"
                should_stop = True
            elif stagnant_rounds >= patience:
                stop_reason = "no_improvement"
                should_stop = True

            if should_stop:
                if costing_enabled:
                    iter_record["iteration_cost_usd"] = (
                        (rev_prompt_tok / 1000.0) * prompt_cost_per_1k
                        + (rev_comp_tok / 1000.0) * completion_cost_per_1k
                    )
                iter_record["stop_reason"] = stop_reason
                logger.log_iteration(iter_record)
                controls = controls_after
                break

            refine_result = refiner.refine(
                task=task,
                current_code=current_code,
                rendered_prompt=rendered_prompt,
                chars_per_token=chars_per_token,
            )
            next_code = refine_result["refined_code"]
            refiner_latency_ms = float(refine_result.get("latency_ms", 0.0))
            refiner_api_called = bool(refine_result.get("api_called", False))
            refiner_usage = refine_result.get("token_usage", {})
            ref_prompt_tok = int(refiner_usage.get("prompt_tokens", 0) or 0)
            ref_comp_tok = int(refiner_usage.get("completion_tokens", 0) or 0)
            total_refiner_prompt_tokens += ref_prompt_tok
            total_refiner_completion_tokens += ref_comp_tok
            total_refiner_latency_ms += refiner_latency_ms
            total_refiner_api_calls += int(refiner_api_called)

            iter_record["refiner_latency_ms"] = refiner_latency_ms
            iter_record["refiner_token_usage"] = refiner_usage
            iter_record["refiner_api_called"] = refiner_api_called
            if costing_enabled:
                iter_record["iteration_cost_usd"] = (
                    ((rev_prompt_tok + ref_prompt_tok) / 1000.0) * prompt_cost_per_1k
                    + ((rev_comp_tok + ref_comp_tok) / 1000.0) * completion_cost_per_1k
                )

            logger.log_iteration(iter_record)
            current_code = next_code
            controls = controls_after
        else:
            stop_reason = "max_iters_reached"

        logger.add_summary_row(
            {
                "task_id": task_id,
                "mode": cfg["mode"],
                "dry_run": args.dry_run,
                "final_code_hash": _code_hash(current_code),
                "final_controls": controls,
                "stop_reason": stop_reason,
            }
        )
        final_solutions.append(
            {
                "task_id": task_id,
                "solution": current_code,
                "mode": cfg["mode"],
                "dry_run": args.dry_run,
            }
        )

    total_prompt_tokens = total_reviewer_prompt_tokens + total_refiner_prompt_tokens
    total_completion_tokens = total_reviewer_completion_tokens + total_refiner_completion_tokens
    total_tokens = total_prompt_tokens + total_completion_tokens
    total_api_calls = total_reviewer_api_calls + total_refiner_api_calls
    estimated_total_cost_usd = (
        (total_prompt_tokens / 1000.0) * prompt_cost_per_1k
        + (total_completion_tokens / 1000.0) * completion_cost_per_1k
        if costing_enabled
        else None
    )

    logger.write_summary(
        extra={
            "config": cfg,
            "dataset_path": args.dataset_path,
            "cost_and_usage": {
                "costing_enabled": costing_enabled,
                "prompt_cost_per_1k": prompt_cost_per_1k,
                "completion_cost_per_1k": completion_cost_per_1k,
                "total_reviewer_prompt_tokens": total_reviewer_prompt_tokens,
                "total_reviewer_completion_tokens": total_reviewer_completion_tokens,
                "total_refiner_prompt_tokens": total_refiner_prompt_tokens,
                "total_refiner_completion_tokens": total_refiner_completion_tokens,
                "total_prompt_tokens": total_prompt_tokens,
                "total_completion_tokens": total_completion_tokens,
                "total_tokens": total_tokens,
                "total_reviewer_latency_ms": total_reviewer_latency_ms,
                "total_refiner_latency_ms": total_refiner_latency_ms,
                "total_reviewer_api_calls": total_reviewer_api_calls,
                "total_refiner_api_calls": total_refiner_api_calls,
                "total_api_calls": total_api_calls,
                "estimated_total_cost_usd": estimated_total_cost_usd,
            },
        }
    )
    final_solutions_path = os.path.join(logger.run_dir, "final_solutions.jsonl")
    with open(final_solutions_path, "w", encoding="utf-8") as f:
        for row in final_solutions:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {
        "run_dir": logger.run_dir,
        "summary_path": logger.summary_path,
        "iterations_path": logger.iter_path,
        "final_solutions_path": final_solutions_path,
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "total_tokens": total_tokens,
        "api_calls": total_api_calls,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PID-guided Self-Refine minimal closed-loop runner")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/pid_self_refine_bigcodebench.yaml",
        help="Path to YAML config.",
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default="data/tasks/bigcodebench_80/bigcodebench_80.jsonl",
        help="Path to local task jsonl.",
    )
    parser.add_argument("--task_id", type=str, default=None, help="Run only one task_id.")
    parser.add_argument(
        "--num_tasks",
        type=int,
        default=None,
        help="Run first N tasks from dataset when task_id is not set.",
    )
    parser.add_argument(
        "--all_tasks",
        action="store_true",
        help="Run all tasks in dataset when task_id is not set.",
    )
    parser.add_argument("--dry_run", action="store_true", help="Use deterministic reviewer/refiner backend.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducible task selection/control bookkeeping.")
    parser.add_argument("--llm_engine", type=str, default=None, help="Override llm_engine from the YAML config.")
    parser.add_argument("--temperature", type=float, default=None, help="Override sampling temperature from the YAML config.")
    parser.add_argument("--save_dir", type=str, default=None, help="Override save_dir from the YAML config.")
    parser.add_argument("--max_iters", type=int, default=None, help="Override max_iters in config.")
    parser.add_argument(
        "--mode",
        type=str,
        default=None,
        choices=["baseline", "p", "pi", "pid"],
        help="Override controller mode.",
    )
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    result = run(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
