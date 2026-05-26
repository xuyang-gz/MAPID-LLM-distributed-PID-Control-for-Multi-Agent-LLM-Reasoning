from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List

import requests

from .controls import render_directives
from .pid import ControlBox, DistributedPID, PIDGains

ROLE_SETS = {
    "math": ["Problem Analyzer", "Solution Designer", "Computation Executor", "Verification Agent", "Result Synthesizer"],
    "bigcodebench": ["Spec Analyst", "Implementation Agent", "Edge-Case Tester", "Code Reviewer", "Integrator"],
}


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


def _estimate_tokens(text: str, chars_per_token: float = 4.0) -> int:
    return int(max(1, round(len(text or "") / chars_per_token)))


def _usage_from_payload(payload: Any, prompt: str, completion: str) -> Dict[str, int]:
    usage = payload.get("usage", {}) if isinstance(payload, dict) else {}
    prompt_tokens = int(usage.get("prompt_tokens", 0) or _estimate_tokens(prompt))
    completion_tokens = int(usage.get("completion_tokens", 0) or _estimate_tokens(completion))
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": int(usage.get("total_tokens", prompt_tokens + completion_tokens) or 0),
    }


def call_llm(prompt: str, *, model: str, temperature: float, max_tokens: int, dry_run: bool = False) -> Dict[str, Any]:
    if dry_run:
        text = "Dry-run response. Final answer: DRY_RUN"
        return {"text": text, "usage": _usage_from_payload({}, prompt, text), "api_called": False, "latency_ms": 0.0}
    api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL") or os.environ.get("DEEPSEEK_BASE_URL") or "https://api.openai.com/v1"
    if not api_key:
        raise EnvironmentError("Set OPENAI_API_KEY or DEEPSEEK_API_KEY, or run with --dry-run.")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    t0 = time.perf_counter()
    resp = requests.post(base_url.rstrip("/") + "/chat/completions", headers={"Authorization": f"Bearer {api_key}"}, json=payload, timeout=180)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    resp.raise_for_status()
    data = resp.json()
    text = data.get("choices", [{}])[0].get("message", {}).get("content", "")
    return {"text": text, "usage": _usage_from_payload(data, prompt, text), "api_called": True, "latency_ms": latency_ms}


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def load_math(path: Path) -> List[Dict[str, Any]]:
    rows = _load_jsonl(path)
    out = []
    for i, row in enumerate(rows):
        out.append({
            "task_id": str(row.get("problem_id", row.get("id", i))),
            "problem": row.get("problem", row.get("source", "")),
            "gold_answer": row.get("gold_answer", row.get("answer", row.get("reference", ""))),
            "solution": row.get("solution", row.get("reference_solution", "")),
        })
    return out


def load_bigcodebench(path: Path) -> List[Dict[str, Any]]:
    if path.is_dir():
        from datasets import load_from_disk
        dataset = load_from_disk(str(path))
        return [dict(row) for row in dataset]
    return _load_jsonl(path)


def normalize_answer(text: str) -> str:
    text = str(text or "").strip()
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxed:
        text = boxed[-1]
    text = re.sub(r"(?i)^final answer\s*[:=]\s*", "", text)
    text = re.sub(r"(?i)^answer\s*[:=]\s*", "", text)
    text = text.replace("$", "").replace("\\", "")
    return re.sub(r"\s+", "", text).lower()


def extract_answer(text: str) -> str:
    for pattern in [r"(?i)final answer\s*[:=]\s*(.+)", r"\\boxed\{([^{}]+)\}"]:
        matches = re.findall(pattern, str(text), flags=re.S)
        if matches:
            return str(matches[-1]).strip().splitlines()[0]
    return str(text).strip().splitlines()[-1] if str(text).strip() else ""


def controller_for(args: argparse.Namespace) -> DistributedPID:
    gains = PIDGains(kp=[args.pid_kp] * 4, ki=[args.pid_ki] * 4, kd=[args.pid_kd] * 4)
    box = ControlBox.from_scalars(dims=4, c_min=0.1, c_max=1.0, u_limit=args.pid_step_limit, i_limit=args.pid_integral_limit)
    return DistributedPID(gains=gains, box=box, alpha=args.alpha)


def task_prompt(benchmark: str, task: Dict[str, Any]) -> str:
    if benchmark == "math":
        return f"Solve this MATH problem. End with `Final answer: ...`.\n\nProblem:\n{task['problem']}"
    prompt = task.get("instruct_prompt") or task.get("complete_prompt") or task.get("prompt") or task.get("code_prompt") or ""
    return f"Solve this BigCodeBench task. Return only the final Python code.\n\n{prompt}"


def evaluate_measurement(benchmark: str, task: Dict[str, Any], outputs: List[str]) -> List[float]:
    final = outputs[-1] if outputs else ""
    if benchmark == "math":
        pred = extract_answer(final)
        correct = normalize_answer(pred) == normalize_answer(task.get("gold_answer", ""))
        answer_signal = 1.0 if correct else 0.35
        step_signal = min(1.0, max(0.1, final.count("\n") / 12.0))
        symbol_signal = 0.8 if any(ch in final for ch in "=+-*/^") else 0.4
        consensus_signal = min(1.0, 0.3 + 0.1 * len(outputs))
        return [step_signal, 0.6, symbol_signal if not correct else 1.0, max(consensus_signal, answer_signal)]
    # BigCodeBench: before official execution, use prompt-level static proxies; official Pass@1 is computed from exported samples.
    code = final
    has_def = 1.0 if "def " in code or "class " in code else 0.35
    length_signal = min(1.0, max(0.1, len(code) / 2500.0))
    test_awareness = 0.7 if any(w in code.lower() for w in ["assert", "edge", "test", "raise"]) else 0.4
    clarity = 0.7 if "#" in code or "return" in code else 0.45
    return [length_signal, has_def, test_awareness, clarity]


def reference_from_measurement(y: List[float], mode: str) -> List[float]:
    if mode == "baseline":
        return [0.5, 0.5, 0.5, 0.5]
    # Higher residual means stronger prompt controls next round; kept inside control-space box.
    return [min(1.0, max(0.1, 0.55 + (0.85 - float(v)) * 0.5)) for v in y]


def run_task(args: argparse.Namespace, task: Dict[str, Any], controller: DistributedPID) -> Dict[str, Any]:
    roles = ROLE_SETS[args.benchmark]
    states = [controller.initialize_state([0.5, 0.5, 0.5, 0.5]) for _ in roles]
    neighbor_outputs = [""] * len(roles)
    traces = []
    usage_total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "api_calls": 0}
    base = task_prompt(args.benchmark, task)
    outputs: List[str] = []
    for round_idx in range(args.max_rounds):
        round_outputs = []
        for i, role in enumerate(roles):
            directive = "" if args.mode == "baseline" else render_directives(states[i].c)
            neighbor_context = "\n".join(f"Neighbor {j+1}: {o[:1200]}" for j, o in enumerate(neighbor_outputs) if o and j != i)
            prompt = f"Role: {role}\n{directive}\n\nTask:\n{base}\n\nNeighbor context from previous round:\n{neighbor_context}\n\nProduce your best contribution."
            llm = call_llm(prompt, model=args.model_name, temperature=args.temperature, max_tokens=args.max_tokens, dry_run=args.dry_run)
            text = llm["text"]
            round_outputs.append(text)
            for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                usage_total[k] += int(llm["usage"].get(k, 0) or 0)
            usage_total["api_calls"] += int(llm.get("api_called", False))
        outputs = round_outputs
        y = evaluate_measurement(args.benchmark, task, outputs)
        if args.mode != "baseline":
            next_states = []
            for i, state in enumerate(states):
                neighbor_controls = [states[j].c for j in range(len(states)) if j != i]
                reference = reference_from_measurement(y, args.mode)
                next_state, trace = controller.step(state, reference_control=reference, neighbor_controls=neighbor_controls)
                trace.update({"agent_index": i, "role": roles[i], "round": round_idx, "measurement": y, "reference_control": reference})
                traces.append(trace)
                next_states.append(next_state)
            states = next_states
        neighbor_outputs = round_outputs
    final = outputs[-1] if outputs else ""
    row = {"task_id": task.get("task_id", task.get("problem_id", "")), "benchmark": args.benchmark, "mode": args.mode, "final_output": final, "measurements": evaluate_measurement(args.benchmark, task, outputs), "pid_trace": traces, "token_usage": usage_total}
    if args.benchmark == "math":
        pred = extract_answer(final)
        row.update({"prediction": pred, "gold_answer": task.get("gold_answer", ""), "correct": normalize_answer(pred) == normalize_answer(task.get("gold_answer", ""))})
    else:
        row.update({"solution": final})
    return row


def run(args: argparse.Namespace) -> Dict[str, Any]:
    set_global_seed(args.seed)
    tasks = load_math(Path(args.dataset_path)) if args.benchmark == "math" else load_bigcodebench(Path(args.dataset_path))
    if args.limit is not None:
        tasks = tasks[: max(0, args.limit)]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    controller = controller_for(args)
    results_path = output_dir / "records.jsonl"
    samples_path = output_dir / "samples.jsonl"
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "api_calls": 0}
    correct = 0
    with results_path.open("w", encoding="utf-8") as out_f, samples_path.open("w", encoding="utf-8") as samples_f:
        for task in tasks:
            row = run_task(args, task, controller)
            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            usage = row.get("token_usage", {})
            for k in total_usage:
                total_usage[k] += int(usage.get(k, 0) or 0)
            if args.benchmark == "math":
                correct += int(row.get("correct", False))
            else:
                samples_f.write(json.dumps({"task_id": row.get("task_id"), "solution": row.get("solution", "")}, ensure_ascii=False) + "\n")
    summary = {"benchmark": args.benchmark, "mode": args.mode, "model_name": args.model_name, "seed": args.seed, "num_items": len(tasks), "records_path": str(results_path), "samples_path": str(samples_path), "token_usage": total_usage, "created_at": datetime.now().isoformat(timespec="seconds")}
    if args.benchmark == "math":
        summary["accuracy"] = correct / len(tasks) if tasks else 0.0
    (output_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Full MAPID/no-MAPID multi-agent runner for MATH and BigCodeBench")
    parser.add_argument("--benchmark", choices=["math", "bigcodebench"], required=True)
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--mode", choices=["baseline", "mapid"], default="mapid")
    parser.add_argument("--model-name", default="deepseek-chat")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-rounds", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--pid-kp", type=float, default=0.8)
    parser.add_argument("--pid-ki", type=float, default=0.3)
    parser.add_argument("--pid-kd", type=float, default=0.1)
    parser.add_argument("--pid-step-limit", type=float, default=0.1)
    parser.add_argument("--pid-integral-limit", type=float, default=4.0)
    parser.add_argument("--alpha", type=float, default=0.6)
    parser.add_argument("--dry-run", action="store_true")
    return parser


if __name__ == "__main__":
    print(json.dumps(run(build_arg_parser().parse_args()), ensure_ascii=False, indent=2))
