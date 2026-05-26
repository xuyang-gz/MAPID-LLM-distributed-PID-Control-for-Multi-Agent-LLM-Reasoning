from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from marble.evaluator.evaluator import Evaluator


def _last_jsonl_record(path: Path) -> Dict[str, Any]:
    last_record: Dict[str, Any] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                last_record = json.loads(stripped)
    if not last_record:
        raise ValueError(f"No JSON record found in {path}")
    return last_record


def _is_research_record(record: Dict[str, Any]) -> bool:
    task = str(record.get("task", "")).lower()
    return "research" in task or "research idea" in task or "5q" in task


def _has_research_scores(task_evaluation: Dict[str, Any]) -> bool:
    return all(
        isinstance(task_evaluation.get(key), (int, float))
        for key in ("innovation", "safety", "feasibility")
    )


def _final_summary(record: Dict[str, Any]) -> str:
    iterations = record.get("iterations", [])
    if not iterations:
        return ""
    return str((iterations[-1] or {}).get("summary", ""))


def _clip_text(text: str, max_chars: int) -> str:
    text = str(text or "").strip()
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head
    return text[:head] + "\n\n[...truncated...]\n\n" + text[-tail:]


def _research_evaluation_text(
    record: Dict[str, Any],
    max_total_chars: int = 6000,
    max_agent_chars: int = 1200,
) -> str:
    summary = _final_summary(record)
    lowered = summary.lower()
    if (
        len(summary.strip()) >= 800
        and "model_prompting_fallback" not in lowered
        and "insufficient balance" not in lowered
    ):
        return _clip_text(summary, max_total_chars)

    chunks: List[str] = []
    for iteration in record.get("iterations", []):
        for item in (iteration or {}).get("task_results", []):
            agent_id = str((item or {}).get("agent_id", "agent"))
            result = str((item or {}).get("result", ""))
            if result:
                chunks.append(f"[{agent_id}]\n{_clip_text(result, max_agent_chars)}")
    text = "\n\n".join(chunks) if chunks else summary
    return _clip_text(text, max_total_chars)


def _iter_result_paths(paths: Iterable[str]) -> List[Path]:
    result_paths: List[Path] = []
    for raw_path in paths:
        path = Path(raw_path)
        if path.is_dir():
            result_paths.extend(sorted(path.glob("*research*.jsonl")))
        else:
            result_paths.append(path)
    return result_paths


def repair_file(
    path: Path,
    force: bool = False,
    llm_model: Optional[str] = None,
    max_task_chars: int = 4000,
    max_result_chars: int = 6000,
) -> bool:
    record = _last_jsonl_record(path)
    if not _is_research_record(record):
        return False
    task_evaluation = record.get("task_evaluation", {})
    existing_source = str(task_evaluation.get("evaluation_source", ""))
    if (
        _has_research_scores(task_evaluation)
        and existing_source != "heuristic_fallback"
        and not force
    ):
        return False

    evaluation_text = _research_evaluation_text(
        record,
        max_total_chars=max_result_chars,
        max_agent_chars=max(800, max_result_chars // 5),
    )
    if llm_model:
        evaluator = Evaluator(
            metrics_config={
                "evaluate_llm": llm_model,
                "research_allow_fallback": False,
                "research_task_eval_max_task_chars": max_task_chars,
                "research_task_eval_max_result_chars": max_result_chars,
            }
        )
        evaluator.evaluate_task_research(str(record.get("task", "")), evaluation_text)
        task_evaluation = evaluator.metrics.get("task_evaluation", {})
        if task_evaluation.get("evaluation_source") != "llm_evaluator":
            print(f"llm_evaluator_failed {path}: {task_evaluation}")
            return False
        record["task_evaluation"] = task_evaluation
    else:
        evaluator = Evaluator(metrics_config={})
        record["task_evaluation"] = evaluator.fallback_research_ratings(evaluation_text)
    path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Repair missing Research task_evaluation fields in JSONL outputs."
    )
    parser.add_argument("paths", nargs="+", help="Research JSONL files or output directories.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing innovation/safety/feasibility scores.",
    )
    parser.add_argument(
        "--llm-model",
        help="Use this LLM evaluator and write scores only when LLM parsing succeeds.",
    )
    parser.add_argument(
        "--max-task-chars",
        type=int,
        default=4000,
        help="Maximum task characters sent to the LLM evaluator.",
    )
    parser.add_argument(
        "--max-result-chars",
        type=int,
        default=6000,
        help="Maximum result characters sent to the LLM evaluator.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repaired = 0
    for path in _iter_result_paths(args.paths):
        if repair_file(
            path,
            force=args.force,
            llm_model=args.llm_model,
            max_task_chars=args.max_task_chars,
            max_result_chars=args.max_result_chars,
        ):
            repaired += 1
            print(f"repaired {path}")
    print(f"repaired_count={repaired}")


if __name__ == "__main__":
    main()
