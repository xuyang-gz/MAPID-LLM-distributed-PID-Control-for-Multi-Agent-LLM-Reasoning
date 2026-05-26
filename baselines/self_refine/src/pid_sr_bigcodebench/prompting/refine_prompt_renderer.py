from __future__ import annotations

from typing import Dict, Any


def _level(x: float) -> str:
    if x < 0.34:
        return "low"
    if x < 0.67:
        return "medium"
    return "high"


def _patch_policy(patch_scope: float) -> str:
    if patch_scope < 0.34:
        return "Prefer minimal local edits. Do not rewrite whole function."
    if patch_scope < 0.67:
        return "Use moderate edits, prioritize targeted fixes first."
    return "Larger refactor is allowed if needed for correctness."


def render_refine_prompt(
    task: Dict[str, Any],
    current_code: str,
    feedback_text: str,
    controls: Dict[str, float],
) -> str:
    """Render a refine prompt with explicit control-vector semantics."""

    critique_strength = float(controls["critique_strength"])
    patch_scope = float(controls["patch_scope"])
    edge_case_focus = float(controls["edge_case_focus"])
    simplicity_bias = float(controls["simplicity_bias"])
    consistency_strength = float(controls["consistency_strength"])
    test_alignment_focus = float(controls["test_alignment_focus"])

    guidance = [
        f"Critique depth: {_level(critique_strength)} ({critique_strength:.2f}).",
        _patch_policy(patch_scope),
        f"Edge-case focus: {_level(edge_case_focus)} ({edge_case_focus:.2f}). Explicitly reason about boundary inputs.",
        f"Simplicity bias: {_level(simplicity_bias)} ({simplicity_bias:.2f}). Prefer simpler logic when equivalent.",
        f"Consistency enforcement: {_level(consistency_strength)} ({consistency_strength:.2f}). Keep style and behavior coherent.",
        f"Test alignment focus: {_level(test_alignment_focus)} ({test_alignment_focus:.2f}). Prioritize visible tests and entry-point contract.",
    ]

    prompt = f"""You are refining Python code for a benchmark task.

Task ID: {task.get('task_id', 'N/A')}
Instruction:
{task.get('instruct_prompt', '').strip()}

Reviewer feedback (natural language):
{feedback_text.strip()}

Control vector (must be followed):
- critique_strength={critique_strength:.3f}
- patch_scope={patch_scope:.3f}
- edge_case_focus={edge_case_focus:.3f}
- simplicity_bias={simplicity_bias:.3f}
- consistency_strength={consistency_strength:.3f}
- test_alignment_focus={test_alignment_focus:.3f}

Operational guidance:
- {guidance[0]}
- {guidance[1]}
- {guidance[2]}
- {guidance[3]}
- {guidance[4]}
- {guidance[5]}

Current code:
```python
{current_code}
```

Return improved Python code only. Do not add explanations.
"""
    return prompt

