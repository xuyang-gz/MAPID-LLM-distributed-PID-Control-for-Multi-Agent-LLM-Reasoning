"""
Render control vectors into prompt-level and runtime control instructions.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence


class ControlAdapter:
    """
    Maps control vectors to executable prompt constraints.

    The paper names scenario-specific runtime controls (for example
    Lines of Code, Cyclomatic Complexity, Search Breadth, SQL Query
    Complexity). Internally these are projected to four actuator channels
    used by the executable prompt renderer: reasoning depth, critique or
    verification strength, tool/evidence budget, and response strictness.
    """

    DIMENSION_ALIASES = {
        # MAB-Coding / BigCodeBench runtime subset.
        "lines_of_code": "tool_budget",
        "loc": "tool_budget",
        "cyclomatic_complexity": "critique_strength",
        "reasoning_depth": "reasoning_depth",
        "consistency": "response_strictness",
        # MAB-Research runtime subset.
        "search_breadth": "tool_budget",
        "search_depth": "reasoning_depth",
        "authority_bias": "response_strictness",
        "information_integration": "critique_strength",
        # MAB-Database runtime subset.
        "sql_query_complexity": "reasoning_depth",
        "evidence_collection_completeness": "tool_budget",
        "diagnostic_depth": "critique_strength",
        "collaboration_efficiency": "response_strictness",
        # MATH runtime subset.
        "reasoning_steps": "reasoning_depth",
        "domain_knowledge_activation_range": "tool_budget",
        "mathematical_symbol_accuracy": "critique_strength",
        "consensus_formation_threshold": "response_strictness",
        # Legacy/generic names.
        "critique_strength": "critique_strength",
        "verification_strength": "critique_strength",
        "tool_budget": "tool_budget",
        "response_strictness": "response_strictness",
        "cooperation_intensity": "response_strictness",
    }

    def __init__(self, control_dims: Sequence[str]):
        self.control_dims = list(control_dims)

    def _resolve_levels(self, control_vector: Sequence[float]) -> Dict[str, float]:
        vector = [float(value) for value in control_vector]
        values: Dict[str, float] = {}
        for dim_name, value in zip(self.control_dims, vector):
            canonical = self.DIMENSION_ALIASES.get(str(dim_name), str(dim_name))
            values[canonical] = float(value)
        return {
            "reasoning_depth": values.get("reasoning_depth", 0.5),
            "critique_strength": values.get("critique_strength", 0.5),
            "tool_budget": values.get("tool_budget", 0.5),
            "response_strictness": values.get("response_strictness", 0.5),
        }

    def _common_constraints(self, values: Dict[str, float]) -> List[str]:
        reasoning_steps = max(2, min(8, round(2 + values["reasoning_depth"] * 6)))
        critique_rounds = max(0, min(3, round(values["critique_strength"] * 3)))
        tool_calls = max(0, min(4, round(values["tool_budget"] * 4)))
        strictness = "strictly" if values["response_strictness"] >= 0.7 else "clearly"
        return [
            f"Reasoning depth: keep the solution within {reasoning_steps} deliberate steps.",
            f"Critique strength: perform {critique_rounds} self-check pass(es) before finalizing.",
            f"Tool budget: use at most {tool_calls} tool or retrieval call(s) unless absolutely necessary.",
            f"Response strictness: {strictness} follow the requested output format and avoid irrelevant text.",
        ]

    def render(self, control_vector: Sequence[float], scenario: str = "general") -> str:
        values = self._resolve_levels(control_vector)
        constraints = self._common_constraints(values)
        normalized_scenario = scenario.lower()

        if normalized_scenario == "math":
            constraints.extend(
                [
                    "For math tasks, show only the essential derivation chain and verify arithmetic consistency.",
                    "If you revise an earlier result, explicitly state the corrected step.",
                ]
            )
        elif normalized_scenario == "coding":
            constraints.extend(
                [
                    "For coding tasks, prefer directly implementable changes over high-level discussion.",
                    "When critiquing, check edge cases, interfaces, and likely failure points before final output.",
                ]
            )
        elif normalized_scenario in {"research", "database"}:
            constraints.extend(
                [
                    "For research-style tasks, distinguish evidence, inference, and action items.",
                    "When coordinating with peers, reference useful upstream findings instead of repeating them.",
                ]
            )
        else:
            constraints.append(
                "When collaborating, incorporate relevant prior agent outputs and avoid duplicate work."
            )

        return "PID Control Guidance:\n- " + "\n- ".join(constraints)

    def build_runtime_control(
        self, control_vector: Sequence[float], scenario: str = "general"
    ) -> Dict[str, Any]:
        values = self._resolve_levels(control_vector)
        normalized_scenario = scenario.lower()

        base_temperature = {
            "math": 0.15,
            "coding": 0.20,
            "research": 0.35,
            "database": 0.25,
        }.get(normalized_scenario, 0.30)
        temperature = min(
            max(
                base_temperature
                + 0.35 * (1.0 - values["response_strictness"])
                - 0.15 * values["critique_strength"],
                0.0,
            ),
            1.2,
        )
        top_p = min(
            max(
                0.70
                + 0.15 * values["reasoning_depth"]
                + 0.10 * values["tool_budget"]
                - 0.15 * values["response_strictness"],
                0.10,
            ),
            1.0,
        )

        token_bias = {
            "math": 128,
            "coding": 192,
            "research": 256,
            "database": 128,
        }.get(normalized_scenario, 96)
        max_token_num = int(
            round(
                384
                + token_bias
                + (640 * values["reasoning_depth"])
                + (256 * values["critique_strength"])
            )
        )
        tool_call_budget = max(0, min(4, round(values["tool_budget"] * 4)))

        return {
            "temperature": round(temperature, 4),
            "top_p": round(top_p, 4),
            "max_token_num": max(128, min(max_token_num, 4096)),
            "tool_call_budget": tool_call_budget,
        }
