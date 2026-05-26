"""
Decentralized semantic reference synchronization protocol.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence


class DistributedReferenceProtocol:
    """
    Build local semantic payloads and synchronize references using only neighbor data.

    Scenario-specific paper dimensions are treated as control-space coordinates;
    priors are applied by dimension name when available and otherwise default to 0.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.default_target = float(self.config.get("target_score", 0.8))
        self.default_control = [
            float(value)
            for value in self.config.get(
                "target_control",
                self.config.get("c_init", [0.5, 0.5, 0.5, 0.5]),
            )
        ]
        self.control_dims = list(
            self.config.get(
                "control_dims",
                [
                    "reasoning_depth",
                    "critique_strength",
                    "tool_budget",
                    "response_strictness",
                ],
            )
        )
        self.reference_alignment_gain = float(
            self.config.get("reference_alignment_gain", 0.35)
        )
        self.reference_mix = float(self.config.get("reference_mix", 0.5))
        self.f_ref_mix = float(self.config.get("f_ref_mix", 0.65))
        self.c_min = [
            float(value)
            for value in self.config.get("c_min", [0.1, 0.1, 0.0, 0.1])
        ]
        self.c_max = [
            float(value)
            for value in self.config.get("c_max", [1.0, 1.0, 1.0, 1.0])
        ]

    def _clip(self, vector: Sequence[float]) -> List[float]:
        return [
            min(max(float(value), self.c_min[index]), self.c_max[index])
            for index, value in enumerate(vector)
        ]

    def _mean_vector(self, vectors: Sequence[Sequence[float]]) -> List[float]:
        if not vectors:
            return list(self.default_control)
        dims = len(vectors[0])
        return [
            sum(float(vector[dim_index]) for vector in vectors) / len(vectors)
            for dim_index in range(dims)
        ]

    def _scenario_prior(self, scenario: str) -> Dict[str, float]:
        priors: Dict[str, Dict[str, float]] = {
            "math": {
                "reasoning_steps": 0.15,
                "domain_knowledge_activation_range": 0.05,
                "mathematical_symbol_accuracy": 0.10,
                "consensus_formation_threshold": 0.10,
                "reasoning_depth": 0.15,
                "critique_strength": 0.10,
                "tool_budget": 0.05,
                "response_strictness": 0.10,
            },
            "coding": {
                "lines_of_code": 0.05,
                "cyclomatic_complexity": 0.15,
                "reasoning_depth": 0.05,
                "consistency": 0.15,
                "critique_strength": 0.15,
                "tool_budget": 0.05,
                "response_strictness": 0.15,
            },
            "research": {
                "search_breadth": 0.20,
                "search_depth": 0.05,
                "authority_bias": 0.05,
                "information_integration": 0.10,
                "reasoning_depth": 0.05,
                "critique_strength": 0.10,
                "tool_budget": 0.20,
                "response_strictness": 0.05,
            },
            "database": {
                "sql_query_complexity": 0.00,
                "evidence_collection_completeness": 0.15,
                "diagnostic_depth": 0.15,
                "collaboration_efficiency": 0.10,
                "reasoning_depth": 0.00,
                "critique_strength": 0.15,
                "tool_budget": 0.15,
                "response_strictness": 0.10,
            },
        }
        return priors.get(scenario.lower(), {})

    def _project_semantics_to_control(self, semantic_summary: Sequence[float]) -> List[float]:
        if not semantic_summary:
            return list(self.default_control)
        return self._clip(
            [
                float(semantic_summary[0]) if len(semantic_summary) > 0 else 0.5,
                float(semantic_summary[1]) if len(semantic_summary) > 1 else 0.5,
                float(semantic_summary[4]) if len(semantic_summary) > 4 else 0.5,
                float(semantic_summary[2]) if len(semantic_summary) > 2 else 0.5,
            ]
        )

    def _build_local_reference(
        self,
        local_metrics: Dict[str, Any],
        task_context: Dict[str, Any],
    ) -> List[float]:
        semantic_self_report = dict(local_metrics.get("semantic_self_report", {}))
        quality_gap = 1.0 - float(local_metrics.get("quality", self.default_target))
        coordination_gap = 1.0 - float(
            local_metrics.get("coordination", self.default_target)
        )
        consistency_gap = 1.0 - float(
            local_metrics.get("consistency", self.default_target)
        )
        correctness_gap = 1.0 - float(
            local_metrics.get("correctness", self.default_target)
        )
        usefulness_gap = 1.0 - float(
            local_metrics.get("usefulness", self.default_target)
        )
        confidence_gap = 1.0 - float(
            semantic_self_report.get(
                "confidence", local_metrics.get("confidence", self.default_target)
            )
        )
        self_report_quality_gap = 1.0 - float(
            semantic_self_report.get(
                "self_quality", local_metrics.get("quality", self.default_target)
            )
        )
        tool_reflection_gap = 1.0 - float(
            semantic_self_report.get("tool_reflection", self.default_target)
        )
        scenario_prior = self._scenario_prior(task_context.get("scenario", "general"))
        target_by_dim = {
            "reasoning_depth": (
                0.30
                + 0.25 * quality_gap
                + 0.15 * self_report_quality_gap
                + 0.10 * consistency_gap
            ),
            "critique_strength": (
                0.20
                + 0.30 * coordination_gap
                + 0.20 * confidence_gap
                + 0.05 * self_report_quality_gap
            ),
            "tool_budget": (
                0.15
                + 0.25 * usefulness_gap
                + 0.10 * quality_gap
                + 0.10 * tool_reflection_gap
            ),
            "response_strictness": 0.30 + 0.30 * correctness_gap + 0.15 * consistency_gap,
        }
        for dim, bias in scenario_prior.items():
            target_by_dim[dim] = target_by_dim.get(dim, 0.5) + bias
        return self._clip([target_by_dim.get(dim, 0.5) for dim in self.control_dims])

    def build_agent_payload(
        self,
        agent_id: str,
        local_metrics: Dict[str, Any],
        estimate: Sequence[float],
        task_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        semantic_summary = list(
            local_metrics.get("y_sum", local_metrics.get("semantic_summary", []))
        )
        local_reference = self._build_local_reference(local_metrics, task_context)
        semantic_projection = self._project_semantics_to_control(semantic_summary)
        local_observation = dict(local_metrics.get("local_observation", {}))
        if not local_observation:
            local_observation = {
                "agent_id": agent_id,
                "semantic_summary": list(semantic_summary),
                "self_score": float(local_metrics.get("local_score", self.default_target)),
                "confidence": float(local_metrics.get("confidence", self.default_target)),
            }
        payload = {
            "agent_id": agent_id,
            "local_score": float(local_metrics.get("local_score", self.default_target)),
            "correctness": float(local_metrics.get("correctness", self.default_target)),
            "quality": float(local_metrics.get("quality", self.default_target)),
            "coordination": float(local_metrics.get("coordination", self.default_target)),
            "consistency": float(local_metrics.get("consistency", self.default_target)),
            "confidence": float(local_metrics.get("confidence", self.default_target)),
            "usefulness": float(local_metrics.get("usefulness", self.default_target)),
            "semantic_summary": semantic_summary,
            "semantic_projection": semantic_projection,
            "local_reference": local_reference,
            "reference_estimate": list(estimate),
            "local_observation": local_observation,
            "semantic_self_report": dict(
                local_observation.get("semantic_self_report", {})
            ),
            "neighbor_recovered_metrics": dict(
                local_metrics.get("neighbor_recovered_metrics", {})
            ),
            "task_context": {
                "scenario": task_context.get("scenario", "general"),
                "round_idx": task_context.get("round_idx", 0),
                "task_id": task_context.get("task_id", task_context.get("task", "")),
            },
        }
        return payload

    def synchronize(
        self,
        payload: Dict[str, Any],
        neighbor_payloads: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
        local_estimate = list(payload.get("reference_estimate", self.default_control))
        neighbor_estimates = [
            list(neighbor_payload.get("reference_estimate", self.default_control))
            for neighbor_payload in neighbor_payloads
        ]
        aligned_estimate = list(local_estimate)
        if neighbor_estimates:
            neighbor_estimate_mean = self._mean_vector(neighbor_estimates)
            aligned_estimate = self._clip(
                [
                    local_estimate[dim_index]
                    + self.reference_alignment_gain
                    * (neighbor_estimate_mean[dim_index] - local_estimate[dim_index])
                    for dim_index in range(len(local_estimate))
                ]
            )

        neighbor_semantics = [
            list(neighbor_payload.get("semantic_summary", []))
            for neighbor_payload in neighbor_payloads
            if neighbor_payload.get("semantic_summary", [])
        ]
        neighbor_projection = (
            self._project_semantics_to_control(self._mean_vector(neighbor_semantics))
            if neighbor_semantics
            else list(payload.get("semantic_projection", self.default_control))
        )
        local_reference = list(payload.get("local_reference", self.default_control))
        reference_estimate = self._clip(
            [
                self.reference_mix
                * (
                    self.f_ref_mix * local_reference[dim_index]
                    + (1.0 - self.f_ref_mix) * neighbor_projection[dim_index]
                )
                + (1.0 - self.reference_mix) * aligned_estimate[dim_index]
                for dim_index in range(len(local_reference))
            ]
        )

        neighbor_scores = [
            float(neighbor_payload.get("local_score", self.default_target))
            for neighbor_payload in neighbor_payloads
        ]
        mean_neighbor_score = (
            sum(neighbor_scores) / len(neighbor_scores)
            if neighbor_scores
            else float(payload.get("local_score", self.default_target))
        )
        score_target = min(
            1.0,
            max(
                self.default_target,
                float(payload.get("correctness", self.default_target)),
                0.5 * float(payload.get("local_score", self.default_target))
                + 0.5 * mean_neighbor_score,
            ),
        )
        return {
            "score": score_target,
            "control": list(reference_estimate),
            "raw_reference": list(local_reference),
            "reference_estimate": list(reference_estimate),
            "neighbor_summary": {
                "neighbor_ids": [
                    str(neighbor_payload.get("agent_id", ""))
                    for neighbor_payload in neighbor_payloads
                ],
                "neighbor_scores": neighbor_scores,
                "neighbor_mean_score": mean_neighbor_score,
                "neighbor_semantic_projection": list(neighbor_projection),
                "neighbor_count": len(neighbor_payloads),
            },
            "messages": {
                "local_payload": dict(payload),
                "neighbor_payloads": [dict(neighbor_payload) for neighbor_payload in neighbor_payloads],
            },
        }
