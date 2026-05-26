"""
Reference tracking for prompt-level PID targets.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .distributed_reference_protocol import DistributedReferenceProtocol


class ReferenceTracker:
    """
    Maintain per-agent reference estimates and synchronize them via a decentralized protocol.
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
        self.reference_estimates: Dict[str, List[float]] = {}
        self.protocol = DistributedReferenceProtocol(self.config)

    def build_local_payloads(
        self,
        round_idx: int,
        metrics: Dict[str, Any],
        task_context: Optional[Dict[str, Any]],
        pid_states: Dict[str, Any],
    ) -> Dict[str, Dict[str, Any]]:
        task_context = dict(task_context or {})
        task_context["round_idx"] = round_idx
        per_agent_metrics = metrics.get("per_agent", {})
        previous_estimates = {
            agent_id: list(
                self.reference_estimates.get(
                    agent_id, getattr(state, "c", self.default_control)
                )
            )
            for agent_id, state in pid_states.items()
        }
        return {
            agent_id: self.protocol.build_agent_payload(
                agent_id=agent_id,
                local_metrics=per_agent_metrics.get(agent_id, {}),
                estimate=previous_estimates[agent_id],
                task_context=task_context,
            )
            for agent_id in pid_states.keys()
        }

    def synchronize_payloads(
        self,
        round_idx: int,
        task_context: Optional[Dict[str, Any]],
        local_payloads: Dict[str, Dict[str, Any]],
        received_payloads: Dict[str, List[Dict[str, Any]]],
    ) -> Dict[str, Dict[str, Any]]:
        task_context = dict(task_context or {})
        task_context["round_idx"] = round_idx
        targets: Dict[str, Dict[str, Any]] = {}
        next_estimates: Dict[str, List[float]] = {}
        for agent_id, payload in local_payloads.items():
            synchronized = self.protocol.synchronize(
                payload=payload,
                neighbor_payloads=received_payloads.get(agent_id, []),
            )
            next_estimates[agent_id] = list(synchronized["reference_estimate"])
            targets[agent_id] = {
                "score": float(synchronized["score"]),
                "control": list(synchronized["control"]),
                "raw_reference": list(synchronized["raw_reference"]),
                "reference_estimate": list(synchronized["reference_estimate"]),
                "y_sum": list(payload.get("semantic_summary", [])),
                "neighbor_summary": dict(synchronized["neighbor_summary"]),
                "messages": dict(synchronized["messages"]),
                "meta": {
                    "round_idx": round_idx,
                    "task_id": task_context.get("task_id", task_context.get("task", "")),
                    "mode": task_context.get("coordination_mode", ""),
                    "sync_mode": "decentralized_neighbor_consensus",
                },
            }
        self.reference_estimates = next_estimates
        return targets

    def get_targets_for_round(
        self,
        round_idx: int,
        metrics: Dict[str, Any],
        task_context: Optional[Dict[str, Any]],
        pid_states: Dict[str, Any],
        neighbor_map: Dict[str, List[str]],
    ) -> Dict[str, Dict[str, Any]]:
        local_payloads = self.build_local_payloads(
            round_idx=round_idx,
            metrics=metrics,
            task_context=task_context,
            pid_states=pid_states,
        )
        received_payloads = {
            agent_id: [
                local_payloads[neighbor_id]
                for neighbor_id in neighbor_map.get(agent_id, [])
                if neighbor_id in local_payloads
            ]
            for agent_id in pid_states.keys()
        }
        return self.synchronize_payloads(
            round_idx=round_idx,
            task_context=task_context,
            local_payloads=local_payloads,
            received_payloads=received_payloads,
        )

    def get_target(
        self,
        agent_id: str,
        round_idx: int,
        metrics: Dict[str, Any],
        task_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        targets = self.get_targets_for_round(
            round_idx=round_idx,
            metrics=metrics,
            task_context=task_context,
            pid_states={agent_id: type("StateProxy", (), {"c": self.default_control})()},
            neighbor_map={agent_id: []},
        )
        return targets[agent_id]
