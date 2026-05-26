from marble.evaluator.evaluator import Evaluator


def test_evaluate_round_returns_semantic_feedback_fields() -> None:
    evaluator = Evaluator(metrics_config={})
    evaluator.metrics["planning_score"] = [4]
    evaluator.metrics["communication_score"] = [3]

    metrics = evaluator.evaluate_round(
        task="Implement and review a collaborative coding workflow",
        task_assignments={
            "agent1": "implement the workflow",
            "agent2": "review the workflow",
        },
        agent_results=[
            {
                "agent1": (
                    "Summary:\n- Implemented the workflow\n- Added review hooks\n"
                    "Result from the function: success"
                )
            },
            {
                "agent2": (
                    "Analysis:\nI reviewed agent1 output and provided feedback to "
                    "agent1. Final conclusion: consistent and ready."
                )
            },
        ],
        communications=[
            "agent1 to agent2: please review",
            "agent2 to agent1: reviewed and approved",
        ],
        summary="round summary",
    )

    agent1 = metrics["per_agent"]["agent1"]
    assert "quality" in agent1
    assert "cooperation" in agent1
    assert "consistency" in agent1
    assert "semantic_summary" in agent1
    assert "y_sum" in agent1
    assert "semantic_alignment" in agent1
    assert "local_observation" in agent1
    assert "neighbor_recovered_metrics" in agent1
    assert "distributed_metrics" in agent1
    assert len(agent1["semantic_summary"]) == 6
    assert len(agent1["y_sum"]) == 6
    assert metrics["y_sum_centroid"]
    assert metrics["neighbor_map"]
    assert "distributed_prediction" in metrics
    assert "quality" in metrics["system_prediction"]
    assert "cooperation" in metrics["system_prediction"]
    assert "consistency" in metrics["system_prediction"]
    assert "confidence" in metrics["system_prediction"]


def test_evaluate_round_respects_neighbor_map_for_recovery() -> None:
    evaluator = Evaluator(metrics_config={})
    evaluator.metrics["planning_score"] = [4]
    evaluator.metrics["communication_score"] = [3]

    metrics = evaluator.evaluate_round(
        task="Implement and review a collaborative coding workflow",
        task_assignments={
            "agent1": "implement the workflow",
            "agent2": "review the workflow",
            "agent3": "optimize the workflow",
        },
        agent_results=[
            {"agent1": "Implemented the workflow and shared with agent2."},
            {"agent2": "Reviewed agent1 output and responded to agent1."},
            {"agent3": "Optimized the workflow independently."},
        ],
        communications=[
            "agent1 to agent2: please review",
            "agent2 to agent1: reviewed and approved",
        ],
        summary="round summary",
        neighbor_map={
            "agent1": ["agent2"],
            "agent2": ["agent1"],
            "agent3": [],
        },
    )

    assert metrics["per_agent"]["agent1"]["neighbor_recovered_metrics"]["neighbor_ids"] == [
        "agent2"
    ]
    assert metrics["per_agent"]["agent3"]["neighbor_recovered_metrics"]["neighbor_count"] == 0


def test_evaluate_round_merges_agent_side_observations() -> None:
    evaluator = Evaluator(metrics_config={})
    evaluator.metrics["planning_score"] = [4]
    evaluator.metrics["communication_score"] = [3]

    metrics = evaluator.evaluate_round(
        task="Implement and review a collaborative coding workflow",
        task_assignments={"agent1": "implement the workflow"},
        agent_results=[{"agent1": "Implemented the workflow successfully."}],
        communications=[],
        summary="round summary",
        agent_observations={
            "agent1": {
                "token_delta": 321,
                "used_tool_call": True,
                "runtime_control": {"temperature": 0.2},
            }
        },
    )

    local_observation = metrics["per_agent"]["agent1"]["local_observation"]
    assert local_observation["token_delta"] == 321
    assert local_observation["used_tool_call"] is True
    assert local_observation["runtime_control"]["temperature"] == 0.2
    assert metrics["per_agent"]["agent1"]["semantic_self_report"] == {}
    assert "agent_efficiency_signal" in metrics["per_agent"]["agent1"]


def test_evaluate_round_preserves_semantic_self_report() -> None:
    evaluator = Evaluator(metrics_config={})
    evaluator.metrics["planning_score"] = [4]
    evaluator.metrics["communication_score"] = [3]

    metrics = evaluator.evaluate_round(
        task="Implement a workflow",
        task_assignments={"agent1": "implement the workflow"},
        agent_results=[{"agent1": "Implemented the workflow successfully."}],
        communications=[],
        summary="round summary",
        agent_observations={
            "agent1": {
                "semantic_self_report": {
                    "task_understanding": 0.8,
                    "response_discipline": 0.7,
                    "collaboration_readiness": 0.4,
                    "tool_reflection": 0.5,
                    "confidence": 0.9,
                    "self_quality": 0.85,
                }
            }
        },
    )

    assert metrics["per_agent"]["agent1"]["semantic_self_report"]["confidence"] == 0.9
    assert metrics["per_agent"]["agent1"]["self_report_quality"] == 0.85
