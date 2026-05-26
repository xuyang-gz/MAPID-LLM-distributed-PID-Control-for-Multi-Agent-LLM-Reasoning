from marble.control import (
    ControlAdapter,
    DistributedPIDController,
    DistributedReferenceProtocol,
    ReferenceTracker,
    compute_fused_error,
)


class MockAgent:
    def __init__(self, agent_id: str):
        self.agent_id = agent_id
        self.pid_state = None
        self.calls = []
        self.reference_payload_inbox = []
        self.reference_payload_outbox = []

    def act(self, task: str, control_text: str = "", runtime_control=None):
        self.calls.append({"task": task, "control_text": control_text})
        return f"{self.agent_id}:{task}:{len(control_text)}", None

    def send_reference_payload(self, round_idx, target_agent, payload):
        message = {
            "round": round_idx,
            "from_agent_id": self.agent_id,
            "to_agent_id": target_agent.agent_id,
            "payload": dict(payload),
        }
        self.reference_payload_outbox.append(message)
        target_agent.receive_reference_payload(message)

    def receive_reference_payload(self, message):
        self.reference_payload_inbox.append(dict(message))

    def drain_reference_payloads(self, round_idx=None):
        drained = []
        retained = []
        for message in self.reference_payload_inbox:
            if round_idx is None or message.get("round") == round_idx:
                drained.append(dict(message))
            else:
                retained.append(dict(message))
        self.reference_payload_inbox = retained
        return drained

    def reset_reference_payload_outbox(self):
        self.reference_payload_outbox = []


def test_pid_smoke_loop_runs_two_rounds() -> None:
    controller = DistributedPIDController(
        {
            "control_dims": [
                "reasoning_depth",
                "critique_strength",
                "tool_budget",
                "response_strictness",
            ],
            "c_init": [0.5, 0.5, 0.5, 0.5],
        }
    )
    adapter = ControlAdapter(controller.control_dims)
    tracker = ReferenceTracker(
        {
            "target_score": 0.8,
            "c_init": [0.5, 0.5, 0.5, 0.5],
            "control_dims": controller.control_dims,
        }
    )
    agents = [MockAgent("agent1"), MockAgent("agent2")]
    states = {agent.agent_id: controller.initialize_state() for agent in agents}

    metrics = {
        "per_agent": {
            "agent1": {
                "local_score": 0.4,
                "correctness": 0.4,
                "coordination": 0.5,
                "usefulness": 0.45,
                "quality": 0.48,
                "cooperation": 0.5,
                "consistency": 0.44,
                "confidence": 0.6,
                "y_sum": [0.48, 0.5, 0.44, 0.45, 0.7, 0.6],
            },
            "agent2": {
                "local_score": 0.5,
                "correctness": 0.55,
                "coordination": 0.6,
                "usefulness": 0.5,
                "quality": 0.57,
                "cooperation": 0.6,
                "consistency": 0.52,
                "confidence": 0.65,
                "y_sum": [0.57, 0.6, 0.52, 0.5, 0.75, 0.65],
            },
        },
        "mean_local_score": 0.45,
        "coordination_score": 0.55,
        "system_prediction": {
            "quality": 0.5,
            "cooperation": 0.55,
            "consistency": 0.48,
            "confidence": 0.62,
        },
    }

    for round_idx in range(2):
        outputs = {}
        for agent in agents:
            agent.pid_state = states[agent.agent_id]
            control_text = adapter.render(agent.pid_state.c, "coding")
            output, _ = agent.act("fix bug", control_text=control_text)
            outputs[agent.agent_id] = output

        targets = tracker.get_targets_for_round(
            round_idx=round_idx,
            metrics=metrics,
            task_context={"task": "fix bug", "scenario": "coding"},
            pid_states=states,
            neighbor_map={"agent1": ["agent2"], "agent2": ["agent1"]},
        )

        for agent in agents:
            target = targets[agent.agent_id]
            neighbor_id = "agent2" if agent.agent_id == "agent1" else "agent1"
            error_vec = compute_fused_error(
                local_score=metrics["per_agent"][agent.agent_id]["local_score"],
                target_score=target["score"],
                neighbor_scores=[metrics["per_agent"][neighbor_id]["local_score"]],
                alpha=states[agent.agent_id].alpha,
                dims=4,
                control_vector=states[agent.agent_id].c,
                target_control_vector=target["control"],
                neighbor_control_vectors=[states[neighbor_id].c],
                score_correction_scale=0.1,
            )
            states[agent.agent_id], _ = controller.step(
                states[agent.agent_id], error_vec
            )

    assert all(agent.calls for agent in agents)
    assert states["agent1"].c != [0.5, 0.5, 0.5, 0.5]
    assert outputs["agent1"].startswith("agent1:fix bug")
    assert tracker.reference_estimates["agent1"] != [0.5, 0.5, 0.5, 0.5]
    assert targets["agent1"]["neighbor_summary"]["neighbor_semantic_projection"]
    assert targets["agent1"]["y_sum"]
    assert targets["agent1"]["messages"]["local_payload"]["agent_id"] == "agent1"
    assert targets["agent1"]["messages"]["local_payload"]["local_observation"]
    assert targets["agent1"]["messages"]["neighbor_payloads"][0]["agent_id"] == "agent2"


def test_pid_disabled_baseline_behavior() -> None:
    agent = MockAgent("agent1")
    output, _ = agent.act("baseline task", control_text="")

    assert output == "agent1:baseline task:0"
    assert agent.calls[0]["control_text"] == ""


def test_distributed_reference_protocol_uses_neighbor_payloads() -> None:
    protocol = DistributedReferenceProtocol(
        {
            "control_dims": [
                "reasoning_depth",
                "critique_strength",
                "tool_budget",
                "response_strictness",
            ],
            "c_init": [0.5, 0.5, 0.5, 0.5],
        }
    )

    agent1_payload = protocol.build_agent_payload(
        agent_id="agent1",
        local_metrics={
            "local_score": 0.4,
            "correctness": 0.45,
            "quality": 0.4,
            "coordination": 0.5,
            "consistency": 0.42,
            "confidence": 0.5,
            "usefulness": 0.46,
            "y_sum": [0.4, 0.5, 0.42, 0.46, 0.2, 0.5],
        },
        estimate=[0.5, 0.5, 0.5, 0.5],
        task_context={"scenario": "coding", "round_idx": 1, "task_id": "demo"},
    )
    agent2_payload = protocol.build_agent_payload(
        agent_id="agent2",
        local_metrics={
            "local_score": 0.8,
            "correctness": 0.82,
            "quality": 0.85,
            "coordination": 0.7,
            "consistency": 0.78,
            "confidence": 0.9,
            "usefulness": 0.74,
            "y_sum": [0.85, 0.7, 0.78, 0.74, 0.9, 0.9],
        },
        estimate=[0.8, 0.8, 0.8, 0.8],
        task_context={"scenario": "coding", "round_idx": 1, "task_id": "demo"},
    )

    synchronized = protocol.synchronize(agent1_payload, [agent2_payload])

    assert synchronized["neighbor_summary"]["neighbor_ids"] == ["agent2"]
    assert synchronized["reference_estimate"] != [0.5, 0.5, 0.5, 0.5]
    assert synchronized["messages"]["neighbor_payloads"][0]["agent_id"] == "agent2"


def test_reference_tracker_supports_agent_to_agent_payload_exchange() -> None:
    tracker = ReferenceTracker(
        {
            "target_score": 0.8,
            "c_init": [0.5, 0.5, 0.5, 0.5],
            "control_dims": [
                "reasoning_depth",
                "critique_strength",
                "tool_budget",
                "response_strictness",
            ],
        }
    )
    agents = {agent.agent_id: agent for agent in [MockAgent("agent1"), MockAgent("agent2")]}
    states = {
        "agent1": type("StateProxy", (), {"c": [0.5, 0.5, 0.5, 0.5]})(),
        "agent2": type("StateProxy", (), {"c": [0.6, 0.6, 0.6, 0.6]})(),
    }
    metrics = {
        "per_agent": {
            "agent1": {
                "local_score": 0.45,
                "correctness": 0.5,
                "coordination": 0.55,
                "usefulness": 0.5,
                "quality": 0.48,
                "consistency": 0.49,
                "confidence": 0.6,
                "y_sum": [0.48, 0.55, 0.49, 0.5, 0.65, 0.6],
            },
            "agent2": {
                "local_score": 0.7,
                "correctness": 0.72,
                "coordination": 0.68,
                "usefulness": 0.66,
                "quality": 0.7,
                "consistency": 0.69,
                "confidence": 0.75,
                "y_sum": [0.7, 0.68, 0.69, 0.66, 0.78, 0.75],
            },
        }
    }
    local_payloads = tracker.build_local_payloads(
        round_idx=3,
        metrics=metrics,
        task_context={"task": "fix bug", "scenario": "coding"},
        pid_states=states,
    )

    agents["agent1"].send_reference_payload(3, agents["agent2"], local_payloads["agent1"])
    agents["agent2"].send_reference_payload(3, agents["agent1"], local_payloads["agent2"])
    received_payloads = {
        agent_id: [message["payload"] for message in agent.drain_reference_payloads(3)]
        for agent_id, agent in agents.items()
    }
    targets = tracker.synchronize_payloads(
        round_idx=3,
        task_context={"task": "fix bug", "scenario": "coding"},
        local_payloads=local_payloads,
        received_payloads=received_payloads,
    )

    assert received_payloads["agent1"][0]["agent_id"] == "agent2"
    assert received_payloads["agent2"][0]["agent_id"] == "agent1"
    assert targets["agent1"]["messages"]["neighbor_payloads"][0]["agent_id"] == "agent2"
    assert targets["agent2"]["messages"]["neighbor_payloads"][0]["agent_id"] == "agent1"
