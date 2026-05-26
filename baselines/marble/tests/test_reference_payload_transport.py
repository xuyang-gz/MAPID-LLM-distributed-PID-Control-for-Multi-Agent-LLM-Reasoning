from marble.agent.base_agent import BaseAgent


class DummyEnv:
    action_handler_descriptions = {}


def test_reference_payload_uses_agent_message_transport() -> None:
    agent1 = BaseAgent({"agent_id": "agent1", "profile": "builder"}, DummyEnv())
    agent2 = BaseAgent({"agent_id": "agent2", "profile": "reviewer"}, DummyEnv())

    payload = {"agent_id": "agent1", "reference_estimate": [0.4, 0.5, 0.6, 0.7]}
    agent1.send_reference_payload(round_idx=2, target_agent=agent2, payload=payload)

    drained = agent2.drain_reference_payloads(round_idx=2)
    assert drained[0]["from_agent_id"] == "agent1"
    assert drained[0]["payload"]["reference_estimate"] == [0.4, 0.5, 0.6, 0.7]

    session_ids = list(agent2.msg_box.keys())
    assert session_ids
    assert session_ids[0].startswith("__reference_sync__:2:agent1:agent2")
    assert agent2.msg_box[session_ids[0]]["agent1"][0][1].startswith(
        "{\"message_type\": \"reference_payload\""
    )
