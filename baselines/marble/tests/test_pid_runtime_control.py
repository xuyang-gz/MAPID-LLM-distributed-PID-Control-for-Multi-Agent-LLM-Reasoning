from types import SimpleNamespace

import marble.agent.base_agent as base_agent_module
from marble.agent.base_agent import BaseAgent
from marble.control import ControlAdapter


class StubEnv:
    action_handler_descriptions = {}

    def apply_action(self, agent_id: str, action_name: str, arguments):
        raise AssertionError("apply_action should not be called in this test")


class StubGraph:
    relationships = []
    agents = {}


def test_control_adapter_builds_runtime_hyperparameters() -> None:
    adapter = ControlAdapter(
        [
            "reasoning_depth",
            "critique_strength",
            "tool_budget",
            "response_strictness",
        ]
    )

    runtime_control = adapter.build_runtime_control(
        [0.9, 0.8, 0.0, 0.95], scenario="coding"
    )

    assert 0.0 <= runtime_control["temperature"] <= 1.2
    assert 0.1 <= runtime_control["top_p"] <= 1.0
    assert runtime_control["max_token_num"] >= 128
    assert runtime_control["tool_call_budget"] == 0


def test_base_agent_act_passes_runtime_control_to_model(monkeypatch) -> None:
    captured = {}

    def fake_model_prompting(**kwargs):
        captured.update(kwargs)
        return [SimpleNamespace(content="ok", tool_calls=None)]

    monkeypatch.setattr(base_agent_module, "model_prompting", fake_model_prompting)
    monkeypatch.setattr(base_agent_module, "token_counter", lambda **kwargs: 0)

    agent = BaseAgent(
        config={
            "agent_id": "agent1",
            "profile": "runtime-control tester",
            "llm": {
                "model": "deepseek-chat",
                "temperature": 0.4,
                "top_p": 0.9,
                "max_token_num": 600,
            },
        },
        env=StubEnv(),
    )
    agent.set_agent_graph(StubGraph())

    output, communication = agent.act(
        "solve the task",
        control_text="PID guidance",
        runtime_control={
            "temperature": 0.2,
            "top_p": 0.7,
            "max_token_num": 700,
            "tool_call_budget": 0,
        },
    )

    assert output.startswith("Result from the model:ok")
    assert communication is None
    assert captured["temperature"] == 0.2
    assert captured["top_p"] == 0.7
    assert captured["max_token_num"] == 700
    assert "tools" not in captured
    assert agent.current_runtime_control["tool_call_budget"] == 0
    assert agent.get_local_observation_snapshot()["runtime_control"]["tool_call_budget"] == 0
    assert agent.get_local_observation_snapshot()["token_delta"] >= 0
    assert agent.get_local_observation_snapshot()["semantic_self_report"]["confidence"] >= 0.0
    assert agent.get_local_observation_snapshot()["semantic_self_report"]["self_quality"] >= 0.0
