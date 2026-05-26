# marble/engine/engine.py

"""
The core engine module that coordinates agents within the environment.
"""
import json
import os
import random
from typing import Any, Dict, List, Optional, Union

from marble.agent import BaseAgent
from marble.configs.config import Config
from marble.control import (
    ControlAdapter,
    DistributedPIDController,
    PIDLogger,
    ReferenceMessageLogger,
    ReferenceTracker,
    compute_fused_error,
)
from marble.engine.engine_planner import EnginePlanner
from marble.environments import (
    BaseEnvironment,
    CodingEnvironment,
    DBEnvironment,
    MinecraftEnvironment,
    ResearchEnvironment,
    WebEnvironment,
    WorldSimulationEnvironment,
)
from marble.evaluator.evaluator import Evaluator
from marble.graph.agent_graph import AgentGraph
from marble.memory.base_memory import BaseMemory
from marble.memory.shared_memory import SharedMemory
from marble.utils.logger import get_logger

EnvType = Union[
    BaseEnvironment,
    WebEnvironment,
    ResearchEnvironment,
    WorldSimulationEnvironment,
    MinecraftEnvironment,
    DBEnvironment,
    CodingEnvironment,
]
AgentType = Union[BaseAgent]


class Engine:
    """
    The Engine class orchestrates the simulation, coordinating agents and the environment.
    """

    def _read_code_from_file(self, file_path: str) -> str:
        """
        Read code from a specified file path.

        Args:
            file_path (str): File path

        Returns:
            str: File content
        """
        try:
            with open(file_path, "r", encoding="utf-8") as file:
                return file.read()
        except IOError as e:
            self.logger.error(f"Failed to read code from {file_path}: {e}")
            return ""

    def __init__(self, config: Config):
        """
        Initialize the Engine with the given configuration.

        Args:
            config (Config): Configuration parameters.
        """
        self.logger = get_logger(self.__class__.__name__)
        self.config = config
        if config.seed is not None:
            self._set_seed(config.seed)
        self.planning_method = config.engine_planner.get("planning_method", "naive")
        # Initialize Environment
        self.environment = self._initialize_environment(config.environment)
        # Initialize Agents
        self.agents = self._initialize_agents(config.agents)
        # Initialize AgentGraph
        self.graph = AgentGraph(self.agents, config)
        for agent in self.agents:
            agent.set_agent_graph(self.graph)
        # Initialize Memory
        self.memory = self._initialize_memory(config.memory)
        # Initialize Evaluator
        self.evaluator = Evaluator(metrics_config=config.metrics)
        self.task = config.task.get("content", "")
        self.output_format = config.task.get(
            "output_format",
            "You are free to define your own output format to answer the task properly.",
        )
        self.coordinate_mode = config.coordination_mode
        self.pid_config = config.pid or {}
        self.pid_enabled = bool(self.pid_config.get("enabled", False))
        # Initialize EnginePlanner
        self.planner = EnginePlanner(
            agent_graph=self.graph,
            memory=self.memory,
            config=config.engine_planner,
            task=self.task,
            model=config.llm,
        )
        self.max_iterations = config.environment.get("max_iterations", 10)
        self.current_iteration = 0
        self.pid_controller: Optional[DistributedPIDController] = None
        self.reference_tracker: Optional[ReferenceTracker] = None
        self.control_adapter: Optional[ControlAdapter] = None
        self.pid_logger: Optional[PIDLogger] = None
        self.reference_message_logger: Optional[ReferenceMessageLogger] = None
        self.pid_states: Dict[str, Any] = {}
        self.pid_scenario = self._infer_pid_scenario()
        self._initialize_pid_layer()

        self.logger.info("Engine initialized.")

    def _set_seed(self, seed: Any) -> None:
        seed_value = int(seed)
        random.seed(seed_value)
        os.environ["MARBLE_SEED"] = str(seed_value)
        try:
            import numpy as np

            np.random.seed(seed_value)
        except Exception:
            pass

    def _get_solution_path(self) -> str:
        """
        Resolve solution.py path from environment.workspace_dir.
        """
        workspace_dir = self.config.environment.get("workspace_dir", "marble/workspace")
        return os.path.abspath(os.path.join(workspace_dir, "solution.py"))

    def _prepare_coding_workspace(self) -> None:
        """
        Reset transient coding workspace artifacts before a fresh run.
        """
        workspace_dir = self.config.environment.get("workspace_dir", "marble/workspace")
        workspace_dir = os.path.abspath(workspace_dir)
        os.makedirs(workspace_dir, exist_ok=True)
        for filename in ("solution.py", "advices.json"):
            candidate = os.path.join(workspace_dir, filename)
            if os.path.exists(candidate):
                os.remove(candidate)
                self.logger.info(f"Removed stale coding workspace artifact: {candidate}")

    def _default_code_quality_failure(self, code_path: str) -> Dict[str, Any]:
        """
        Provide a deterministic fallback code-quality payload when no code was produced.
        """
        return {
            "instruction_following": 1,
            "executability": 1,
            "consistency": 1,
            "quality": 1,
            "error": f"solution.py not found or empty: {code_path}",
        }

    def _initialize_environment(self, env_config: Dict[str, Any]) -> BaseEnvironment:
        """
        Initialize the environment based on configuration.

        Args:
            env_config (dict): Environment configuration.

        Returns:
            BaseEnvironment: An instance of the environment.

        Raises:
            ValueError: If the environment type is not supported.
        """
        env_type = env_config.get("type")

        if env_type == "Web":
            env1 = WebEnvironment(name="Web Environment", config=env_config)
            return env1
        elif env_type == "Base":
            env2 = BaseEnvironment(name="Base Environment", config=env_config)
            return env2
        elif env_type == "Research":
            env3 = ResearchEnvironment(name="Research Environment", config=env_config)
            return env3
        elif env_type == "Coding":
            env4 = CodingEnvironment(name="Coding Environment", config=env_config)
            return env4
        elif env_type == "WorldSimulation":
            env4 = WorldSimulationEnvironment(
                name="World Simulation Environment", config=env_config
            )
            return env4
        elif env_type == "Minecraft":
            env5 = MinecraftEnvironment(name="Minecraft Environment", config=env_config)
            return env5
        elif env_type == "DB":
            env6 = DBEnvironment(name="DB Environment", config=env_config)
            return env6
        else:
            raise ValueError(f"Unsupported environment type: {env_type}")

    def _initialize_agents(
        self, agent_configs: List[Dict[str, Any]]
    ) -> List[BaseAgent]:
        """
        Initialize agents based on configurations.

        Args:
            agent_configs (List[dict]): List of agent configurations.

        Returns:
            List[BaseAgent]: List of agent instances.
        """
        agents = []
        llm = self.config.llm
        for agent_config in agent_configs:
            agent_llm = agent_config.get(
                "llm", llm
            )  # use agent-specific LLM if provided
            agent_type = agent_config.get("type")
            agent = BaseAgent(
                config=agent_config, env=self.environment, model=agent_llm
            )
            agents.append(agent)
            self.logger.debug(
                f"Agent '{agent.agent_id}' of type '{agent_type}' using LLM '{agent_llm}' initialized."
            )
            if isinstance(self.environment, MinecraftEnvironment):
                assert "agent_id" in agent_config and "agent_port" in agent_config
                self.environment.register_agent(
                    agent_config.get("agent_id"), agent_config.get("agent_port")
                )
            self.logger.debug(
                f"Agent '{agent.agent_id}' of type '{agent_type}' initialized."
            )
        return agents

    def _initialize_memory(
        self, memory_config: Dict[str, Any]
    ) -> Union[SharedMemory, BaseMemory]:
        """
        Initialize the shared memory mechanism.

        Args:
            memory_config (dict): Memory configuration.

        Returns:
            BaseMemory: An instance of the memory module.
        """
        memory_type = memory_config.get("type", "SharedMemory")
        memory: Union[BaseMemory, SharedMemory, None] = None
        if memory_type == "SharedMemory":
            memory = SharedMemory()
        else:
            memory = BaseMemory()
        self.logger.debug(f"Memory of type '{memory_type}' initialized.")
        return memory

    def _infer_pid_scenario(self) -> str:
        env_type = str(self.config.environment.get("type", "")).lower()
        task_content = str(self.config.task.get("content", "")).lower()
        if "math" in task_content:
            return "math"
        if env_type == "coding":
            return "coding"
        if env_type == "db":
            return "database"
        if env_type in {"research", "web"}:
            return "research"
        return "general"

    def _initialize_pid_layer(self) -> None:
        if not self.pid_config:
            return

        self.pid_controller = DistributedPIDController(self.pid_config)
        self.reference_tracker = ReferenceTracker(self.pid_config)
        self.control_adapter = ControlAdapter(
            self.pid_config.get(
                "control_dims",
                [
                    "reasoning_depth",
                    "critique_strength",
                    "tool_budget",
                    "response_strictness",
                ],
            )
        )
        pid_log_path = self.pid_config.get("log_path", "logs/pid_trace.jsonl")
        self.pid_logger = PIDLogger(pid_log_path)
        reference_message_log_path = self.pid_config.get(
            "reference_message_log_path", "logs/reference_messages.jsonl"
        )
        self.reference_message_logger = ReferenceMessageLogger(reference_message_log_path)
        for agent in self.agents:
            state = self.pid_controller.initialize_state()
            self.pid_states[agent.agent_id] = state
            agent.pid_state = state

    def _get_control_text(self, agent_id: str) -> str:
        if not self.pid_enabled or not self.control_adapter:
            return ""
        state = self.pid_states.get(agent_id)
        if state is None:
            return ""
        return self.control_adapter.render(state.c, self.pid_scenario)

    def _get_runtime_control(self, agent_id: str) -> Dict[str, Any]:
        if not self.pid_enabled or not self.control_adapter:
            return {}
        state = self.pid_states.get(agent_id)
        if state is None:
            return {}
        return self.control_adapter.build_runtime_control(state.c, self.pid_scenario)

    def _build_pid_summary(self) -> Dict[str, Any]:
        if not self.pid_config:
            return {}
        trace_path = self.pid_config.get("log_path", "logs/pid_trace.jsonl")
        return {
            "enabled": self.pid_enabled,
            "scenario": self.pid_scenario,
            "trace_path": os.path.abspath(trace_path),
            "reference_message_trace_path": os.path.abspath(
                self.pid_config.get(
                    "reference_message_log_path", "logs/reference_messages.jsonl"
                )
            ),
            "control_dims": list(self.pid_config.get("control_dims", [])),
            "reference_sync": "decentralized_neighbor_consensus",
            "agents": {
                agent_id: {
                    "control_vector": list(state.c),
                    "runtime_control": self._get_runtime_control(agent_id),
                }
                for agent_id, state in self.pid_states.items()
            },
        }

    def _get_neighbor_ids(self, agent_id: str) -> List[str]:
        neighbors = set()
        for source, target, _relationship in self.graph.relationships:
            if source == agent_id:
                neighbors.add(target)
            elif target == agent_id:
                neighbors.add(source)
        return sorted(neighbors)

    def _extract_agent_results_map(
        self, agent_results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        results: Dict[str, Any] = {}
        for item in agent_results:
            if "agent_id" in item and "result" in item:
                results[str(item["agent_id"])] = item["result"]
                continue
            for agent_id, value in item.items():
                results[str(agent_id)] = value
        return results

    def _extract_agent_observations_map(self) -> Dict[str, Dict[str, Any]]:
        observations: Dict[str, Dict[str, Any]] = {}
        for agent in self.graph.get_all_agents():
            if hasattr(agent, "get_local_observation_snapshot"):
                observations[agent.agent_id] = agent.get_local_observation_snapshot()
            else:
                observations[agent.agent_id] = {}
        return observations

    def _dispatch_reference_payloads(
        self,
        round_idx: int,
        local_payloads: Dict[str, Dict[str, Any]],
        neighbor_map: Dict[str, List[str]],
    ) -> Dict[str, List[Dict[str, Any]]]:
        agents_by_id = {
            agent.agent_id: agent for agent in self.graph.get_all_agents()
        }
        for agent in agents_by_id.values():
            if hasattr(agent, "reset_reference_payload_outbox"):
                agent.reset_reference_payload_outbox()
        for sender_id, payload in local_payloads.items():
            sender = agents_by_id.get(sender_id)
            if sender is None:
                continue
            for neighbor_id in neighbor_map.get(sender_id, []):
                target_agent = agents_by_id.get(neighbor_id)
                if target_agent is None:
                    continue
                if hasattr(sender, "send_reference_payload"):
                    sender.send_reference_payload(round_idx, target_agent, payload)
        received_payloads: Dict[str, List[Dict[str, Any]]] = {}
        for agent_id, agent in agents_by_id.items():
            if hasattr(agent, "drain_reference_payloads"):
                deliveries = agent.drain_reference_payloads(round_idx)
                received_payloads[agent_id] = [
                    dict(delivery.get("payload", {})) for delivery in deliveries
                ]
            else:
                received_payloads[agent_id] = [
                    local_payloads[neighbor_id]
                    for neighbor_id in neighbor_map.get(agent_id, [])
                    if neighbor_id in local_payloads
                ]
        return received_payloads

    def _update_pid_for_round(
        self,
        round_idx: int,
        task_assignments: Dict[str, Any],
        agent_results: List[Dict[str, Any]],
        communications: List[Any],
        summary: str,
    ) -> Dict[str, Any]:
        if not self.pid_config:
            return {}

        neighbor_map = {
            agent.agent_id: self._get_neighbor_ids(agent.agent_id)
            for agent in self.graph.get_all_agents()
        }
        structured_metrics = self.evaluator.evaluate_round(
            task=self.task,
            agent_results=agent_results,
            task_assignments=task_assignments,
            communications=communications,
            summary=summary,
            neighbor_map=neighbor_map,
            agent_observations=self._extract_agent_observations_map(),
        )
        result_map = self._extract_agent_results_map(agent_results)
        task_context = {
            "task": self.task,
            "task_id": self.config.output.get("file_path", self.task),
            "coordination_mode": self.coordinate_mode,
            "scenario": self.pid_scenario,
        }
        pid_iteration: Dict[str, Any] = {}
        targets = {}
        received_payloads: Dict[str, List[Dict[str, Any]]] = {}
        if self.reference_tracker:
            local_payloads = self.reference_tracker.build_local_payloads(
                round_idx=round_idx,
                metrics=structured_metrics,
                task_context=task_context,
                pid_states=self.pid_states,
            )
            received_payloads = self._dispatch_reference_payloads(
                round_idx=round_idx,
                local_payloads=local_payloads,
                neighbor_map=neighbor_map,
            )
            targets = self.reference_tracker.synchronize_payloads(
                round_idx=round_idx,
                task_context=task_context,
                local_payloads=local_payloads,
                received_payloads=received_payloads,
            )

        for agent in self.graph.get_all_agents():
            agent_id = agent.agent_id
            metrics = structured_metrics.get("per_agent", {}).get(
                agent_id,
                {
                    "local_score": structured_metrics.get("mean_local_score", 0.0),
                    "coordination": structured_metrics.get("coordination_score", 0.0),
                    "usefulness": structured_metrics.get("mean_local_score", 0.0),
                    "tool_efficiency": 1.0,
                    "correctness": structured_metrics.get("planning_score", 0.0),
                },
            )
            neighbor_ids = neighbor_map.get(agent_id, [])
            neighbor_scores = [
                structured_metrics["per_agent"][neighbor_id]["local_score"]
                for neighbor_id in neighbor_ids
                if neighbor_id in structured_metrics.get("per_agent", {})
            ]
            state = self.pid_states.get(agent_id)
            target = targets.get(
                agent_id,
                {"score": 0.8, "control": [0.5, 0.5, 0.5, 0.5]},
            )
            reference_messages = dict(target.get("messages", {}))
            transport_outbound = []
            if hasattr(agent, "get_reference_payload_outbox_snapshot"):
                transport_outbound = agent.get_reference_payload_outbox_snapshot(
                    round_idx
                )
            reference_messages["transport"] = {
                "outbound": transport_outbound,
                "inbound": list(received_payloads.get(agent_id, [])),
            }
            error_vec: List[float] = []
            control_update: List[float] = [0.0] * len(target["control"])

            if self.pid_enabled and self.pid_controller and state is not None:
                neighbor_control_vectors = [
                    self.pid_states[neighbor_id].c
                    for neighbor_id in neighbor_ids
                    if neighbor_id in self.pid_states
                ]
                error_vec = compute_fused_error(
                    local_score=float(metrics["local_score"]),
                    target_score=float(target["score"]),
                    neighbor_scores=neighbor_scores,
                    alpha=float(state.alpha),
                    dims=len(state.c),
                    control_vector=state.c,
                    target_control_vector=target["control"],
                    neighbor_control_vectors=neighbor_control_vectors,
                    score_correction_scale=float(
                        self.pid_config.get("score_correction_scale", 0.1)
                    ),
                )
                next_state, control_update = self.pid_controller.step(state, error_vec)
                self.pid_states[agent_id] = next_state
                agent.pid_state = next_state
            elif state is not None:
                error_vec = [0.0] * len(state.c)

            pid_record = {
                "round": round_idx,
                "agent_id": agent_id,
                "control_vector": list(agent.pid_state.c) if agent.pid_state else [],
                "runtime_control": self._get_runtime_control(agent_id),
                "error_vector": error_vec,
                "control_update": control_update,
                "local_score": float(metrics["local_score"]),
                "target": target,
                "reference_messages": reference_messages,
                "neighbor_summary": {
                    "neighbor_ids": neighbor_ids,
                    "neighbor_scores": neighbor_scores,
                },
                "system_prediction": structured_metrics.get("system_prediction", {}),
                "pid_enabled": self.pid_enabled,
                "scenario": self.pid_scenario,
                "task_id": task_context["task_id"],
                "result_preview": str(result_map.get(agent_id, ""))[:200],
            }
            pid_iteration[agent_id] = pid_record
            if self.pid_logger:
                self.pid_logger.log_round(pid_record)
            if self.reference_message_logger:
                self.reference_message_logger.log_round(
                    round_idx=round_idx,
                    agent_id=agent_id,
                    local_payload=dict(reference_messages.get("local_payload", {})),
                    neighbor_payloads=list(
                        reference_messages.get("neighbor_payloads", [])
                    ),
                )

        return {"metrics": structured_metrics, "records": pid_iteration}

    def graph_coordinate(self) -> None:
        """
        Graph-based coordination mode.
        """
        try:
            summary_data = {
                "task": self.task,
                "coordination_mode": self.coordinate_mode,
                "iterations": [],
            }
            # Initial assignment: Distribute the overall task to each agent
            self.logger.info("Initial task distribution to all agents.")
            initial_tasks = {
                agent.agent_id: self.task for agent in self.graph.get_all_agents()
            }
            agents_results = []

            # Initialize iteration_data for the initial assignment to match iterative structure
            iteration_data = {
                "iteration": self.current_iteration + 1,
                "task_assignments": {},
                "task_results": [],
                "summary": "",
                "continue_simulation": True,
                "communications": [],
            }
            communications = []
            for agent_id, task in initial_tasks.items():
                try:
                    agent = self.graph.get_agent(agent_id)
                    self.logger.info(f"Assigning initial task to {agent_id}: {task}")
                    # Assign the task to the agent
                    iteration_data_task_assignments = iteration_data.get(
                        "task_assignments"
                    )
                    assert isinstance(iteration_data_task_assignments, dict)
                    iteration_data_task_assignments[agent_id] = task
                    result, communication = agent.act(
                        task,
                        control_text=self._get_control_text(agent_id),
                        runtime_control=self._get_runtime_control(agent_id),
                    )
                    self.logger.info(f"Processing result for agent '{agent.agent_id}'")
                    self.logger.info(f"Communication received: {communication}")
                    if communication:
                        self.logger.info(
                            f"Adding communication to list: {communication}"
                        )
                        communications.append(communication)
                    agents_results.append({agent_id: result})
                    # Record the result
                    task_result = {"agent_id": agent_id, "result": result}
                    iteration_data_task_results = iteration_data.get("task_results")
                    assert isinstance(iteration_data_task_results, list)
                    iteration_data_task_results.append(task_result)
                    self.logger.debug(
                        f"Agent '{agent_id}' completed initial task with result: {result}"
                    )
                except KeyError:
                    self.logger.error(f"Agent '{agent_id}' not found in the graph.")
                except Exception as e:
                    self.logger.error(
                        f"Error while executing initial task for agent '{agent_id}': {e}"
                    )
            iteration_data["communications"] = communications   #临时注释掉
            # Summarize outputs and update planner for the initial assignment
            summary = self._summarize_results(agents_results)
            self.logger.info(f"Initial Summary:\n{summary}")
            summary = self.planner.summarize_output(
                summary, self.task, self.output_format
            )
            iteration_data["summary"] = summary.content

            # Decide whether to continue or terminate after initial assignment
            if isinstance(self.environment, MinecraftEnvironment):
                try:
                    with open("../data/score.json", "r") as f:
                        block_hit_rate = json.load(f)[-1]["block_hit_rate"]
                except:
                    block_hit_rate = 0.0
                self.logger.info(
                    f"Using a rule-based EnginePlanner. block_hit_rate is {block_hit_rate}"
                )
                continue_simulation = int(block_hit_rate) != 1
            else:
                continue_simulation = self.planner.decide_next_step(agents_results)
            iteration_data["continue_simulation"] = continue_simulation
            if not continue_simulation:
                self.logger.info(
                    "EnginePlanner decided to terminate the simulation after initial assignment."
                )
            else:
                self.planner.update_progress(summary)
                self.current_iteration += 1

            summary_data["iterations"].append(iteration_data)

            # Evaluate communication
            if iteration_data["communications"]:
                iteration_data_communications = iteration_data.get("communications")
                assert isinstance(iteration_data_communications, list)
                communications_str = self._format_communications(iteration_data_communications)
                self.evaluator.evaluate_communication(self.task, communications_str)
                self.evaluator.metrics["communication_score"].append(-1)
            else:
                self.logger.info("No communications to evaluate")
                # Store -1 if communications are empty
                self.evaluator.metrics["communication_score"].append(-1)

            # Evaluate planning
            agent_profiles = self._get_agent_profiles()
            iteration_data_task_assignments = iteration_data.get("task_assignments")
            assert isinstance(iteration_data_task_assignments, dict)
            agent_tasks_str = self._format_agent_tasks(iteration_data_task_assignments)
            iteration_data_task_results = iteration_data.get("task_results")
            assert isinstance(iteration_data_task_results, list)
            results_str = self._format_results(iteration_data_task_results)
            iteration_data_summary = iteration_data.get("summary")
            assert isinstance(iteration_data_summary, str)
            self.evaluator.evaluate_planning(iteration_data_summary, agent_profiles, agent_tasks_str, results_str)
            self.evaluator.evaluate_kpi(self.task, results_str)
            self.evaluator.metrics["planning_score"].append(-1)
            iteration_data["pid"] = self._update_pid_for_round(
                round_idx=self.current_iteration,
                task_assignments=iteration_data["task_assignments"],
                agent_results=iteration_data["task_results"],
                communications=iteration_data["communications"],
                summary=iteration_data["summary"],
            )

            end_on_iter_0 = False
            if not continue_simulation:
                end_on_iter_0 = True

            while self.current_iteration < self.max_iterations and not end_on_iter_0:
                iteration_data = {
                    "iteration": self.current_iteration + 1,
                    "task_assignments": {},
                    "task_results": [],
                    "summary": "",
                    "continue_simulation": True,
                    "communications": [],
                    "total_milestones": 0,
                    "agent_kpis": {},
                }
                self.logger.info(f"Starting iteration {self.current_iteration}")

                current_agents = self.graph.get_all_agents()
                current_tasks = {}
                agents_results = []
                communications = []

                for agent in current_agents:
                    try:
                        # Each agent plans its own task
                        task = agent.plan_task()
                        current_tasks[agent.agent_id] = task
                        iteration_data_task_assignments = iteration_data.get(
                            "task_assignments"
                        )
                        assert isinstance(iteration_data_task_assignments, dict)
                        iteration_data_task_assignments[agent.agent_id] = task
                        self.logger.info(
                            f"Agent '{agent.agent_id}' planned task: {task}"
                        )

                        # Agent acts on the planned task
                        result, communication = agent.act(
                            task,
                            control_text=self._get_control_text(agent.agent_id),
                            runtime_control=self._get_runtime_control(agent.agent_id),
                        )
                        self.logger.info(
                            f"Processing result for agent '{agent.agent_id}'"
                        )
                        self.logger.info(f"Communication received: {communication}")
                        if communication:
                            self.logger.info(
                                f"Adding communication to list: {communication}"
                            )
                            communications.append(communication)
                        agents_results.append({agent.agent_id: result})
                        iteration_data_task_results = iteration_data.get("task_results")
                        assert isinstance(iteration_data_task_results, list)
                        iteration_data_task_results.append({agent.agent_id: result})
                        self.logger.debug(
                            f"Agent '{agent.agent_id}' executed task with result: {result}"
                        )
                    except Exception as e:
                        self.logger.error(
                            f"Error in agent '{agent.agent_id}' during planning or action: {e}"
                        )
                iteration_data["communications"] = communications
                # Summarize outputs and update planner
                summary = self._summarize_results(agents_results)
                self.logger.info(
                    f"Iteration {self.current_iteration} Summary:\n{summary}"
                )
                self.current_iteration += 1
                summary_from_planner = self.planner.summarize_output(
                    summary, self.task, self.output_format
                )
                iteration_data["summary"] = summary_from_planner.content

                # Evaluate communication
                if iteration_data["communications"]:
                    iteration_data_communications = iteration_data.get("communications")
                    assert isinstance(iteration_data_communications, list)
                    communications_str = self._format_communications(iteration_data_communications)
                    self.evaluator.evaluate_communication(self.task, communications_str)
                    self.evaluator.metrics["communication_score"].append(-1)
                else:
                    self.logger.info("No communications to evaluate")
                    # Store -1 if communications are empty
                    self.evaluator.metrics["communication_score"].append(-1)

                #Evaluate planning
                agent_profiles = self._get_agent_profiles()
                iteration_data_task_assignments = iteration_data.get("task_assignments")
                assert isinstance(iteration_data_task_assignments, dict)
                agent_tasks_str = self._format_agent_tasks(iteration_data_task_assignments)
                iteration_data_task_results = iteration_data.get("task_results")
                assert isinstance(iteration_data_task_results, list)
                results_str = self._format_results(iteration_data_task_results)
                iteration_data_summary = iteration_data.get("summary")
                assert isinstance(iteration_data_summary, str)
                self.evaluator.evaluate_planning(iteration_data_summary, agent_profiles, agent_tasks_str, results_str)
                self.evaluator.evaluate_kpi(self.task, results_str)
                self.evaluator.metrics["planning_score"].append(-1)
                iteration_data["pid"] = self._update_pid_for_round(
                    round_idx=self.current_iteration,
                    task_assignments=iteration_data["task_assignments"],
                    agent_results=iteration_data["task_results"],
                    communications=iteration_data["communications"],
                    summary=iteration_data["summary"],
                )
                # Decide whether to continue or terminate
                if isinstance(self.environment, MinecraftEnvironment):
                    try:
                        with open("../data/score.json", "r") as f:
                            block_hit_rate = json.load(f)[-1]["block_hit_rate"]
                    except:
                        block_hit_rate = 0.0
                    self.logger.info(
                        f"Using a rule-based EnginePlanner. block_hit_rate is {block_hit_rate}"
                    )
                    continue_simulation = int(block_hit_rate) != 1
                else:
                    continue_simulation = self.planner.decide_next_step(agents_results)
                iteration_data["continue_simulation"] = continue_simulation
                summary_data["iterations"].append(iteration_data)
                if not continue_simulation:
                    self.logger.info(
                        "EnginePlanner decided to terminate the simulation."
                    )
                    break

                # # Check if task is completed within the environment
                # if self.environment.is_task_completed():
                #     self.logger.info("Task has been completed successfully.")
                #     break
            # At the end, add the scores to summary_data

            summary_data["planning_scores"] = self.evaluator.metrics["planning_score"]
            summary_data["communication_scores"] = self.evaluator.metrics[
                "communication_score"
            ]
            summary_data["token_usage"] = self._get_totoal_token_usage()
            summary_data["agent_kpis"] = self.evaluator.metrics["agent_kpis"]
            summary_data["total_milestones"] = self.evaluator.metrics[
                "total_milestones"
            ]
            # if self.environment.name == 'Research Environment':
            if isinstance(self.environment, ResearchEnvironment):
                iteration_data_summary = iteration_data.get("summary")
                assert isinstance(iteration_data_summary, str)
                research_result = self._research_evaluation_text(
                    summary_data=summary_data,
                    final_summary=iteration_data_summary,
                )
                self.evaluator.evaluate_task_research(self.task, research_result)
                summary_data["task_evaluation"] = self.evaluator.metrics[
                    "task_evaluation"
                ]
                self.logger.info("Engine graph-based coordination loop completed.")
            elif self.environment.name == "Coding Environment":
                code_path = self._get_solution_path()
                self.logger.info(f"[READ] code_path={code_path}")
                code = self._read_code_from_file(code_path)
                self.logger.info(f"[READ] code_len={len(code)}")
                summary_data["solution_path"] = code_path

                if code:
                    self.evaluator.evaluate_code_quality(
                        task=self.task,
                        code_result=code,
                    )
                    summary_data["code_quality"] = self.evaluator.metrics[
                        "code_quality"
                    ]
                    self.logger.info(
                        f"Code quality evaluation results: {self.evaluator.metrics['code_quality']}"
                    )
                else:
                    summary_data["code_quality"] = self._default_code_quality_failure(
                        code_path
                    )
                self.logger.info("Engine graph-based coordination loop completed.")
            elif self.environment.name == "World Simulation Environment":
                self.evaluator.evaluate_task_world(self.task, iteration_data["summary"])
                summary_data["task_evaluation"] = self.evaluator.metrics[
                    "task_evaluation"
                ]
                self.logger.info("Engine graph-based coordination loop completed.")
            elif isinstance(self.environment, MinecraftEnvironment):
                try:
                    with open("../data/score.json", "r") as f:
                        block_hit_rate = json.load(f)[-1]["block_hit_rate"]
                except:
                    block_hit_rate = 0.0
                summary_data["task_evaluation"] = block_hit_rate * 5
            elif self.environment.name == "DB Environment":
                database_final_answer = self._database_final_answer(
                    summary_data, iteration_data["summary"]
                )
                iteration_data["summary"] = database_final_answer
                self.evaluator.evaluate_task_db(
                    self.task,
                    database_final_answer,
                    self.config.task["labels"],
                    self.config.task["number_of_labels_pred"],
                    self.config.task["root_causes"],
                )
                summary_data["task_evaluation"] = self.evaluator.metrics[
                    "task_evaluation"
                ]
                self.logger.info("Engine graph-based coordination loop completed.")
            self.logger.info("Engine graph-based coordination loop completed.")

        except Exception:
            self.logger.exception("An error occurred during graph-based coordination.")
            raise
        finally:
            self.evaluator.finalize()
            self.logger.info("Graph-based coordination simulation completed.")
            self._write_to_jsonl(summary_data)

    def star_coordinate(self) -> None:
        """
        Centralized coordination mode.
        """
        try:
            summary_data = {
                "task": self.task,
                "coordination_mode": self.coordinate_mode,
                "iterations": [],
                "final_output": "",
            }
            agents_results: List[Dict[str, Any]] = []
            while self.current_iteration < self.max_iterations:
                iteration_data: Dict[str, Any] = {
                    "iteration": self.current_iteration + 1,
                    "task_assignments": {},
                    "task_results": [],
                    "summary": "",
                    "continue_simulation": True,
                    "total_milestones": 0,
                    "agent_kpis": {},
                }
                self.logger.info(f"Starting iteration {self.current_iteration}")

                # Assign tasks to agents
                assignment = self.planner.assign_tasks(
                    planning_method=self.planning_method
                )
                tasks = assignment.get("tasks", {})
                iteration_data["task_assignments"] = tasks
                self.logger.info(f"Assigned tasks: {tasks}")

                # Assign tasks to agents
                agents_results = []
                communications = []
                for agent_id, task in tasks.items():
                    try:
                        agent = self.graph.get_agent(agent_id)
                        self.logger.info(f"Assigning task to {agent_id}: {task}")
                        result, communication = agent.act(
                            task,
                            control_text=self._get_control_text(agent_id),
                            runtime_control=self._get_runtime_control(agent_id),
                        )
                        agents_results.append({agent_id: result})
                        if communication:
                            communications.append(communication)

                        self.logger.debug(
                            f"Agent '{agent_id}' completed task with result: {result}"
                        )
                    except KeyError:
                        self.logger.error(f"Agent '{agent_id}' not found in the graph.")
                    except Exception as e:
                        self.logger.error(
                            f"Error while executing task for agent '{agent_id}': {e}"
                        )
                iteration_data["task_results"] = agents_results
                iteration_data["communications"] = communications
                # Update progress based on agents' results
                summary = self._summarize_results(agents_results)
                summary_from_planner = self.planner.summarize_output(
                    summary, self.task, self.output_format
                )
                iteration_data["summary"] = summary_from_planner.content
                self.logger.info(summary)
                self.planner.update_progress(summary)
                self.current_iteration += 1

                # Evaluate communication
                if iteration_data["communications"]:
                    communications_str = self._format_communications(
                        iteration_data["communications"]
                    )
                    self.evaluator.evaluate_communication(self.task, communications_str)
                else:
                    # Store -1 if communications are empty
                    self.evaluator.metrics["communication_score"].append(-1)

                # Evaluate planning
                agent_profiles = self._get_agent_profiles()
                agent_tasks_str = self._format_agent_tasks(
                    iteration_data["task_assignments"]
                )
                results_str = self._format_results(iteration_data["task_results"])
                self.evaluator.evaluate_planning(
                    iteration_data["summary"],
                    agent_profiles,
                    agent_tasks_str,
                    results_str,
                )
                self.evaluator.evaluate_kpi(self.task, results_str)
                iteration_data["pid"] = self._update_pid_for_round(
                    round_idx=self.current_iteration,
                    task_assignments=iteration_data["task_assignments"],
                    agent_results=iteration_data["task_results"],
                    communications=iteration_data["communications"],
                    summary=iteration_data["summary"],
                )

                # Decide whether to continue or terminate
                continue_simulation = self.planner.decide_next_step(agents_results)
                iteration_data["continue_simulation"] = continue_simulation
                summary_data["iterations"].append(iteration_data)
                if not continue_simulation:
                    self.logger.info(
                        "EnginePlanner decided to terminate the simulation."
                    )
                    break

                if self.current_iteration >= self.max_iterations:
                    self.logger.info("Maximum iterations reached.")
                    break
            # At the end, add the scores to summary_data
            summary_data["planning_scores"] = self.evaluator.metrics["planning_score"]
            summary_data["communication_scores"] = self.evaluator.metrics[
                "communication_score"
            ]
            summary_data["token_usage"] = self._get_totoal_token_usage()
            summary_data["agent_kpis"] = self.evaluator.metrics["agent_kpis"]
            summary_data["total_milestones"] = self.evaluator.metrics[
                "total_milestones"
            ]
            if self.environment.name == "Research Environment":
                self.evaluator.evaluate_task_research(
                    self.task, iteration_data["summary"]
                )
                summary_data["task_evaluation"] = self.evaluator.metrics[
                    "task_evaluation"
                ]
                self.logger.info("Engine graph-based coordination loop completed.")
            if self.environment.name == "Coding Environment":
                code_path = self._get_solution_path()
                self.logger.info(f"[READ] code_path={code_path}")
                code = self._read_code_from_file(code_path)
                self.logger.info(f"[READ] code_len={len(code)}")
                summary_data["solution_path"] = code_path

                if code:
                    self.evaluator.evaluate_code_quality(
                        task=self.task,
                        code_result=code
                    )
                    summary_data["code_quality"] = self.evaluator.metrics["code_quality"]
                    self.logger.info(
                        f"Code quality evaluation results: {self.evaluator.metrics['code_quality']}"
                    )
                else:
                    summary_data["code_quality"] = self._default_code_quality_failure(
                        code_path
                    )

                self.logger.info("Engine star-based coordination loop completed.")
            elif self.environment.name == "World Simulation Environment":
                self.evaluator.evaluate_task_world(self.task, iteration_data["summary"])
                summary_data["task_evaluation"] = self.evaluator.metrics[
                    "task_evaluation"
                ]
                self.logger.info("Engine star-based coordination loop completed.")
            elif self.environment.name == "DB Environment":
                database_final_answer = self._database_final_answer(
                    summary_data, iteration_data["summary"]
                )
                iteration_data["summary"] = database_final_answer
                self.evaluator.evaluate_task_db(
                    self.task,
                    database_final_answer,
                    self.config.task["labels"],
                    self.config.task["number_of_labels_pred"],
                    self.config.task["root_causes"],
                )
                summary_data["task_evaluation"] = self.evaluator.metrics[
                    "task_evaluation"
                ]
                self.logger.info("Engine star-based coordination loop completed.")
            self.logger.info("Engine simulation loop completed.")

        except Exception:
            self.logger.exception("An error occurred during simulation.")
            raise
        finally:
            self.evaluator.finalize()
            self.logger.info("Simulation completed.")
            self._write_to_jsonl(summary_data)

    def chain_coordinate(self) -> None:
        """
        Chain-based coordination mode.
        """
        try:
            self.logger.info("Starting chain-based coordination.")
            summary_data = {
                "task": self.task,
                "coordination_mode": self.coordinate_mode,
                "iterations": [],
            }
            # Start with the initial agent
            current_agent = self._select_initial_agent()
            if not current_agent:
                self.logger.error("No initial agent found for chain.")
                return

            max_chain_length = self.max_iterations * len(
                self.agents
            )  # Or define a separate chain length limit
            chain_length = 0

            task = self.task
            agents_results = []

            while current_agent and chain_length < max_chain_length:
                iteration_data = {
                    "chain_length": chain_length + 1,
                    "current_agent": current_agent.agent_id,
                    "result": None,
                    "continue_simulation": True,
                    "task_assignments": {},
                    "total_milestones": 0,
                    "agent_kpis": {},
                }
                self.logger.info(f"Agent '{current_agent.agent_id}' is executing task.")
                result, communication = current_agent.act(
                    task,
                    control_text=self._get_control_text(current_agent.agent_id),
                    runtime_control=self._get_runtime_control(current_agent.agent_id),
                )
                result_str = f"AgentID: '{current_agent.agent_id}' completed task with result: {result}"
                iteration_data_task_assignments = iteration_data.get("task_assignments")
                assert isinstance(iteration_data_task_assignments, dict)
                iteration_data_task_assignments[current_agent.agent_id] = task
                agents_results.append({current_agent.agent_id: result})
                iteration_data["result"] = result
                self.logger.info(
                    f"Agent '{current_agent.agent_id}' completed task with result: {result}"
                )
                #Get profiles of other agents
                # agent_profiles = self.graph.get_agent_profiles(
                #     current_agent.agent_id
                # )
                #上面的暂时注释掉
                agent_profiles = self.graph.get_agent_profiles()


                # Current agent chooses the next agent
                next_agent_id, plan = current_agent.plan_next_agent(
                    result, agent_profiles
                )
                current_agent_ = current_agent
                try:
                    current_agent = self.graph.get_agent(next_agent_id)
                except Exception:
                    self.logger.error(
                        f"Agent '{next_agent_id}' not found in the graph. keep the same agent."
                    )
                    current_agent = current_agent_
                task = plan
                chain_length += 1
                self.planner.update_progress(result)
                # iteration_data["communications"] = communication   #暂时注释掉

                iteration_data["communications"] = [communication] if communication else []

                # Evaluate communication
                if iteration_data["communications"]:
                    iteration_data_communications = iteration_data.get("communications")
                    assert isinstance(iteration_data_communications, list)
                    communications_str = self._format_communications(
                        iteration_data_communications
                    )
                    self.evaluator.evaluate_communication(self.task, communications_str)
                else:
                    # Store -1 if communications are empty
                    self.evaluator.metrics["communication_score"].append(-1)

                summary = self._summarize_results(agents_results)
                summary_from_planner = self.planner.summarize_output(
                    summary, self.task, self.output_format
                )
                iteration_data["summary"] = summary_from_planner.content

                # Evaluate planning
                agent_profiles_self = self._get_agent_profiles()
                iteration_data_task_assignments = iteration_data.get("task_assignments")
                assert isinstance(iteration_data_task_assignments, dict)
                agent_tasks_str = self._format_agent_tasks(
                    iteration_data_task_assignments
                )
                iteration_data_summary = iteration_data.get("summary")
                assert isinstance(iteration_data_summary, str)
                self.evaluator.evaluate_planning(
                    iteration_data_summary, agent_profiles_self, agent_tasks_str, result
                )
                self.evaluator.evaluate_kpi(self.task, result_str)
                iteration_data["task_results"] = [
                    {"agent_id": current_agent_.agent_id, "result": result}
                ]
                iteration_data["pid"] = self._update_pid_for_round(
                    round_idx=chain_length,
                    task_assignments=iteration_data["task_assignments"],
                    agent_results=iteration_data["task_results"],
                    communications=iteration_data["communications"],
                    summary=iteration_data["summary"],
                )

                # Decide whether to continue or terminate
                continue_simulation = self.planner.decide_next_step(
                    [{"root_agent": result}]
                )
                iteration_data["continue_simulation"] = continue_simulation
                summary_data["iterations"].append(iteration_data)
                if not continue_simulation:
                    self.logger.info(
                        "EnginePlanner decided to terminate the simulation."
                    )
                    break
            # Update progress
            summary = self._summarize_results(agents_results)
            self.logger.info(f"Chain execution Summary:\n{summary}")
            self.planner.update_progress(summary)

            # At the end, add the scores to summary_data
            summary_data["planning_scores"] = self.evaluator.metrics["planning_score"]
            summary_data["communication_scores"] = self.evaluator.metrics[
                "communication_score"
            ]
            summary_data["token_usage"] = self._get_totoal_token_usage()
            summary_data["agent_kpis"] = self.evaluator.metrics["agent_kpis"]
            summary_data["total_milestones"] = self.evaluator.metrics[
                "total_milestones"
            ]
            if self.environment.name == "Research Environment":
                self.evaluator.evaluate_task_research(
                    self.task, iteration_data["summary"]
                )
                #若想关闭Task Score，注释下一行代码
                summary_data['task_evaluation'] = self.evaluator.metrics["task_evaluation"]
                self.logger.info("Engine chain-based coordination loop completed.")
            elif self.environment.name == "World Simulation Environment":
                self.evaluator.evaluate_task_world(self.task, iteration_data["summary"])
                summary_data["task_evaluation"] = self.evaluator.metrics[
                    "task_evaluation"
                ]
                self.logger.info("Engine chain-based coordination loop completed.")
            elif self.environment.name == "DB Environment":
                database_final_answer = self._database_final_answer(
                    summary_data, iteration_data["summary"]
                )
                iteration_data["summary"] = database_final_answer
                self.evaluator.evaluate_task_db(
                    self.task,
                    database_final_answer,
                    self.config.task["labels"],
                    self.config.task["number_of_labels_pred"],
                    self.config.task["root_causes"],
                )
                summary_data["task_evaluation"] = self.evaluator.metrics[
                    "task_evaluation"
                ]
                self.logger.info("Engine chain-based coordination loop completed.")
            self.logger.info("Chain-based coordination simulation completed.")

        except Exception:
            self.logger.exception("An error occurred during chain-based coordination.")
            raise
        finally:
            self.evaluator.finalize()
            self.logger.info("Chain-based coordination simulation completed.")
            summary_data["token_usage"] = self._get_totoal_token_usage()
            self._write_to_jsonl(summary_data)

    def tree_coordinate(self) -> None:
        """
        Tree-based coordination mode.
        """
        try:
            self.logger.info("Starting tree-based coordination.")
            summary_data = {
                "task": self.task,
                "coordination_mode": self.coordinate_mode,
                "iterations": [],
            }

            root_agent = self.graph.get_root_agent()
            if not root_agent:
                self.logger.error("No root agent found in the tree.")
                return
            # Start the coordination from the root agent
            while self.current_iteration < self.max_iterations:
                iteration_data: Dict[str, Any] = {
                    "iteration": self.current_iteration + 1,
                    "root_agent": root_agent.agent_id,
                    "result": None,
                    "continue_simulation": True,
                    "total_milestones": 0,
                    "agent_kpis": {},
                }
                self.current_iteration += 1
                self.logger.info(f"Starting iteration {self.current_iteration}")
                results, communication, tasks = self._execute_agent_task_recursive(
                    root_agent, self.task
                )
                # Update progress
                summary = self._summarize_results(results)
                summary = self.planner.summarize_output(
                    summary, self.task, self.output_format
                )
                iteration_data["summary"] = summary.content
                self.logger.info(
                    f"Iteration {self.current_iteration} Summary:\n{summary}"
                )
                self.planner.update_progress(summary)
                iteration_data["communications"] = communication
                iteration_data["task_assignments"] = tasks
                iteration_data["task_results"] = results
                # Evaluate communication
                if iteration_data["communications"]:
                    communications_str = self._format_communications(
                        iteration_data["communications"]
                    )
                    self.evaluator.evaluate_communication(self.task, communications_str)
                else:
                    # Store -1 if communications are empty
                    self.evaluator.metrics["communication_score"].append(-1)

                # Evaluate planning
                agent_profiles = self._get_agent_profiles()
                agent_tasks_str = self._format_agent_tasks(
                    iteration_data["task_assignments"]
                )
                results_str = self._format_results(iteration_data["task_results"])
                self.evaluator.evaluate_planning(
                    iteration_data["summary"],
                    agent_profiles,
                    agent_tasks_str,
                    results_str,
                )
                self.evaluator.evaluate_kpi(self.task, results_str)
                iteration_data["pid"] = self._update_pid_for_round(
                    round_idx=self.current_iteration,
                    task_assignments=iteration_data["task_assignments"],
                    agent_results=iteration_data["task_results"],
                    communications=(
                        iteration_data["communications"]
                        if isinstance(iteration_data["communications"], list)
                        else ([iteration_data["communications"]] if iteration_data["communications"] else [])
                    ),
                    summary=iteration_data["summary"],
                )

                # Decide whether to continue or terminate
                continue_simulation = self.planner.decide_next_step(results)
                iteration_data["continue_simulation"] = continue_simulation
                summary_data["iterations"].append(iteration_data)
                if not continue_simulation:
                    self.logger.info(
                        "EnginePlanner decided to terminate the simulation."
                    )
                    break
            # At the end, add the scores to summary_data
            summary_data["planning_scores"] = self.evaluator.metrics["planning_score"]
            summary_data["communication_scores"] = self.evaluator.metrics[
                "communication_score"
            ]
            summary_data["token_usage"] = self._get_totoal_token_usage()
            summary_data["agent_kpis"] = self.evaluator.metrics["agent_kpis"]
            summary_data["total_milestones"] = self.evaluator.metrics[
                "total_milestones"
            ]
            if self.environment.name == "Research Environment":
                self.evaluator.evaluate_task_research(
                    self.task, iteration_data["summary"]
                )
                summary_data["task_evaluation"] = self.evaluator.metrics[
                    "task_evaluation"
                ]
                self.logger.info("Engine graph-based coordination loop completed.")
            if self.environment.name == "Coding Environment":
                code_path = self._get_solution_path()
                self.logger.info(f"[READ] code_path={code_path}")
                code = self._read_code_from_file(code_path)
                self.logger.info(f"[READ] code_len={len(code)}")
                summary_data["solution_path"] = code_path

                if code:
                    self.evaluator.evaluate_code_quality(
                        task=self.task,
                        code_result=code
                    )
                    summary_data["code_quality"] = self.evaluator.metrics["code_quality"]
                    self.logger.info(
                        f"Code quality evaluation results: {self.evaluator.metrics['code_quality']}"
                    )
                else:
                    summary_data["code_quality"] = self._default_code_quality_failure(
                        code_path
                    )

                self.logger.info("Engine tree-based coordination loop completed.")
            elif self.environment.name == "DB Environment":
                self.evaluator.evaluate_task_db(
                    self.task,
                    iteration_data["summary"],
                    self.config.task["labels"],
                    self.config.task["number_of_labels_pred"],
                    self.config.task["root_causes"],
                )
                summary_data["task_evaluation"] = self.evaluator.metrics[
                    "task_evaluation"
                ]
                self.logger.info("Engine tree-based coordination loop completed.")
            self.logger.info("Tree-based coordination simulation completed.")

        except Exception:
            self.logger.exception("An error occurred during tree-based coordination.")
            raise
        finally:
            self.evaluator.finalize()
            self.logger.info("Tree-based coordination simulation completed.")
            self._write_to_jsonl(summary_data)

    def _execute_agent_task_recursive(self, agent: BaseAgent, task: str) -> Any:
        """
        Recursively execute tasks starting from the given agent.

        Args:
            agent (BaseAgent): The agent to execute task.
            task (str): The task to execute.

        Returns:
            Any: The result of the agent's execution.
        """
        self.logger.info(f"Agent '{agent.agent_id}' is executing task.")
        tasks = []
        print(agent.children)
        if len(agent.children) > 0:
            print("******************start recursive******************")
            # Agent assigns tasks to children
            tasks_for_children = agent.plan_tasks_for_children(task)
            tasks.append(tasks_for_children)
            children_results = []
            communications = []
            for child in agent.children:
                child_task = tasks_for_children.get(child.agent_id, "")
                if child_task:
                    (
                        child_result,
                        communication,
                        tasks_,
                    ) = self._execute_agent_task_recursive(child, child_task)
                    tasks += tasks_
                    if communication:
                        communications.append(communication)
                    children_results += child_result
            # Agent may also act itself
            results_str = "\n".join(
                json.dumps(result)[:500] for result in children_results
            )

            task_for_father = (
                task
                + "\nHere are the results of the children: "
                + results_str
                + "\nPlease don't repeat the same task and continue to work on the original task. You may also need to communicate with other agents or summarize the results or just continue to work on the original task."
            )
            own_result, communication = agent.act(
                task_for_father,
                control_text=self._get_control_text(agent.agent_id),
                runtime_control=self._get_runtime_control(agent.agent_id),
            )

            if communication:
                communications.append(communication)
            communications_str = "\n".join(communications) if communications else None
            # # Combine results
            # combined_result = agent.summarize_results(children_results, own_result)
            results = [
                {"agent_id": agent.agent_id, "result": own_result}
            ] + children_results
            return results, communications_str, tasks
        else:
            # Agent directly acts on the task
            result, communication = agent.act(
                task,
                control_text=self._get_control_text(agent.agent_id),
                runtime_control=self._get_runtime_control(agent.agent_id),
            )
            return (
                [{"agent_id": agent.agent_id, "result": result}],
                communication,
                tasks,
            )

    def _select_initial_agent(self) -> Optional[BaseAgent]:
        """
        Select the initial agent to start the chain.

        Returns:
            Optional[BaseAgent]: The initial agent, or None if not found.
        """
        # For simplicity, select an agent based on some criteria.
        # Here, we'll select the agent with the highest priority or a predefined agent.
        # Alternatively, we could prompt the LLM to select the starting agent.

        # Example: Select agent1 as the starting agent
        starting_agent_id = "agent1"
        if starting_agent_id in [agent.agent_id for agent in self.agents]:
            return self.graph.get_agent(starting_agent_id)
        else:
            self.logger.error(f"Starting agent '{starting_agent_id}' not found.")
            return None

    def start(self) -> None:
        """
        Start the engine to run the simulation.
        """
        self.logger.info("Engine starting simulation.")
        if self.environment.name == "Coding Environment":
            self._prepare_coding_workspace()
        if self.coordinate_mode == "centralized":
            self.logger.warning(
                "coordination_mode 'centralized' is not executable here; falling back to 'graph'."
            )
            self.coordinate_mode = "graph"
        if isinstance(self.environment, MinecraftEnvironment):
            self.environment.launch()
        if self.coordinate_mode == "star":
            self.logger.info("Running in centralized coordination mode.")
            self.star_coordinate()
        elif self.coordinate_mode == "graph":
            self.logger.info("Running in graph-based coordination mode.")
            self.graph_coordinate()
        elif self.coordinate_mode == "chain":
            self.logger.info("Running in chain-based coordination mode.")
            self.chain_coordinate()
        elif self.coordinate_mode == "tree":
            self.logger.info("Running in tree-based coordination mode.")
            self.tree_coordinate()
        else:
            self.logger.error(f"Unsupported coordinate mode: {self.coordinate_mode}")
            raise ValueError(f"Unsupported coordinate mode: {self.coordinate_mode}")
        if isinstance(self.environment, MinecraftEnvironment):
            self.environment.finish()

    def _should_terminate(self) -> bool:
        """
        Determine whether the simulation should terminate.

        Returns:
            bool: True if should terminate, False otherwise.
        """
        # Placeholder for any additional termination conditions
        return False

    def _summarize_results(self, agents_results: List[Dict[str, Any]]) -> str:
        """
        Summarize the agents' results into a string.

        Args:
            agents_results (Dict[str, Any]): The results from all agents.

        Returns:
            str: The summary string.
        """
        summary = "Agents' Results Summary:\n"
        # for agent_id, result in agents_results.items():
        #     summary += f"- {agent_id}: {result}\n"
        for result in agents_results:
            shorten_result = f"- {result}"
            shorten_result = shorten_result[:1000]
            summary += f"{shorten_result}\n"

        self.logger.debug(f"Summarized agents' results:\n{summary}")
        return summary

    def _research_evaluation_text(
        self, summary_data: Dict[str, Any], final_summary: str
    ) -> str:
        """
        Use the planner summary for research evaluation when it is substantive;
        otherwise evaluate the raw agent outputs.
        """
        summary_text = str(final_summary or "")
        lowered = summary_text.lower()
        if (
            len(summary_text.strip()) >= 800
            and "model_prompting_fallback" not in lowered
            and "insufficient balance" not in lowered
        ):
            return summary_text

        chunks: List[str] = []
        for iteration in summary_data.get("iterations", []):
            for item in (iteration or {}).get("task_results", []):
                agent_id = str((item or {}).get("agent_id", "agent"))
                result = str((item or {}).get("result", ""))
                if result:
                    chunks.append(f"[{agent_id}]\n{result}")
        if chunks:
            return "\n\n".join(chunks)
        return summary_text

    def _extract_database_json(self, text: str) -> str:
        content = str(text or "").strip()
        start = content.find("{")
        end = content.rfind("}") + 1
        if start < 0 or end <= start:
            return ""
        candidate = content[start:end]
        try:
            parsed = json.loads(candidate)
        except (TypeError, json.JSONDecodeError):
            return ""
        root_causes = parsed.get("root_causes") or parsed.get("root_cause")
        if isinstance(root_causes, str):
            root_causes = [root_causes]
        if not isinstance(root_causes, list) or not root_causes:
            return ""
        valid_labels = [str(label) for label in self.config.task.get("labels", [])]
        valid_lookup = {label.upper(): label for label in valid_labels}
        pred_num = int(self.config.task.get("number_of_labels_pred", len(root_causes)))
        normalized_root_causes: List[str] = []
        for root_cause in root_causes:
            label = valid_lookup.get(str(root_cause).strip().upper())
            if label and label not in normalized_root_causes:
                normalized_root_causes.append(label)
        if len(normalized_root_causes) != pred_num:
            return ""
        parsed["root_causes"] = normalized_root_causes
        parsed.pop("root_cause", None)
        if not isinstance(parsed.get("key_evidence"), dict):
            parsed["key_evidence"] = {
                label: "Evidence is provided in the agent SQL analysis."
                for label in normalized_root_causes
            }
        if not isinstance(parsed.get("ruled_out"), list):
            parsed["ruled_out"] = [
                label for label in valid_labels if label not in normalized_root_causes
            ]
        return json.dumps(parsed, ensure_ascii=False)

    def _database_evidence_text(self, summary_data: Dict[str, Any]) -> str:
        chunks: List[str] = []
        for iteration in summary_data.get("iterations", []):
            summary = str((iteration or {}).get("summary", "") or "").strip()
            if summary:
                chunks.append(f"Planner summary:\n{summary}")
            for result in (iteration or {}).get("task_results", []):
                agent_id = str((result or {}).get("agent_id", "agent"))
                text = str((result or {}).get("result", "") or "").strip()
                if text:
                    chunks.append(f"{agent_id} result:\n{text[:2500]}")
        return "\n\n".join(chunks)

    def _fallback_database_json(self, evidence_text: str) -> str:
        labels = [str(label) for label in self.config.task.get("labels", [])]
        pred_num = int(self.config.task.get("number_of_labels_pred", 1))
        label_scores = []
        upper_evidence = evidence_text.upper()
        for label in labels:
            normalized = label.upper()
            label_scores.append((upper_evidence.count(normalized), label))
        selected = [
            label
            for score, label in sorted(label_scores, key=lambda item: (-item[0], item[1]))
            if score > 0
        ][:pred_num]
        if not selected:
            selected = labels[:pred_num]
        ruled_out = [label for label in labels if label not in selected]
        payload = {
            "root_causes": selected,
            "key_evidence": {
                label: "Selected from agent SQL evidence and final analysis text."
                for label in selected
            },
            "ruled_out": ruled_out,
        }
        return json.dumps(payload, ensure_ascii=False)

    def _database_final_answer(
        self, summary_data: Dict[str, Any], final_summary: str
    ) -> str:
        existing_json = self._extract_database_json(final_summary)
        if existing_json:
            return existing_json

        evidence_text = self._database_evidence_text(summary_data)
        existing_json = self._extract_database_json(evidence_text)
        if existing_json:
            return existing_json

        labels = self.config.task.get("labels", [])
        pred_num = int(self.config.task.get("number_of_labels_pred", 1))
        finalization_prompt = (
            "You are finalizing a database root-cause diagnosis. "
            "Return valid JSON only. No markdown, no explanation.\n"
            f"Choose exactly {pred_num} labels from this list: {labels}.\n"
            "Schema:\n"
            "{\n"
            '  "root_causes": ["LABEL_1", "LABEL_2"],\n'
            '  "key_evidence": {"LABEL_1": "one concise SQL/metric evidence sentence", "LABEL_2": "one concise SQL/metric evidence sentence"},\n'
            '  "ruled_out": ["OTHER_LABEL"]\n'
            "}\n\n"
            f"Task:\n{self.task[:2500]}\n\n"
            f"Evidence from agents:\n{evidence_text[:9000]}"
        )
        try:
            response = self.planner.summarize_output(
                finalization_prompt,
                self.task,
                "Return valid JSON only using the requested schema.",
            )
            content = str(getattr(response, "content", "") or "")
            existing_json = self._extract_database_json(content)
            if existing_json:
                return existing_json
        except Exception as exc:
            self.logger.warning(f"Database final JSON finalizer failed: {exc}")

        return self._fallback_database_json(evidence_text)

    def _write_to_jsonl(self, summary_data: Dict[str, Any]) -> None:
        """
        Write summary data to the JSONL file.

        Args:
            summary_data (List[Dict[str, Any]]): Summary data to write to the JSONL file.
        """
        file_path = self.config.output.get(
            "file_path", "result/discussion_output.jsonl"
        )
        output_dir = os.path.dirname(file_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        if self.pid_config:
            summary_data["pid_summary"] = self._build_pid_summary()
        try:
            with open(file_path, "a", encoding="utf-8") as jsonl_file:
                jsonl_file.write(json.dumps(summary_data, ensure_ascii=False) + "\n")

                jsonl_file.flush()
            self.logger.info(f"Summary data successfully written to {file_path}")
        except IOError as e:
            self.logger.error(f"Failed to write summary data to {file_path}: {e}")

    def _get_final_ooutput_in_graph(self):
        """
        Get the final output graph.

        Returns:
            Dict[str, Any]: The final output graph.
        """
        return self.graph.get_output_graph()

    def _format_communications(self, communications: List[Any]) -> str:
        """
        Formats the communications list into a string suitable for evaluator input.
        """
        # Assuming each communication is a string or can be converted to string
        return "\n".join(str(c) for c in communications)

    def _get_agent_profiles(self) -> str:
        """
        Retrieves and formats agent profiles into a string.
        """
        agent_profiles = []
        for agent in self.graph.get_all_agents():
            # Assuming agent has attributes agent_id and profile
            agent_profiles.append(
                f"Agent ID: {agent.agent_id}, Profile: {agent.profile}"
            )
        return "\n".join(agent_profiles)

    def _format_agent_tasks(self, agent_tasks: Dict[str, Any]) -> str:
        """
        Formats agent tasks into a string.
        """
        try:
            return "\n".join(
                f"Agent {agent_id}: Task: {task}"
                for agent_id, task in agent_tasks.items()
            )
        except Exception:
            return "\n".join(json.dumps(item) for item in agent_tasks)

    def _format_results(self, results: List[Dict[str, Any]]) -> str:
        """
        Formats results into a string.
        """
        results_str = []
        for result in results:
            if "agent_id" in result and "result" in result:
                agent_id = result["agent_id"]
                res_content = result["result"]
                results_str.append(f"AgentID: {agent_id}: Result: {res_content}")
            else:
                for agent_id, res_content in result.items():
                    results_str.append(f"Agent {agent_id}: Result: {res_content}")
        return "\n".join(results_str)

    def _get_totoal_token_usage(self) -> int:
        """
        Get the total token usage by all agents.
        """
        return (
            sum(agent.token_usage for agent in self.graph.get_all_agents())
            + self.planner.token_usage
        )
