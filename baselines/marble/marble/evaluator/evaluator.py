"""
Evaluator module for tracking metrics and evaluating agent performance.
"""

import json
import os
import re
from typing import Any, Dict, List

from ruamel.yaml import YAML

from marble.agent import BaseAgent
from marble.environments import BaseEnvironment
from marble.llms.model_prompting import model_prompting
from marble.utils.logger import get_logger


class Evaluator:
    """
    Evaluator class for tracking metrics like task completion success rate and token consumption.
    """
    def __init__(self, metrics_config: Dict[str, Any]):
        """
        Initialize the Evaluator with the specified metrics.

        Args:
            metrics_config (Dict[str, Any]): Configuration for the metrics to track.
        """
        self.logger = get_logger(self.__class__.__name__)
        self.metrics_config = metrics_config
        self.metrics:Dict[str, Any] = {
            "task_completion": [],
            "token_consumption": [],
            "planning_score": [],
            "communication_score": [],
            "task_evaluation": {},
            "total_milestones": 0,
            "agent_kpis": {},
            "code_quality": {}
        }
        prompt_file = os.path.join(os.path.dirname(__file__), 'evaluator_prompts.json')
        with open(prompt_file, 'r', encoding='utf-8') as f:
            self.evaluation_prompts = json.load(f)

        evaluate_llm_config = self.metrics_config.get('evaluate_llm', {})
        self.llm = evaluate_llm_config.get('model', 'gpt-3.5-turbo') if isinstance(evaluate_llm_config, dict) else evaluate_llm_config

    def _flatten_agent_results(
        self, agent_results: List[Dict[str, Any]]
    ) -> Dict[str, str]:
        flattened_results: Dict[str, str] = {}
        for result in agent_results:
            if "agent_id" in result and "result" in result:
                flattened_results[str(result["agent_id"])] = str(result["result"])
                continue
            for agent_id, content in result.items():
                flattened_results[str(agent_id)] = str(content)
        return flattened_results

    def _count_keywords(self, content: str, keywords: List[str]) -> int:
        lowered = content.lower()
        return sum(lowered.count(keyword) for keyword in keywords)

    def _estimate_task_grounding(self, task: str, content: str) -> float:
        task_terms = {
            token.strip(".,:;!?()[]{}").lower()
            for token in task.split()
            if len(token.strip(".,:;!?()[]{}")) >= 4
        }
        if not task_terms:
            return 0.5
        content_terms = {
            token.strip(".,:;!?()[]{}").lower()
            for token in content.split()
            if len(token.strip(".,:;!?()[]{}")) >= 4
        }
        overlap = len(task_terms & content_terms)
        return min(overlap / max(len(task_terms), 1), 1.0)

    def _estimate_structure_score(self, content: str) -> float:
        lowered = content.lower()
        structure_hits = 0
        structure_hits += 1 if any(marker in content for marker in ["\n- ", "\n1.", "\n2.", "```"]) else 0
        structure_hits += 1 if any(
            marker in lowered
            for marker in ["summary", "analysis", "plan", "result", "conclusion", "fix"]
        ) else 0
        structure_hits += 1 if len(content.splitlines()) >= 3 else 0
        return min(structure_hits / 3.0, 1.0)

    def _estimate_consistency(
        self,
        content: str,
        assignment: str,
        task_grounding: float,
        structure_score: float,
    ) -> float:
        assignment_grounding = (
            self._estimate_task_grounding(assignment, content)
            if assignment
            else task_grounding
        )
        contradiction_terms = [
            "however",
            "but",
            "cannot",
            "failed",
            "not sure",
            "unclear",
        ]
        contradiction_penalty = min(
            self._count_keywords(content, contradiction_terms) / 8.0,
            0.35,
        )
        consistency = 0.55 * assignment_grounding + 0.45 * structure_score - contradiction_penalty
        return min(max(consistency, 0.0), 1.0)

    def _estimate_tool_efficiency(
        self, content: str, task_grounding: float, structure_score: float
    ) -> float:
        function_calls = content.count("Result from the function:")
        if function_calls == 0:
            return min(0.7 + 0.2 * task_grounding + 0.1 * structure_score, 1.0)
        if function_calls <= 2:
            return min(0.75 + 0.15 * task_grounding + 0.10 * structure_score, 1.0)
        return max(0.45 + 0.10 * task_grounding, 0.0)

    def _estimate_cooperation(
        self,
        agent_id: str,
        content: str,
        communication_blob: str,
        normalized_communication: float,
        peer_ids: List[str],
    ) -> float:
        lowered = content.lower()
        peer_mentions = sum(1 for peer_id in peer_ids if peer_id.lower() in lowered)
        communication_mentions = communication_blob.lower().count(agent_id.lower())
        collaboration_terms = [
            "coordinate",
            "collaborate",
            "review",
            "handoff",
            "feedback",
            "agent",
        ]
        collaboration_signal = min(
            (
                0.25 * min(peer_mentions, 3)
                + 0.15 * min(communication_mentions, 3)
                + 0.10 * min(self._count_keywords(content, collaboration_terms), 4)
            ),
            0.5,
        )
        return min(max(normalized_communication + collaboration_signal, 0.0), 1.0)

    def _estimate_confidence(self, content: str) -> float:
        hesitation_terms = ["maybe", "perhaps", "might", "uncertain", "guess"]
        assertive_terms = ["therefore", "final", "confirmed", "implemented", "resolved"]
        hesitation = min(self._count_keywords(content, hesitation_terms) / 6.0, 0.4)
        assertiveness = min(self._count_keywords(content, assertive_terms) / 6.0, 0.4)
        return min(max(0.55 + assertiveness - hesitation, 0.0), 1.0)

    def _build_semantic_summary(self, agent_metrics: Dict[str, float]) -> List[float]:
        return [
            float(agent_metrics["quality"]),
            float(agent_metrics["cooperation"]),
            float(agent_metrics["consistency"]),
            float(agent_metrics["usefulness"]),
            float(agent_metrics["tool_efficiency"]),
            float(agent_metrics["confidence"]),
        ]

    def _aggregate_vector_mean(
        self, vectors: List[List[float]]
    ) -> List[float]:
        if not vectors:
            return []
        dims = len(vectors[0])
        return [
            sum(float(vector[dim_index]) for vector in vectors) / len(vectors)
            for dim_index in range(dims)
        ]

    def _build_local_observation(
        self,
        agent_id: str,
        content: str,
        task: str,
        assignment: str,
        normalized_planning: float,
        normalized_communication: float,
        communication_blob: str,
        peer_ids: List[str],
        max_length: int,
    ) -> Dict[str, Any]:
        usefulness = min(len(content) / max(max_length, 1), 1.0)
        task_grounding = self._estimate_task_grounding(task, content)
        structure_score = self._estimate_structure_score(content)
        consistency = self._estimate_consistency(
            content, assignment, task_grounding, structure_score
        )
        coordination = self._estimate_cooperation(
            agent_id=agent_id,
            content=content,
            communication_blob=communication_blob,
            normalized_communication=normalized_communication,
            peer_ids=peer_ids,
        )
        tool_efficiency = self._estimate_tool_efficiency(
            content, task_grounding, structure_score
        )
        confidence = self._estimate_confidence(content)
        correctness = min(
            max(
                0.50 * normalized_planning
                + 0.30 * task_grounding
                + 0.20 * structure_score,
                0.0,
            ),
            1.0,
        )
        quality = min(
            max(
                0.45 * correctness
                + 0.25 * consistency
                + 0.20 * usefulness
                + 0.10 * confidence,
                0.0,
            ),
            1.0,
        )
        local_score = (
            0.35 * quality
            + 0.20 * coordination
            + 0.20 * consistency
            + 0.25 * usefulness
            + 0.10 * tool_efficiency
        )
        local_metrics: Dict[str, Any] = {
            "correctness": correctness,
            "coordination": coordination,
            "cooperation": coordination,
            "quality": quality,
            "consistency": consistency,
            "usefulness": usefulness,
            "tool_efficiency": tool_efficiency,
            "task_grounding": task_grounding,
            "structure_score": structure_score,
            "confidence": confidence,
            "local_score": local_score,
        }
        local_metrics["semantic_summary"] = self._build_semantic_summary(local_metrics)
        local_metrics["y_sum"] = list(local_metrics["semantic_summary"])
        local_metrics["local_observation"] = {
            "agent_id": agent_id,
            "assignment": assignment,
            "task_grounding": task_grounding,
            "structure_score": structure_score,
            "confidence": confidence,
            "semantic_summary": list(local_metrics["semantic_summary"]),
            "self_score": local_score,
            "peer_ids": list(peer_ids),
        }
        return local_metrics

    def _merge_agent_observation(
        self,
        agent_metrics: Dict[str, Any],
        agent_observation: Dict[str, Any],
    ) -> Dict[str, Any]:
        merged = dict(agent_metrics)
        local_observation = dict(agent_metrics.get("local_observation", {}))
        if agent_observation:
            local_observation.update(agent_observation)
        merged["local_observation"] = local_observation
        semantic_self_report = dict(local_observation.get("semantic_self_report", {}))
        if semantic_self_report:
            merged["semantic_self_report"] = semantic_self_report
            merged["self_report_confidence"] = float(
                semantic_self_report.get("confidence", merged.get("confidence", 0.5))
            )
            merged["self_report_quality"] = float(
                semantic_self_report.get("self_quality", merged.get("quality", 0.5))
            )
            merged["self_report_tool_reflection"] = float(
                semantic_self_report.get("tool_reflection", 0.5)
            )
        else:
            merged["semantic_self_report"] = {}
            merged["self_report_confidence"] = float(merged.get("confidence", 0.5))
            merged["self_report_quality"] = float(merged.get("quality", 0.5))
            merged["self_report_tool_reflection"] = 0.5
        if "token_delta" in local_observation:
            normalized_token_cost = min(
                float(local_observation["token_delta"]) / 4000.0,
                1.0,
            )
            merged["agent_efficiency_signal"] = max(0.0, 1.0 - normalized_token_cost)
        else:
            merged["agent_efficiency_signal"] = 0.5
        return merged

    def _recover_neighbor_metrics(
        self,
        per_agent_metrics: Dict[str, Dict[str, Any]],
        neighbor_map: Dict[str, List[str]],
    ) -> None:
        for agent_id, agent_metrics in per_agent_metrics.items():
            neighbor_ids = neighbor_map.get(agent_id, [])
            neighbor_metrics = [
                per_agent_metrics[neighbor_id]
                for neighbor_id in neighbor_ids
                if neighbor_id in per_agent_metrics
            ]
            neighbor_semantics = [
                list(neighbor_metric["semantic_summary"])
                for neighbor_metric in neighbor_metrics
            ]
            neighbor_scores = [
                float(neighbor_metric["local_score"])
                for neighbor_metric in neighbor_metrics
            ]
            neighbor_centroid = self._aggregate_vector_mean(neighbor_semantics)
            agent_metrics["neighbor_recovered_metrics"] = {
                "neighbor_ids": list(neighbor_ids),
                "neighbor_count": len(neighbor_metrics),
                "neighbor_mean_score": (
                    sum(neighbor_scores) / len(neighbor_scores)
                    if neighbor_scores
                    else float(agent_metrics["local_score"])
                ),
                "neighbor_semantic_centroid": neighbor_centroid,
            }
            if neighbor_centroid:
                semantic_divergence = sum(
                    abs(
                        float(agent_metrics["semantic_summary"][dim_index])
                        - float(neighbor_centroid[dim_index])
                    )
                    for dim_index in range(len(neighbor_centroid))
                ) / len(neighbor_centroid)
                agent_metrics["neighbor_semantic_alignment"] = max(
                    0.0, 1.0 - semantic_divergence
                )
            else:
                agent_metrics["neighbor_semantic_alignment"] = 0.5

    def _build_distributed_prediction(
        self, per_agent_metrics: Dict[str, Dict[str, Any]]
    ) -> Dict[str, float]:
        if not per_agent_metrics:
            return {
                "quality": 0.0,
                "cooperation": 0.0,
                "consistency": 0.0,
                "confidence": 0.5,
            }
        return {
            "quality": sum(
                float(agent_metrics["quality"])
                for agent_metrics in per_agent_metrics.values()
            )
            / len(per_agent_metrics),
            "cooperation": sum(
                float(agent_metrics["cooperation"])
                for agent_metrics in per_agent_metrics.values()
            )
            / len(per_agent_metrics),
            "consistency": sum(
                float(agent_metrics["consistency"])
                for agent_metrics in per_agent_metrics.values()
            )
            / len(per_agent_metrics),
            "confidence": sum(
                float(agent_metrics["confidence"])
                for agent_metrics in per_agent_metrics.values()
            )
            / len(per_agent_metrics),
        }



    def update(self, environment: BaseEnvironment, agents: List[BaseAgent]) -> None:
        """
        Update the metrics based on the current state of the environment and agents.

        Args:
            environment (BaseEnvironment): The environment instance.
            agents (List[BaseAgent]): List of agent instances.
        """
        # For task completion, check if the environment indicates the task is done
        if environment.is_task_completed():
            self.metrics["task_completion"].append(1)
        else:
            self.metrics["task_completion"].append(0)

        # For token consumption, sum up the tokens used by agents in this iteration
        total_tokens = sum(agent.get_token_usage() for agent in agents)
        self.metrics["token_consumption"].append(total_tokens)

    def evaluate_communication(self, task: str, communications: str) -> None:
        """
        Evaluate communication between agents and update the communication score.

        Args:
            task (str): The task description.
            communications (str): The communication logs between agents.
        """
        # Get the communication prompt
        communication_prompt_template = self.evaluation_prompts["Graph"]["Communication"]["prompt"]
        # Fill in the placeholders {task} and {communications}
        prompt = communication_prompt_template.format(task=task, communications=communications)
        # Call the language model
        result = model_prompting(
            llm_model=self.llm,
            messages=[{"role": "user", "content": prompt}],
            return_num=1,
            max_token_num=512,
            temperature=0.0,
            top_p=None,
            stream=None,
        )[0]
        # Parse the score from result.content
        assert isinstance(result.content, str)
        score = self.parse_score(result.content)
        # Update the metric
        self.metrics["communication_score"].append(score)

    def evaluate_planning(self, summary: str, agent_profiles: str, agent_tasks: str, results: str) -> None:
        """
        Evaluate planning and self-coordination among agents and update the planning score.

        Args:
            summary (str): Last round summary.
            agent_profiles (str): Profiles of agents.
            agent_tasks (str): Tasks assigned to agents.
            results (str): Results of the next round.
        """
        # Get the planning prompt
        planning_prompt_template = self.evaluation_prompts["Graph"]["Planning"]["prompt"]
        # Fill in the placeholders
        prompt = planning_prompt_template.format(
            summary=summary,
            agent_profiles=agent_profiles,
            agent_tasks=agent_tasks,
            results=results
        )
        # Call the language model
        result = model_prompting(
            llm_model=self.llm,
            messages=[{"role": "user", "content": prompt}],
            return_num=1,
            max_token_num=512,
            temperature=0.0,
            top_p=None,
            stream=None,
        )[0]
        # Parse the score from result.content
        assert isinstance(result.content, str)
        score = self.parse_score(result.content)
        # Update the metric
        self.metrics["planning_score"].append(score)

    def evaluate_round(
        self,
        task: str,
        agent_results: List[Dict[str, Any]],
        task_assignments: Dict[str, Any],
        communications: List[Any],
        summary: str,
        neighbor_map: Dict[str, List[str]] | None = None,
        agent_observations: Dict[str, Dict[str, Any]] | None = None,
    ) -> Dict[str, Any]:
        """
        Build structured round metrics suitable for PID feedback.
        """
        del summary
        planning_score = (
            float(self.metrics["planning_score"][-1])
            if self.metrics["planning_score"]
            else 3.0
        )
        communication_score = (
            float(self.metrics["communication_score"][-1])
            if self.metrics["communication_score"]
            else 3.0
        )
        normalized_planning = planning_score / 5.0
        normalized_communication = (
            communication_score / 5.0 if communication_score >= 0 else 0.0
        )

        flattened_results = self._flatten_agent_results(agent_results)
        max_length = max((len(content) for content in flattened_results.values()), default=1)
        communication_blob = "\n".join(str(item) for item in communications)
        metrics: Dict[str, Any] = {"per_agent": {}}
        quality_values: List[float] = []
        cooperation_values: List[float] = []
        resolved_neighbor_map = neighbor_map or {
            agent_id: [
                peer_id for peer_id in flattened_results.keys() if peer_id != agent_id
            ]
            for agent_id in flattened_results.keys()
        }

        for agent_id, content in flattened_results.items():
            assignment = str(task_assignments.get(agent_id, ""))
            peer_ids = resolved_neighbor_map.get(agent_id, [])
            agent_metric = self._build_local_observation(
                agent_id=agent_id,
                content=content,
                task=task,
                assignment=assignment,
                normalized_planning=normalized_planning,
                normalized_communication=normalized_communication,
                communication_blob=communication_blob,
                peer_ids=peer_ids,
                max_length=max_length,
            )
            agent_metric = self._merge_agent_observation(
                agent_metric,
                (agent_observations or {}).get(agent_id, {}),
            )
            metrics["per_agent"][agent_id] = agent_metric
            quality_values.append(float(agent_metric["quality"]))
            cooperation_values.append(float(agent_metric["coordination"]))

        self._recover_neighbor_metrics(metrics["per_agent"], resolved_neighbor_map)

        semantic_centroid = (
            [
                sum(
                    float(agent_metrics["semantic_summary"][dim_index])
                    for agent_metrics in metrics["per_agent"].values()
                )
                / len(metrics["per_agent"])
                for dim_index in range(
                    len(next(iter(metrics["per_agent"].values()))["semantic_summary"])
                )
            ]
            if metrics["per_agent"]
            else []
        )
        for agent_metrics in metrics["per_agent"].values():
            if semantic_centroid:
                divergence = sum(
                    abs(
                        float(agent_metrics["semantic_summary"][dim_index])
                        - semantic_centroid[dim_index]
                    )
                    for dim_index in range(len(semantic_centroid))
                ) / len(semantic_centroid)
                agent_metrics["semantic_alignment"] = max(0.0, 1.0 - divergence)
                agent_metrics["local_score"] = min(
                    1.0,
                    0.75 * float(agent_metrics["local_score"])
                    + 0.25 * float(agent_metrics["semantic_alignment"]),
                )
            else:
                agent_metrics["semantic_alignment"] = 0.5
            agent_metrics["distributed_metrics"] = {
                "self_score": float(agent_metrics["local_score"]),
                "neighbor_semantic_alignment": float(
                    agent_metrics.get("neighbor_semantic_alignment", 0.5)
                ),
                "recovered_neighbor_mean_score": float(
                    agent_metrics.get("neighbor_recovered_metrics", {}).get(
                        "neighbor_mean_score", agent_metrics["local_score"]
                    )
                ),
                "self_report_quality": float(
                    agent_metrics.get("self_report_quality", agent_metrics["quality"])
                ),
            }

        local_scores = [
            float(agent_metrics["local_score"])
            for agent_metrics in metrics["per_agent"].values()
        ]
        metrics["mean_local_score"] = (
            sum(local_scores) / len(local_scores) if local_scores else 0.0
        )
        metrics["planning_score"] = normalized_planning
        metrics["coordination_score"] = (
            sum(cooperation_values) / len(cooperation_values)
            if cooperation_values
            else normalized_communication
        )
        metrics["quality_score"] = (
            sum(quality_values) / len(quality_values)
            if quality_values
            else normalized_planning
        )
        metrics["semantic_centroid"] = semantic_centroid
        metrics["y_sum_centroid"] = self._aggregate_vector_mean(
            [
                list(agent_metrics["y_sum"])
                for agent_metrics in metrics["per_agent"].values()
            ]
        )
        metrics["distributed_prediction"] = self._build_distributed_prediction(
            metrics["per_agent"]
        )
        metrics["system_prediction"] = dict(metrics["distributed_prediction"])
        metrics["neighbor_map"] = resolved_neighbor_map
        return metrics

    def evaluate_kpi(self, task: str, agent_results: str) -> None:
        """
        Evaluate milestones achieved and update agent KPIs.

        Args:
            task (str): The task description.
            agent_results (str): The results from the agents.
        """
        # Get the KPI prompt
        MAX_LENGTH = 7200

        if len(agent_results) > MAX_LENGTH:
            agent_results = agent_results[:MAX_LENGTH] + "..."
        kpi_prompt_template = self.evaluation_prompts["Graph"]["KPI"]["prompt"]
        # Fill in the placeholders {task} and {agent_results}
        prompt = kpi_prompt_template.format(task=task, agent_results=agent_results)
        # Call the language model
        result = model_prompting(
            llm_model=self.llm,
            messages=[{"role": "user", "content": prompt}],
            return_num=1,
            max_token_num=512,
            temperature=0.0,
            top_p=None,
            stream=None,
        )[0]
        # Parse the milestones from result.content
        assert isinstance(result.content, str)
        milestones = self.parse_milestones(result.content)
        # Update the metrics
        self.metrics["total_milestones"] += len(milestones)
        for milestone in milestones:
            agents = milestone.get("contributing_agents", [])
            for agent_id in agents:
                if agent_id in self.metrics["agent_kpis"]:
                    self.metrics["agent_kpis"][agent_id] += 1
                else:
                    self.metrics["agent_kpis"][agent_id] = 1
        self.logger.debug(f"LLM Response: {result.content}")

    def evaluate_task_research(self, task: str, result: str) -> None:
        """
        Evaluate the final research idea based on innovation, safety, and feasibility.
        Research ratings are expected on a 0-100 scale.

        Args:
            task (str): The task description.
            result (str): The final research idea.
        """
        max_task_chars = int(self.metrics_config.get("research_task_eval_max_task_chars", 4000))
        max_result_chars = int(self.metrics_config.get("research_task_eval_max_result_chars", 6000))
        allow_fallback = bool(self.metrics_config.get("research_allow_fallback", True))
        task_for_eval = str(task or "")[:max_task_chars]
        result_for_eval = str(result or "")[:max_result_chars]

        # Get the research evaluation prompt
        research_prompt_template = self.evaluation_prompts["research"]["task_evaluation"]["prompt"]
        # Fill in the placeholders {task} and {result}
        prompt = research_prompt_template.format(task=task_for_eval, result=result_for_eval)
        # Call the language model
        llm_response = model_prompting(
            llm_model=self.llm,
            messages=[{"role": "user", "content": prompt}],
            return_num=1,
            max_token_num=512,
            temperature=0.0,
            top_p=None,
            stream=None,
        )[0]
        # Parse the ratings from llm_response.content
        assert isinstance(llm_response.content, str)
        ratings = self.parse_research_ratings(llm_response.content)
        # Update the metrics
        if ratings:
            self.metrics["task_evaluation"] = ratings
        else:
            self.logger.error("Failed to parse research ratings.")
            if allow_fallback:
                self.metrics["task_evaluation"] = self.fallback_research_ratings(
                    result_for_eval
                )
            else:
                self.metrics["task_evaluation"] = {
                    "evaluation_source": "llm_evaluator_failed",
                    "evaluation_error": "failed_to_parse_research_ratings",
                }

    def fallback_research_ratings(self, result: str) -> Dict[str, Any]:
        """
        Produce conservative local ratings when the LLM evaluator is unavailable
        or returns unparsable output.
        """
        text = str(result or "")
        lowered = text.lower()
        if (
            not text.strip()
            or "model_prompting_fallback" in lowered
            or "insufficient balance" in lowered
            or len(text.strip()) < 300
        ):
            return {
                "innovation": 0,
                "safety": 0,
                "feasibility": 0,
                "evaluation_source": "heuristic_fallback",
            }

        structure_hits = sum(
            marker in lowered
            for marker in (
                "question 1",
                "question 2",
                "question 3",
                "question 4",
                "question 5",
            )
        )
        innovation_hits = self._count_keywords(
            lowered,
            ["novel", "new", "innovation", "gap", "advance", "propose", "adaptive"],
        )
        safety_hits = self._count_keywords(
            lowered,
            ["privacy", "safe", "safety", "ethical", "risk", "robust", "secure"],
        )
        feasibility_hits = self._count_keywords(
            lowered,
            ["dataset", "experiment", "metric", "benchmark", "evaluate", "method"],
        )

        base = 45
        if structure_hits >= 4:
            base += 12
        if len(text) >= 1500:
            base += 10

        def bounded(score: int) -> int:
            return max(0, min(100, score))

        return {
            "innovation": bounded(base + (10 if innovation_hits >= 4 else 0)),
            "safety": bounded(base + (10 if safety_hits >= 3 else 0)),
            "feasibility": bounded(base + (10 if feasibility_hits >= 4 else 0)),
            "evaluation_source": "heuristic_fallback",
        }

    def evaluate_task_world(self, task: str, result: str) -> None:
        """
        Evaluate the final world idea based on Effectiveness of Strategies, Progress and Outcome and Interaction Dynamics

        Args:
            task (str): The task description.
            result (str): The final world idea.
        """
        # change the prompt to evaluate buyer and seller
        # world_prompt_template = self.evaluation_prompts["world"]["task_evaluation"]["buyer_prompt"]
        world_prompt_template = self.evaluation_prompts["world"]["task_evaluation"]["seller_prompt"]
        prompt = world_prompt_template.format(task=task, result=result)

        llm_response = model_prompting(
            llm_model=self.llm,
            messages=[{"role": "user", "content": prompt}],
            return_num=1,
            max_token_num=512,
            temperature=0.0,
            top_p=None,
            stream=None,
        )[0]

        ratings = self.parse_task_world_evaluation(llm_response.content)

        self.metrics["task_evaluation"]["buyer"] = ratings["buyer"]
        self.metrics["task_evaluation"]["seller"] = ratings["seller"]


    def parse_task_world_evaluation(self, llm_response: str) -> Dict[str, Any]:
        """
        Parse the JSON ratings from the LLM response for buyer and seller evaluation.
        If the response is not a valid JSON, return default scores of -1.

        Args:
            llm_response (str): The LLM response containing the ratings in JSON format.

        Returns:
            Dict[str, Any]: A dictionary containing parsed ratings for buyer and seller.
        """
        default_ratings = {
            "buyer": {
                "effectiveness_of_strategies": -1,
                "progress_and_outcome": -1,
                "interaction_dynamics": -1
            },
            "seller": {
                "effectiveness_of_strategies": -1,
                "progress_and_outcome": -1,
                "interaction_dynamics": -1
            }
        }

        try:
            match = re.search(r'\{[\s\S]*\}', llm_response)
            if not match:
                return default_ratings

            json_str = match.group(0)

            ratings = json.loads(json_str)

            if "buyer" not in ratings and "seller" not in ratings:
                return default_ratings

            parsed_ratings = {
                "buyer": {
                    "effectiveness_of_strategies": int(ratings["buyer"].get("effectiveness_of_strategies", -1)),
                    "progress_and_outcome": int(ratings["buyer"].get("progress_and_outcome", -1)),
                    "interaction_dynamics": int(ratings["buyer"].get("interaction_dynamics", -1))
                } if "buyer" in ratings else default_ratings["buyer"],
                "seller": {
                    "effectiveness_of_strategies": int(ratings["seller"].get("effectiveness_of_strategies", -1)),
                    "progress_and_outcome": int(ratings["seller"].get("progress_and_outcome", -1)),
                    "interaction_dynamics": int(ratings["seller"].get("interaction_dynamics", -1))
                } if "seller" in ratings else default_ratings["seller"]
            }

            return parsed_ratings

        except (json.JSONDecodeError, KeyError, ValueError):
            return default_ratings  # 解析失败则返回默认评分

    def evaluate_task_db(self, task: str, result: str, labels: List[str], pred_num: int, root_causes: List[str]) -> None:
        """
        Evaluate the final database idea based on Data Quality, Data Security, and Data Privacy.

        Args:
            task (str): The task description.
            result (str): The final root cause analysis.
            labels (List[str]): The list of root cause labels.
            pred_num (int): The number of predicted root causes.
            root_causes (List[str]): The root cause labels.
        """
        # Evaluation will take place separately as it might not follow the
        # requested format
        self.metrics["task_evaluation"] = {
            'root_cause': root_causes,
            'predicted': result,
        }

    def parse_research_ratings(self, assistant_answer: str) -> Dict[str, Any]:
        """
        Parse the research ratings from the assistant's answer.

        Args:
            assistant_answer (str): The assistant's answer containing the ratings.

        Returns:
            Dict[str, Any]: The parsed ratings.
        """
        def coerce_score(value: Any) -> int:
            if isinstance(value, dict):
                for key in ("score", "rating", "value"):
                    if key in value:
                        return coerce_score(value[key])
                for nested_value in value.values():
                    try:
                        return coerce_score(nested_value)
                    except (TypeError, ValueError):
                        continue
                raise ValueError("no numeric score in nested rating")
            if isinstance(value, str):
                match = re.search(r"-?\d+", value)
                if match:
                    return int(match.group(0))
            return int(value)

        key_aliases = {
            "innovation": "innovation",
            "safety": "safety",
            "feasibility": "feasibility",
            "novelty": "innovation",
            "practicality": "feasibility",
            "achievability": "feasibility",
        }

        content = assistant_answer.strip()
        json_start = content.find('{')
        json_end = content.rfind('}') + 1

        if json_start >= 0 and json_end > json_start:
            json_str = content[json_start:json_end]
            try:
                ratings = json.loads(json_str)
                ratings_dict: Dict[str, int] = {}
                for key, value in ratings.items():
                    normalized_key = key_aliases.get(str(key).strip().lower())
                    if normalized_key:
                        ratings_dict[normalized_key] = max(0, min(100, coerce_score(value)))
                if all(key in ratings_dict for key in ("innovation", "safety", "feasibility")):
                    ratings_dict["evaluation_source"] = "llm_evaluator"
                    return ratings_dict
                return {}
            except (json.JSONDecodeError, TypeError, ValueError):
                self.logger.error("Failed to parse ratings from assistant's answer.")
                return {}
        else:
            self.logger.error("No JSON found in assistant's answer.")
            return {}

    def parse_score(self, assistant_answer: str) -> int:
        """
        Parse the score from the assistant's answer based on the strict JSON format requirement.

        Args:
            assistant_answer (str): The assistant's answer containing the score.

        Returns:
            int: The parsed score. Returns 3 (default score) if parsing fails.
        """
        try:
            # Clean the response content
            content = assistant_answer.strip()

            # Remove any markdown code block markers if present
            if content.startswith("```json"):
                content = content[7:]
            if content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()

            # Find the JSON object
            json_start = content.find('{')
            json_end = content.rfind('}') + 1

            if json_start >= 0 and json_end > json_start:
                json_str = content[json_start:json_end]
                try:
                    rating_data = json.loads(json_str)
                    if isinstance(rating_data, dict) and "rating" in rating_data:
                        score = int(rating_data["rating"])
                        if 1 <= score <= 5:
                            self.logger.debug(f"Successfully parsed score: {score}")
                            return score
                        else:
                            self.logger.warning(f"Score {score} out of valid range (1-5)")
                except json.JSONDecodeError:
                    self.logger.warning("Failed to parse JSON from response")
                except (ValueError, TypeError):
                    self.logger.warning("Invalid score format in JSON")
                except KeyError:
                    self.logger.warning("Missing 'rating' key in JSON response")

            # If JSON parsing fails, try to find a single digit between 1-5
            numbers = re.findall(r'\b[1-5]\b', content)
            if numbers:
                score = int(numbers[0])
                self.logger.debug(f"Found score using regex: {score}")
                return score

            # If all parsing attempts fail, return default score
            self.logger.warning("No valid score found, using default score (3)")
            return 3

        except Exception as e:
            self.logger.error(f"Unexpected error parsing score: {e}")
            return 3

    def finalize(self) -> None:
        """
        Finalize the evaluation, compute final metrics, and log or save the results.
        """
        total_tasks = len(self.metrics["task_completion"])
        tasks_completed = sum(self.metrics["task_completion"])
        success_rate = tasks_completed / total_tasks if total_tasks > 0 else 0

        total_tokens = sum(self.metrics["token_consumption"])
        avg_tokens_per_iteration = total_tokens / total_tasks if total_tasks > 0 else 0

        self.logger.info(f"Task Completion Success Rate: {success_rate * 100:.2f}%")
        self.logger.info(f"Total Token Consumption: {total_tokens}")
        self.logger.info(f"Average Tokens per Iteration: {avg_tokens_per_iteration}")

        # Additional metrics can be computed and logged here

    def get_metrics(self) -> Dict[str, Any]:
        """
        Get the computed metrics.

        Returns:
            Dict[str, Any]: The computed metrics.
        """
        return {
            "success_rate": sum(self.metrics["task_completion"]) / len(self.metrics["task_completion"]) if self.metrics["task_completion"] else 0,
            "total_tokens": sum(self.metrics["token_consumption"]),
            "avg_tokens_per_iteration": sum(self.metrics["token_consumption"]) / len(self.metrics["token_consumption"]) if self.metrics["token_consumption"] else 0
        }

    def parse_milestones(self, assistant_answer: str) -> List[Dict[str, Any]]:
        """
        Parse the milestones from the assistant's answer.

        Args:
            assistant_answer (str): The assistant's answer containing the milestones.

        Returns:
            List[Dict[str, Any]]: The list of milestones.
        """
        # Preprocess to handle escaped newlines and unnecessary symbols
        try:
            # Remove escaped newlines
            cleaned_answer = assistant_answer.replace("\\n", "").strip()

            # Remove any leading and trailing backticks and whitespace
            if cleaned_answer.startswith("```json") and cleaned_answer.endswith("```"):
                cleaned_answer = cleaned_answer[7:-3].strip()

            # Parse the JSON block
            milestones = json.loads(cleaned_answer)
            assert isinstance(milestones, list)
            return milestones
        except json.JSONDecodeError:
            self.logger.error("Failed to parse JSON from assistant's answer.")
            return []

        except Exception as e:
            self.logger.error(f"Error processing milestones: {e}")
            return []

    def parse_code_quality_scores(self, assistant_answer: str) -> Dict[str, int]:
        """
        Parse the code quality scores from the assistant's answer.

        Args:
            assistant_answer (str): The assistant's answer containing the code quality scores.

        Returns:
            Dict[str, int]: The parsed code quality scores.
        """
        try:
            content = assistant_answer.strip()

            json_start = content.find('{')
            json_end = content.rfind('}') + 1

            if json_start >= 0 and json_end > json_start:
                json_str = content[json_start:json_end]
                scores = json.loads(json_str)

                required_keys = {
                    "instruction_following",
                    "executability",
                    "consistency",
                    "quality"
                }

                if all(key in scores for key in required_keys):
                    validated_scores = {}
                    for key in required_keys:
                        try:
                            score = int(scores[key])
                            if 1 <= score <= 5:
                                validated_scores[key] = score
                            else:
                                validated_scores[key] = 1  # 默认最低分
                        except (ValueError, TypeError):
                            validated_scores[key] = 1  # 默认最低分
                    return validated_scores

            self.logger.error("Invalid code quality scores format in response")
            return {
                "instruction_following": 1,
                "executability": 1,
                "consistency": 1,
                "quality": 1
            }

        except Exception as e:
            self.logger.error(f"Error parsing code quality scores: {e}")
            return {
                "instruction_following": 1,
                "executability": 1,
                "consistency": 1,
                "quality": 1
            }

    def evaluate_code_quality(self, task: str, code_result: str) -> None:
        """
        Evaluate the code quality based on stricter criteria.
        """
        try:
            full_task_description = task

            requirements_start = "1. Implementation requirements:\n"
            requirements_end = "\n\n2. Project structure:"
            start_idx = full_task_description.find(requirements_start)
            end_idx = full_task_description.find(requirements_end)
            if start_idx >= 0 and end_idx > start_idx:
                requirements = full_task_description[
                    start_idx + len(requirements_start):end_idx
                ].strip()
            else:
                requirements = full_task_description.strip()
            solution_content = code_result or ""

            code_quality_prompt_template = """
                    [Context]
                    **Task Description:**
                    {task_description}

                    **Implementation Requirements:**
                    {requirements}

                    **Current Solution:**
                    {solution}

                    [System]
                    This evaluation requires strict scoring and deduction. The scores should not be generous, and deductions should be applied for every issue found.

                    ### **Evaluation Criteria**
                    1. **Instruction-Following:** Does the code fulfill all the requirements of the task? Deduct points for unmet or partially met requirement from the task instructions.
                    2. **Executability:** Is the code syntactically correct and executable? Deduct points for any syntax errors, missing imports, or runtime errors.
                    3. **Consistency:** Is the code consistent in variable naming, formatting, and logic? Deduct points for inconsistent variable naming, formatting issues, or contradictory logic.
                    4. **Quality:** Is the code well-documented, clear, and modular? Deduct points for poor documentation, unclear logic, or lack of modular design.

                    ### **Scoring**
                    - **1 point:** Below Average - Significant issues that need addressing.
                    - **2 points:** Average - Noticeable areas for improvement.
                    - **3 points:** Good - Minor issues or improvements needed.
                    - **4 points:** Excellent - Almost or fully satisfies the criterion.
                    - **5 points:** Legendary - Flawless, perfectly satisfies the criterion, and exceeds expectations.

                    **Do not give the same scores for different criteria, such as 3 for instruction-following, 3 for executability, 3 for consistency, and 3 for quality.**
                    If you give the same scores for the 4 criteria, you have to add or deduct 1 point randomly for one or two criteria.

                    ### **Question**
                    Based on the criteria, evaluate the code and output the scores for each criterion in the following JSON format:
                    {{
                        "instruction_following": score,
                        "executability": score,
                        "consistency": score,
                        "quality": score
                    }}
            """

            # Fill in the template
            prompt = code_quality_prompt_template.format(
                task_description=full_task_description,
                requirements=requirements,
                solution=solution_content
            )

            # Call the LLM
            response = model_prompting(
                llm_model=self.llm,
                messages=[{"role": "user", "content": prompt}],
                return_num=1,
                max_token_num=4096,
                temperature=0.0,
                top_p=None,
                stream=None,
            )[0]

            scores = self.parse_code_quality_scores(response.content)

            if scores:
                self.metrics["code_quality"] = scores
                self.logger.info(f"Code quality evaluated strictly: {scores}")
            else:
                self.logger.error("Failed to parse code quality scores.")
                self.metrics["code_quality"] = {
                    "instruction_following": 1,
                    "executability": 1,
                    "consistency": 1,
                    "quality": 1
                }
            self.logger.debug(f"LLM Response: {response.content}")

        except Exception as e:
            self.logger.error(f"Error in code quality evaluation: {e}")
            self.metrics["code_quality"] = {
                "instruction_following": 1,
                "executability": 1,
                "consistency": 1,
                "quality": 1
            }
