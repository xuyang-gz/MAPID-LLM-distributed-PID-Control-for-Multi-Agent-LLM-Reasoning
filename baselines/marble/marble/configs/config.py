"""
Configuration management module.
"""

from typing import Any, Dict

import yaml


class Config:
    """
    Configuration class to load and store system configurations.
    """

    def __init__(self, data: Dict[str, Any]):
        """
        Initialize the Config with data.

        Args:
            data (Dict[str, Any]): Configuration data.
        """
        normalized_data = {
            (key.lstrip("\ufeff") if isinstance(key, str) else key): value
            for key, value in data.items()
        }
        self.environment = normalized_data.get("environment", {})
        self.relationships = normalized_data.get("relationships", [])
        self.agents = normalized_data.get("agents", [])
        self.metrics = normalized_data.get("metrics", {})
        self.llm = normalized_data.get("llm", "")
        self.tools = normalized_data.get("tools", {})
        self.logger = normalized_data.get("logger", {})
        self.parallel = normalized_data.get("parallel", {})
        self.graph = normalized_data.get("graph", {})
        self.memory = normalized_data.get("memory", {})
        self.engine_planner = normalized_data.get("engine_planner", {})
        self.task: Dict[str, Any] = normalized_data.get("task", {})
        self.coordination_mode = normalized_data.get(
            "coordinate_mode",
            normalized_data.get("coordination_mode", "centralized"),
        )
        self.relationships = normalized_data.get("relationships", [])
        self.output = normalized_data.get("output", {})
        self.pid = normalized_data.get("pid", {})
        self.seed = normalized_data.get("seed")

    @staticmethod
    def load(file_path: str) -> "Config":
        """
        Load configuration from a YAML file.

        Args:
            file_path (str): Path to the configuration file.

        Returns:
            Config: An instance of the Config class.

        Raises:
            FileNotFoundError: If the configuration file is not found.
            yaml.YAMLError: If there is an error parsing the YAML file.
        """
        with open(file_path, "r") as file:
            data = yaml.safe_load(file)
        return Config(data)
