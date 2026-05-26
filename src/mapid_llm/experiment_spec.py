from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ExperimentCommand:
    name: str
    cwd: Path
    argv: list[str]
    env: dict[str, str]
    description: str = ""

    def shell(self) -> str:
        parts = [self._quote(x) for x in self.argv]
        return " ".join(parts)

    @staticmethod
    def _quote(value: str) -> str:
        if not value or any(ch.isspace() for ch in value) or any(ch in value for ch in "'\"$&;()[]{}"):
            return "'" + value.replace("'", "'\\''") + "'"
        return value


def load_spec(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def list_experiments(spec: dict[str, Any]) -> list[str]:
    return sorted((spec.get("experiments") or {}).keys())
