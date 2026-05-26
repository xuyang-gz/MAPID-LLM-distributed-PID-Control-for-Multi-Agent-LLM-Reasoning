"""
JSONL logger for PID traces.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict


class PIDLogger:
    """
    Append-only JSONL logger for per-round PID telemetry.
    """

    def __init__(self, file_path: str):
        self.file_path = file_path
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

    def log_round(self, payload: Dict[str, Any]) -> None:
        with open(self.file_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
