from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Dict, Any, List


class JsonlLogger:
    def __init__(self, save_dir: str, run_name: str = "pid_sr_run") -> None:
        os.makedirs(save_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = os.path.join(save_dir, f"{run_name}_{timestamp}")
        os.makedirs(self.run_dir, exist_ok=True)
        self.iter_path = os.path.join(self.run_dir, "iterations.jsonl")
        self.summary_path = os.path.join(self.run_dir, "summary.json")
        self._summary_rows: List[Dict[str, Any]] = []

    def log_iteration(self, record: Dict[str, Any]) -> None:
        with open(self.iter_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def add_summary_row(self, row: Dict[str, Any]) -> None:
        self._summary_rows.append(row)

    def write_summary(self, extra: Dict[str, Any] | None = None) -> None:
        payload = {
            "num_tasks": len(self._summary_rows),
            "tasks": self._summary_rows,
        }
        if extra:
            payload.update(extra)
        with open(self.summary_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

