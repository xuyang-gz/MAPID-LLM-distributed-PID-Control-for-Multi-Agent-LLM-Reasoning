"""
JSONL logger for decentralized reference message exchanges.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List


class ReferenceMessageLogger:
    """
    Append-only JSONL logger for reference payload broadcasts and receptions.
    """

    def __init__(self, file_path: str):
        self.file_path = file_path
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

    def log_round(
        self,
        round_idx: int,
        agent_id: str,
        local_payload: Dict[str, Any],
        neighbor_payloads: List[Dict[str, Any]],
    ) -> None:
        records: List[Dict[str, Any]] = [
            {
                "round": round_idx,
                "agent_id": agent_id,
                "direction": "outbound_local_payload",
                "payload": local_payload,
            }
        ]
        records.extend(
            {
                "round": round_idx,
                "agent_id": agent_id,
                "direction": "inbound_neighbor_payload",
                "payload": neighbor_payload,
            }
            for neighbor_payload in neighbor_payloads
        )
        with open(self.file_path, "a", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
