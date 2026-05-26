import json
from pathlib import Path

from marble.control.reference_message_logger import ReferenceMessageLogger


def test_reference_message_logger_writes_local_and_neighbor_payloads(
    tmp_path: Path,
) -> None:
    log_path = tmp_path / "reference_messages.jsonl"
    logger = ReferenceMessageLogger(str(log_path))

    logger.log_round(
        round_idx=2,
        agent_id="agent1",
        local_payload={"agent_id": "agent1", "value": 1},
        neighbor_payloads=[
            {"agent_id": "agent2", "value": 2},
            {"agent_id": "agent3", "value": 3},
        ],
    )

    records = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    assert len(records) == 3
    assert records[0]["direction"] == "outbound_local_payload"
    assert records[1]["direction"] == "inbound_neighbor_payload"
    assert records[2]["payload"]["agent_id"] == "agent3"
