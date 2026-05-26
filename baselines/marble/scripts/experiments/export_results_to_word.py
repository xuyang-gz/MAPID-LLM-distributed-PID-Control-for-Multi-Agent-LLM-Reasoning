from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from docx import Document


REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = REPO_ROOT / "result" / "experiments"
OUTPUT_PATH = EXPERIMENT_ROOT / "experiment_results_report_latest.docx"


def read_summary(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def safe_int(value: str) -> int:
    try:
        return int(value)
    except Exception:
        return 0


def add_table(document: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for idx, header in enumerate(headers):
        table.rows[0].cells[idx].text = header
    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].text = value


def main() -> None:
    document = Document()
    document.add_heading("MARBLE Experiment Results Report", level=0)
    document.add_paragraph(f"Source folder: {EXPERIMENT_ROOT}")

    summary_paths = sorted(EXPERIMENT_ROOT.glob("*/summary.csv"))
    overview_rows: list[list[str]] = []
    batch_rows: list[tuple[str, Path, list[dict[str, str]]]] = []

    for summary_path in summary_paths:
        batch_name = summary_path.parent.name
        rows = read_summary(summary_path)
        completed = sum(1 for row in rows if row.get("status") == "completed")
        failed = sum(1 for row in rows if row.get("status") == "failed")
        overview_rows.append(
            [
                batch_name,
                str(summary_path),
                datetime.fromtimestamp(summary_path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                str(len(rows)),
                str(completed),
                str(failed),
            ]
        )
        batch_rows.append((batch_name, summary_path, rows))

    document.add_heading("Overview", level=1)
    add_table(
        document,
        ["Batch", "Summary File", "Modified Time(ns)", "Runs", "Completed", "Failed"],
        overview_rows,
    )

    for batch_name, summary_path, rows in batch_rows:
        document.add_page_break()
        document.add_heading(batch_name, level=1)
        document.add_paragraph(f"Summary file: {summary_path}")

        headers = [
            "run_name",
            "status",
            "iteration_count",
            "token_usage",
            "planning_score_mean",
            "pid_enabled",
            "reference_sync",
            "round_count",
            "final_mean_error_norm",
            "final_control_consensus_gap",
            "final_reference_consensus_gap",
            "final_summary_length",
            "final_continue_simulation",
        ]

        detail_rows: list[list[str]] = []
        for row in rows:
            detail_rows.append([row.get(header, "") for header in headers])
        add_table(document, headers, detail_rows)

        if rows:
            document.add_paragraph(
                "Completed: "
                + str(sum(1 for row in rows if row.get("status") == "completed"))
                + " | Failed: "
                + str(sum(1 for row in rows if row.get("status") == "failed"))
            )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    document.save(OUTPUT_PATH)
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
