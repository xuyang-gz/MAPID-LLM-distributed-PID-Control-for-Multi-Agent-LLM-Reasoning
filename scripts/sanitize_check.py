#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "node_modules"}
SKIP_EXT = {".png", ".jpg", ".jpeg", ".gif", ".pdf", ".zip", ".pyc", ".pkl", ".npy", ".so"}
PATTERNS = {
    "openai_sk_key": re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    "aws_access_key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "google_api_key": re.compile(r"AIza[0-9A-Za-z_\-]{35}"),
    "bearer_token": re.compile(r"Bearer\s+[A-Za-z0-9._\-]{24,}", re.IGNORECASE),
    "assignment_secret": re.compile(r"(?i)(api[_-]?key|secret|password|token)\s*[:=]\s*['\"]([^'\"]{8,})['\"]"),
}
PLACEHOLDERS = {"your-api-key", "your_api_key", "changeme", "none", "null", "example", "${openai_api_key}"}


def is_binary(path: Path) -> bool:
    try:
        return b"\0" in path.read_bytes()[:2048]
    except Exception:
        return True


def scan(root: Path, forbidden: list[str]) -> list[tuple[str, Path, int, str]]:
    findings = []
    forbidden_patterns = [("forbidden_literal", re.compile(re.escape(x))) for x in forbidden if x]
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.suffix.lower() in SKIP_EXT:
            continue
        if is_binary(path):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        patterns = list(PATTERNS.items()) + forbidden_patterns
        for name, pattern in patterns:
            for line_no, line in enumerate(text.splitlines(), start=1):
                m = pattern.search(line)
                if not m:
                    continue
                snippet = m.group(0)
                if name == "assignment_secret":
                    candidate = m.group(2).strip().lower()
                    if candidate in PLACEHOLDERS or "your" in candidate or "example" in candidate:
                        continue
                if "secrets." in line or "${{ secrets" in line:
                    continue
                findings.append((name, path.relative_to(root), line_no, line.strip()[:220]))
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description="Scan package for accidental secrets or forbidden literals.")
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--forbidden", action="append", default=[], help="Extra literal that must not appear")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    findings = scan(root, args.forbidden)
    if findings:
        for kind, path, line_no, snippet in findings:
            print(f"{kind}: {path}:{line_no}: {snippet}")
        return 1
    print("sanitize_check: no key-like secrets or forbidden literals found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
