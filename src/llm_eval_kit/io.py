"""Loading evaluation cases from JSON or JSONL."""

from __future__ import annotations

import json
from pathlib import Path

from .models import EvalCase


def load_cases(path: str | Path) -> list[EvalCase]:
    path = Path(path)
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON in {path}: {exc}") from exc
        cases = []
        for index, item in enumerate(data, start=1):
            try:
                cases.append(EvalCase.from_dict(item))
            except ValueError as exc:
                raise ValueError(f"case {index}: {exc}") from exc
        return cases

    cases = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON on line {line_number}: {exc}") from exc
        try:
            cases.append(EvalCase.from_dict(item))
        except ValueError as exc:
            raise ValueError(f"line {line_number}: {exc}") from exc
    return cases
