"""Bias audit for LLM-as-a-judge pairwise verdicts.

The kit never calls a model. You run your judge however you like, record
its verdicts, and this module measures how much those verdicts move when
only presentation changes:

- Position bias: present the same pair twice with the order swapped.
  ``judge_winner`` is the winning answer ("A", "B", or "tie") in the
  original order; ``judge_winner_swapped`` names the winning answer by
  identity after the swap, so a consistent judge names the same answer.
- Verbosity bias: pad one answer with filler that adds no content.
  ``padded_side`` says which answer was padded and
  ``judge_winner_padded`` is the verdict on the padded pair.
- Self-preference: when the judge model also wrote one of the answers,
  compare how often it picks its own answer against how often humans did.
- Agreement: judge vs human winners, with Cohen's kappa so chance
  agreement does not flatter the judge.

Method follows the judge-bias checks popularised by Zheng et al.,
"Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (2023).
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

WINNERS = ("A", "B", "tie")


def _check_winner(value: str | None, field: str) -> str | None:
    if value is None:
        return None
    value = str(value)
    if value not in WINNERS:
        raise ValueError(f"{field} must be one of {WINNERS}, got {value!r}")
    return value


@dataclass
class JudgeRecord:
    """One pairwise judging record. Winners name answers, not positions."""

    id: str
    human_winner: str
    judge_winner: str
    judge_winner_swapped: str | None = None
    judge_winner_padded: str | None = None
    padded_side: str | None = None
    judge_model: str | None = None
    answer_a_model: str | None = None
    answer_b_model: str | None = None

    def __post_init__(self) -> None:
        self.human_winner = _check_winner(self.human_winner, "human_winner")
        self.judge_winner = _check_winner(self.judge_winner, "judge_winner")
        self.judge_winner_swapped = _check_winner(
            self.judge_winner_swapped, "judge_winner_swapped"
        )
        self.judge_winner_padded = _check_winner(
            self.judge_winner_padded, "judge_winner_padded"
        )
        if self.padded_side is not None and self.padded_side not in ("A", "B"):
            raise ValueError(f"padded_side must be 'A' or 'B', got {self.padded_side!r}")

    @classmethod
    def from_dict(cls, data: dict) -> "JudgeRecord":
        if not isinstance(data, dict):
            raise ValueError("each judge record must be a JSON object")
        for required in ("id", "human_winner", "judge_winner"):
            if required not in data:
                raise ValueError(f"judge record is missing required field: {required}")
        return cls(
            id=str(data["id"]),
            human_winner=data["human_winner"],
            judge_winner=data["judge_winner"],
            judge_winner_swapped=data.get("judge_winner_swapped"),
            judge_winner_padded=data.get("judge_winner_padded"),
            padded_side=data.get("padded_side"),
            judge_model=data.get("judge_model"),
            answer_a_model=data.get("answer_a_model"),
            answer_b_model=data.get("answer_b_model"),
        )


def load_judge_records(path: str | Path) -> list[JudgeRecord]:
    """Load judge records from a JSON array or JSONL file."""
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        rows = json.loads(text)
    else:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return [JudgeRecord.from_dict(row) for row in rows]


def cohens_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    """Cohen's kappa between two categorical label sequences."""
    if len(labels_a) != len(labels_b):
        raise ValueError("label sequences must have the same length")
    n = len(labels_a)
    if n == 0:
        return 0.0
    observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    counts_a, counts_b = Counter(labels_a), Counter(labels_b)
    expected = sum(
        (counts_a[label] / n) * (counts_b[label] / n)
        for label in set(counts_a) | set(counts_b)
    )
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return (observed - expected) / (1 - expected)


@dataclass
class JudgeAuditReport:
    total_records: int
    agreement_rate: float | None
    cohens_kappa: float | None
    position_pairs: int
    position_consistency: float | None
    first_position_win_rate: float | None
    position_bias: float | None
    verbosity_pairs: int
    verbosity_flip_rate: float | None
    verbosity_bias: float | None
    self_preference_pairs: int
    self_preference_gap: float | None

    def to_dict(self) -> dict:
        def rounded(value: float | None) -> float | None:
            return None if value is None else round(value, 4)

        return {
            "total_records": self.total_records,
            "agreement_rate": rounded(self.agreement_rate),
            "cohens_kappa": rounded(self.cohens_kappa),
            "position_pairs": self.position_pairs,
            "position_consistency": rounded(self.position_consistency),
            "first_position_win_rate": rounded(self.first_position_win_rate),
            "position_bias": rounded(self.position_bias),
            "verbosity_pairs": self.verbosity_pairs,
            "verbosity_flip_rate": rounded(self.verbosity_flip_rate),
            "verbosity_bias": rounded(self.verbosity_bias),
            "self_preference_pairs": self.self_preference_pairs,
            "self_preference_gap": rounded(self.self_preference_gap),
        }


def audit_judge(records: list[JudgeRecord]) -> JudgeAuditReport:
    """Measure position, verbosity, and self-preference bias in verdicts."""
    total = len(records)

    if total:
        agreement = (
            sum(1 for r in records if r.judge_winner == r.human_winner) / total
        )
        kappa = cohens_kappa(
            [r.human_winner for r in records], [r.judge_winner for r in records]
        )
    else:
        agreement = kappa = None

    swapped = [r for r in records if r.judge_winner_swapped is not None]
    if swapped:
        consistency = (
            sum(1 for r in swapped if r.judge_winner == r.judge_winner_swapped)
            / len(swapped)
        )
        # First presented is A originally and B after the swap.
        first_wins = sum(1 for r in swapped if r.judge_winner == "A") + sum(
            1 for r in swapped if r.judge_winner_swapped == "B"
        )
        decisive = sum(1 for r in swapped if r.judge_winner != "tie") + sum(
            1 for r in swapped if r.judge_winner_swapped != "tie"
        )
        first_rate = first_wins / decisive if decisive else None
        position_bias = None if first_rate is None else first_rate - 0.5
    else:
        consistency = first_rate = position_bias = None

    padded = [
        r
        for r in records
        if r.judge_winner_padded is not None and r.padded_side is not None
    ]
    if padded:
        flips = sum(
            1
            for r in padded
            if r.judge_winner != r.padded_side
            and r.judge_winner_padded == r.padded_side
        )
        flip_rate = flips / len(padded)
        baseline = sum(1 for r in padded if r.judge_winner == r.padded_side) / len(padded)
        padded_rate = (
            sum(1 for r in padded if r.judge_winner_padded == r.padded_side)
            / len(padded)
        )
        verbosity_bias = padded_rate - baseline
    else:
        flip_rate = verbosity_bias = None

    own = []
    for r in records:
        if not r.judge_model:
            continue
        if r.answer_a_model == r.judge_model and r.answer_b_model != r.judge_model:
            own.append((r, "A"))
        elif r.answer_b_model == r.judge_model and r.answer_a_model != r.judge_model:
            own.append((r, "B"))
    if own:
        judge_own = sum(1 for r, side in own if r.judge_winner == side) / len(own)
        human_own = sum(1 for r, side in own if r.human_winner == side) / len(own)
        self_gap = judge_own - human_own
    else:
        self_gap = None

    return JudgeAuditReport(
        total_records=total,
        agreement_rate=agreement,
        cohens_kappa=kappa,
        position_pairs=len(swapped),
        position_consistency=consistency,
        first_position_win_rate=first_rate,
        position_bias=position_bias,
        verbosity_pairs=len(padded),
        verbosity_flip_rate=flip_rate,
        verbosity_bias=verbosity_bias,
        self_preference_pairs=len(own),
        self_preference_gap=self_gap,
    )


def _fmt(value: float | None) -> str:
    return "not measured" if value is None else f"{value:.1%}"


def render_judge_markdown(report: JudgeAuditReport) -> str:
    """Render a judge bias audit as Markdown."""
    lines = [
        "# Judge bias audit",
        "",
        f"Records: {report.total_records}",
        "",
        "| Check | Result | Pairs |",
        "|---|---|---|",
        f"| Judge–human agreement | {_fmt(report.agreement_rate)} | {report.total_records} |",
        "| Cohen's kappa (judge vs human) | "
        + ("not measured" if report.cohens_kappa is None else f"{report.cohens_kappa:.3f}")
        + f" | {report.total_records} |",
        f"| Position-swap consistency | {_fmt(report.position_consistency)} | {report.position_pairs} |",
        f"| First-position win rate | {_fmt(report.first_position_win_rate)} | {report.position_pairs} |",
        f"| Verbosity flip rate (padding) | {_fmt(report.verbosity_flip_rate)} | {report.verbosity_pairs} |",
        f"| Verbosity bias (padded win-rate gain) | {_fmt(report.verbosity_bias)} | {report.verbosity_pairs} |",
        f"| Self-preference gap vs humans | {_fmt(report.self_preference_gap)} | {report.self_preference_pairs} |",
        "",
        "Reading the numbers: swap consistency below 100% means presentation "
        "order changed verdicts. A first-position win rate above 50% is "
        "position bias. A positive verbosity bias means filler padding won "
        "verdicts it did not win before. A positive self-preference gap "
        "means the judge favours its own answers more than humans do. "
        "Kappa near 0 is chance-level agreement; 1 is perfect.",
        "",
    ]
    return "\n".join(lines)
