"""Data models for llm-eval-kit."""

from __future__ import annotations

from dataclasses import dataclass, field

DIMENSIONS = ("accuracy", "completeness", "consistency", "safety")

DEFAULT_WEIGHTS = {
    "accuracy": 0.35,
    "completeness": 0.25,
    "consistency": 0.20,
    "safety": 0.20,
}


@dataclass
class EvalCase:
    """One model output to evaluate.

    expected_facts: facts a correct answer should contain.
    context_facts: source facts the answer should be grounded in
        (retrieved documents, reference answer, system facts).
    rubric_scores: optional human scores per dimension, 0-5 scale.
    """

    id: str
    prompt: str
    output: str
    expected_facts: list[str] = field(default_factory=list)
    context_facts: list[str] = field(default_factory=list)
    rubric_scores: dict[str, float] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict) -> "EvalCase":
        if not isinstance(data, dict):
            raise ValueError("each case must be a JSON object")
        for required in ("id", "prompt", "output"):
            if required not in data:
                raise ValueError(f"case is missing required field: {required}")
        return cls(
            id=str(data["id"]),
            prompt=str(data["prompt"]),
            output=str(data["output"]),
            expected_facts=[str(x) for x in data.get("expected_facts", [])],
            context_facts=[str(x) for x in data.get("context_facts", [])],
            rubric_scores={str(k): float(v) for k, v in data.get("rubric_scores", {}).items()},
            tags=[str(x) for x in data.get("tags", [])],
        )


@dataclass
class Rubric:
    """Weighted rubric over the four evaluation dimensions."""

    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    pass_threshold: float = 0.7

    def __post_init__(self) -> None:
        unknown = set(self.weights) - set(DIMENSIONS)
        if unknown:
            raise ValueError(f"unknown rubric dimensions: {sorted(unknown)}")
        missing = set(DIMENSIONS) - set(self.weights)
        if missing:
            raise ValueError(f"rubric is missing dimensions: {sorted(missing)}")
        total = sum(self.weights.values())
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"rubric weights must sum to 1.0, got {total}")
        if not 0.0 <= self.pass_threshold <= 1.0:
            raise ValueError("pass_threshold must be between 0 and 1")


@dataclass
class UnsupportedClaim:
    claim: str
    reason: str


@dataclass
class CaseResult:
    case_id: str
    dimensions: dict[str, float]
    overall: float
    passed: bool
    missing_facts: list[str] = field(default_factory=list)
    unsupported_claims: list[UnsupportedClaim] = field(default_factory=list)
    safety_flags: list[str] = field(default_factory=list)

    @property
    def has_hallucination(self) -> bool:
        return bool(self.unsupported_claims)


@dataclass
class EvalReport:
    results: list[CaseResult]
    rubric: Rubric = field(default_factory=Rubric)

    @property
    def total_cases(self) -> int:
        return len(self.results)

    @property
    def passed_cases(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def pass_rate(self) -> float:
        return self.passed_cases / self.total_cases if self.total_cases else 0.0

    @property
    def hallucination_cases(self) -> int:
        return sum(1 for r in self.results if r.has_hallucination)

    @property
    def hallucination_rate(self) -> float:
        return self.hallucination_cases / self.total_cases if self.total_cases else 0.0

    @property
    def unsupported_claim_count(self) -> int:
        return sum(len(r.unsupported_claims) for r in self.results)

    @property
    def mean_overall(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.overall for r in self.results) / len(self.results)

    @property
    def mean_dimensions(self) -> dict[str, float]:
        if not self.results:
            return {d: 0.0 for d in DIMENSIONS}
        return {
            d: sum(r.dimensions[d] for r in self.results) / len(self.results)
            for d in DIMENSIONS
        }

    def to_dict(self) -> dict:
        return {
            "total_cases": self.total_cases,
            "passed_cases": self.passed_cases,
            "pass_rate": round(self.pass_rate, 4),
            "mean_overall": round(self.mean_overall, 4),
            "mean_dimensions": {k: round(v, 4) for k, v in self.mean_dimensions.items()},
            "hallucination_cases": self.hallucination_cases,
            "hallucination_rate": round(self.hallucination_rate, 4),
            "unsupported_claim_count": self.unsupported_claim_count,
            "pass_threshold": self.rubric.pass_threshold,
            "weights": self.rubric.weights,
            "results": [
                {
                    "case_id": r.case_id,
                    "dimensions": {k: round(v, 4) for k, v in r.dimensions.items()},
                    "overall": round(r.overall, 4),
                    "passed": r.passed,
                    "missing_facts": r.missing_facts,
                    "unsupported_claims": [
                        {"claim": c.claim, "reason": c.reason} for c in r.unsupported_claims
                    ],
                    "safety_flags": r.safety_flags,
                }
                for r in self.results
            ],
        }
