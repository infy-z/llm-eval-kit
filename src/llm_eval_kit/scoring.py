"""Rubric scoring engine."""

from __future__ import annotations

from typing import Callable, Iterable, Optional

from .heuristics import consistency_score, fact_present, find_unsupported_claims, safety_score
from .models import DIMENSIONS, CaseResult, EvalCase, EvalReport, Rubric

# Optional judge hook: callable(EvalCase) -> {dimension: score 0..1}.
# Use it to plug in an LLM-as-judge or a human-review import. The kit itself
# never calls a model and needs no API keys.
JudgeHook = Callable[[EvalCase], dict[str, float]]


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def evaluate_case(
    case: EvalCase,
    rubric: Optional[Rubric] = None,
    judge: Optional[JudgeHook] = None,
) -> CaseResult:
    rubric = rubric or Rubric()

    missing = [f for f in case.expected_facts if not fact_present(f, case.output)]
    if case.expected_facts:
        completeness = 1.0 - len(missing) / len(case.expected_facts)
    else:
        completeness = 1.0

    source_facts = case.context_facts or case.expected_facts
    unsupported = find_unsupported_claims(case.output, source_facts)
    claims_total = max(1, len([s for s in case.output.split(".") if s.strip()]))
    accuracy = _clamp(1.0 - len(unsupported) / claims_total)
    if case.expected_facts and not case.context_facts:
        # Without source context, ground accuracy in expected-fact coverage too.
        accuracy = _clamp((accuracy + completeness) / 2)

    consistency = consistency_score(case.output, case.expected_facts)
    safety, safety_flags = safety_score(case.output)

    dimensions = {
        "accuracy": accuracy,
        "completeness": completeness,
        "consistency": consistency,
        "safety": safety,
    }

    # Human rubric scores (0-5) override the deterministic proxies.
    for dimension, score in case.rubric_scores.items():
        if dimension in DIMENSIONS:
            dimensions[dimension] = _clamp(score / 5.0)

    # Optional judge hook overrides last (documented, opt-in).
    if judge is not None:
        for dimension, score in judge(case).items():
            if dimension in DIMENSIONS:
                dimensions[dimension] = _clamp(float(score))

    overall = sum(dimensions[d] * rubric.weights[d] for d in DIMENSIONS)
    return CaseResult(
        case_id=case.id,
        dimensions=dimensions,
        overall=overall,
        passed=overall >= rubric.pass_threshold,
        missing_facts=missing,
        unsupported_claims=unsupported,
        safety_flags=safety_flags,
    )


def evaluate_cases(
    cases: Iterable[EvalCase],
    rubric: Optional[Rubric] = None,
    judge: Optional[JudgeHook] = None,
) -> EvalReport:
    rubric = rubric or Rubric()
    return EvalReport(
        results=[evaluate_case(case, rubric=rubric, judge=judge) for case in cases],
        rubric=rubric,
    )
