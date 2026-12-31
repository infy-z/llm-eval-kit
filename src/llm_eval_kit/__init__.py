"""llm-eval-kit: rubric-based LLM output evaluation with hallucination flagging."""

from .io import load_cases
from .judge_bias import (
    JudgeAuditReport,
    JudgeRecord,
    audit_judge,
    cohens_kappa,
    load_judge_records,
    render_judge_markdown,
)
from .models import CaseResult, EvalCase, EvalReport, Rubric, UnsupportedClaim
from .report import render_markdown
from .scoring import evaluate_case, evaluate_cases

__version__ = "0.2.0"

__all__ = [
    "CaseResult",
    "EvalCase",
    "EvalReport",
    "JudgeAuditReport",
    "JudgeRecord",
    "audit_judge",
    "cohens_kappa",
    "Rubric",
    "UnsupportedClaim",
    "evaluate_case",
    "evaluate_cases",
    "load_cases",
    "load_judge_records",
    "render_judge_markdown",
    "render_markdown",
    "__version__",
]
