"""llm-eval-kit: rubric-based LLM output evaluation with hallucination flagging."""

from .io import load_cases
from .models import CaseResult, EvalCase, EvalReport, Rubric, UnsupportedClaim
from .report import render_markdown
from .scoring import evaluate_case, evaluate_cases

__version__ = "0.1.1"

__all__ = [
    "CaseResult",
    "EvalCase",
    "EvalReport",
    "Rubric",
    "UnsupportedClaim",
    "evaluate_case",
    "evaluate_cases",
    "load_cases",
    "render_markdown",
    "__version__",
]
