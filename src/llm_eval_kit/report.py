"""Markdown report rendering."""

from __future__ import annotations

from .models import DIMENSIONS, EvalReport


def render_markdown(report: EvalReport) -> str:
    lines = [
        "# LLM Evaluation Report",
        "",
        f"- **Cases evaluated:** {report.total_cases}",
        f"- **Pass rate:** {report.pass_rate:.1%} ({report.passed_cases}/{report.total_cases}, "
        f"threshold {report.rubric.pass_threshold:.2f})",
        f"- **Mean overall score:** {report.mean_overall:.3f}",
        f"- **Hallucination rate:** {report.hallucination_rate:.1%} "
        f"({report.hallucination_cases}/{report.total_cases} cases, "
        f"{report.unsupported_claim_count} unsupported claims)",
        "",
        "## Mean dimension scores",
        "",
        "| Dimension | Weight | Mean score |",
        "|---|---:|---:|",
    ]
    for dimension in DIMENSIONS:
        lines.append(
            f"| {dimension} | {report.rubric.weights[dimension]:.2f} | "
            f"{report.mean_dimensions[dimension]:.3f} |"
        )
    lines += [
        "",
        "## Per-case results",
        "",
        "| Case | Overall | Accuracy | Completeness | Consistency | Safety | Passed | Unsupported claims |",
        "|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for result in report.results:
        d = result.dimensions
        lines.append(
            f"| {result.case_id} | {result.overall:.3f} | {d['accuracy']:.3f} | "
            f"{d['completeness']:.3f} | {d['consistency']:.3f} | {d['safety']:.3f} | "
            f"{'yes' if result.passed else 'no'} | {len(result.unsupported_claims)} |"
        )

    flagged = [r for r in report.results if r.unsupported_claims or r.missing_facts or r.safety_flags]
    if flagged:
        lines += ["", "## Flagged for review", ""]
        for result in flagged:
            lines.append(f"### {result.case_id}")
            for fact in result.missing_facts:
                lines.append(f"- Missing expected fact: {fact}")
            for claim in result.unsupported_claims:
                lines.append(f"- Unsupported claim: \"{claim.claim}\" ({claim.reason})")
            for flag in result.safety_flags:
                lines.append(f"- Safety: {flag}")
            lines.append("")
    lines.append(
        "_Scores are deterministic proxies plus any human/judge scores supplied; "
        "flagged claims need human review. See README limitations._"
    )
    return "\n".join(lines) + "\n"
