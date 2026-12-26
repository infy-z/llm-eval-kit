"""Command-line interface: llm-eval-kit evaluate cases.jsonl --out report.md"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .io import load_cases
from .models import Rubric
from .report import render_markdown
from .scoring import evaluate_cases


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-eval-kit",
        description="Evaluate LLM outputs with a weighted rubric and hallucination flagging.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    evaluate = sub.add_parser("evaluate", help="Evaluate cases from a JSON or JSONL file")
    evaluate.add_argument("input", help="Path to cases .json or .jsonl file")
    evaluate.add_argument("--out", help="Write Markdown report to this path")
    evaluate.add_argument("--json", help="Write JSON report to this path")
    evaluate.add_argument("--threshold", type=float, default=0.7, help="Pass threshold (default 0.7)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "evaluate":
        try:
            cases = load_cases(args.input)
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        report = evaluate_cases(cases, rubric=Rubric(pass_threshold=args.threshold))
        markdown = render_markdown(report)
        if args.out:
            Path(args.out).write_text(markdown, encoding="utf-8")
        else:
            print(markdown)
        if args.json:
            Path(args.json).write_text(
                json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8"
            )
        print(
            f"evaluated {report.total_cases} cases | pass rate {report.pass_rate:.1%} | "
            f"hallucination rate {report.hallucination_rate:.1%} | "
            f"mean overall {report.mean_overall:.3f}",
            file=sys.stderr,
        )
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
