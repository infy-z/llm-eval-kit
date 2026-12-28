# Contributing to llm-eval-kit

Thanks for helping make LLM evaluation more auditable.

## Ground rules

- Standard library only, Python 3.10+. No API keys, no model calls, no
  network access in the kit itself.
- Every heuristic must be deterministic and documented: a flag is a review
  queue entry, not a verdict. Explain new rules in the README limitations
  spirit — say what the rule can and cannot prove.
- Add a test for every new rule, including a case that must **not** flag.

## Development

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python -m llm_eval_kit.cli evaluate examples/cases.jsonl
```

## Pull requests

Keep changes small and focused, describe the evaluation problem the change
solves, and include the test output. Good first contributions: new
deterministic grounding rules, report formats, and labelled example cases.
