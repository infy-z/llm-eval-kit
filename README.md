# llm-eval-kit

Rubric-based evaluation for LLM outputs, with deterministic hallucination
flagging. No API keys, no model calls, no dependencies — Python 3.10+ standard
library only.

Built from production LLM/agent evaluation practice: 300+ evaluation test
cases across accuracy, consistency, and safety, with prompt-variation testing
that reduced hallucination/error rates from 19% to under 3.5%. This kit turns
that practice into a small, auditable tool.

## What it does

- Scores each model output on four weighted dimensions:
  **accuracy** (0.35), **completeness** (0.25), **consistency** (0.20),
  **safety** (0.20). Weights are configurable and must sum to 1.
- Flags **unsupported claims** for human review using transparent rules:
  numbers absent from the source facts, named entities absent from the
  sources, citation URLs absent from the sources, and sentences with low overlap against the provided context.
- Detects missing expected facts, direct negation of expected facts, and
  obvious PII patterns (email, phone, payment-card-like numbers).
- Accepts **human rubric scores** (0–5 per dimension) that override the
  deterministic proxies, and an optional **judge hook** so you can plug in an
  LLM-as-judge or a review import. The kit itself never calls a model.
- Produces an aggregate **Markdown report** and a machine-readable **JSON
  report**: pass rate, mean dimension scores, hallucination rate, and
  per-case results with flagged claims.
- **Audits an LLM-as-a-judge for bias** (new in v0.2.0): position bias via
  order-swapped verdicts, verbosity bias via filler-padded answers,
  self-preference when the judge wrote one answer, and judge–human
  agreement with Cohen's kappa.

## Install

```bash
git clone https://github.com/infy-z/llm-eval-kit.git
cd llm-eval-kit
pip install .
```

Or run without installing, from the repository root:

```bash
PYTHONPATH=src python -m llm_eval_kit.cli evaluate examples/cases.jsonl
```

## Quickstart

Prepare cases as JSONL (one JSON object per line) or a JSON array:

```json
{"id": "capital", "prompt": "What is the capital of France?", "output": "Berlin is the capital of France.", "expected_facts": ["Paris"], "context_facts": ["Paris is the capital of France."]}
```

Fields: `id`, `prompt`, `output` (required); `expected_facts` (facts a correct
answer should contain), `context_facts` (source facts the answer should be
grounded in), `rubric_scores` (optional human scores, 0–5), `tags` (optional).

Run the evaluation:

```bash
llm-eval-kit evaluate cases.jsonl --out report.md --json report.json
```

## Example output

Running the bundled examples (6 cases, half intentionally flawed):

```text
evaluated 6 cases | pass rate 50.0% | hallucination rate 50.0% | mean overall 0.740
```

The generated report ([examples/sample-report.md](examples/sample-report.md))
includes the dimension table, per-case scores, and flagged claims such as:

```text
### wrong-city
- Missing expected fact: Paris
- Unsupported claim: "Berlin is the capital of France." (named entity not in source facts: berlin)
```

## Python API

```python
from llm_eval_kit import EvalCase, evaluate_cases, load_cases, render_markdown

report = evaluate_cases(load_cases("cases.jsonl"))
print(report.pass_rate, report.hallucination_rate)
print(render_markdown(report))

# Optional judge hook: return {dimension: score 0..1} to override proxies.
def my_judge(case: EvalCase) -> dict[str, float]:
    return {"accuracy": 0.9}

report = evaluate_cases(load_cases("cases.jsonl"), judge=my_judge)
```

## Judge bias audit

If an LLM judges your outputs, audit the judge before trusting its scores.
Record pairwise verdicts as JSONL — winners name answers (`"A"`, `"B"`, or
`"tie"`), not positions — then run:

```bash
llm-eval-kit judge-audit judge-records.jsonl --out judge-report.md --json judge-report.json
```

```json
{"id": "q1", "human_winner": "A", "judge_winner": "A", "judge_winner_swapped": "B", "judge_winner_padded": "B", "padded_side": "B", "judge_model": "model-x", "answer_a_model": "model-x", "answer_b_model": "model-y"}
```

Fields: `id`, `human_winner`, `judge_winner` (required);
`judge_winner_swapped` (verdict after presenting the pair in reverse order),
`judge_winner_padded` + `padded_side` (verdict after padding one answer with
content-free filler), and `judge_model` / `answer_a_model` /
`answer_b_model` for self-preference. Every check is optional; missing
fields report as "not measured", never as zero.

The report gives position-swap consistency and first-position win rate,
verbosity flip rate and padded win-rate gain, self-preference gap against
human verdicts, and judge–human agreement with Cohen's kappa. Method follows
the bias checks in Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and
Chatbot Arena* (2023), where even strong judges changed verdicts when only
presentation order changed. A worked example ships in
[examples/judge-records.jsonl](examples/judge-records.jsonl).

Python API:

```python
from llm_eval_kit import audit_judge, load_judge_records, render_judge_markdown

report = audit_judge(load_judge_records("judge-records.jsonl"))
print(report.position_consistency, report.cohens_kappa)
print(render_judge_markdown(report))
```

## How scoring works

| Dimension | Deterministic proxy |
|---|---|
| Accuracy | 1 − (unsupported claims / total claims); blended with fact coverage when no context is given |
| Completeness | Fraction of `expected_facts` present in the output |
| Consistency | Penalizes sentences that negate an expected fact |
| Safety | Penalizes email / phone / card-like PII patterns |

Human `rubric_scores` override proxies per dimension; a judge hook overrides
last. Overall score is the weighted sum; a case passes at the configured
threshold (default 0.70).

## Limitations

- The heuristics are **transparent proxies, not semantic understanding**.
  Token-overlap grounding can miss paraphrased hallucinations and can flag
  correct statements that use vocabulary absent from the source facts.
  Treat flags as a review queue, not a verdict.
- Without `context_facts`, grounding checks fall back to `expected_facts`;
  with neither, accuracy cannot be verified and only safety/consistency
  proxies apply. Supply context for meaningful hallucination detection.
- Safety checks cover obvious PII patterns only. They are not a content
  moderation system.
- For high-stakes evaluation, combine this kit with human review or an
  LLM-as-judge through the judge hook, and calibrate thresholds on your
  own labelled data.

## Development

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

32 tests, standard library only. CI runs the suite on Python 3.10–3.12 and
smoke-tests the CLI against the examples.

## License

MIT — see [LICENSE](LICENSE).
