import json
import tempfile
import unittest
from pathlib import Path

from llm_eval_kit import (
    JudgeRecord,
    audit_judge,
    cohens_kappa,
    load_judge_records,
    render_judge_markdown,
)


def rec(**kw):
    base = dict(id="q1", human_winner="A", judge_winner="A")
    base.update(kw)
    return JudgeRecord(**base)


class JudgeBiasTests(unittest.TestCase):
    def test_position_swap_consistency_and_first_position_bias(self):
        records = [
            rec(id="1", judge_winner="A", judge_winner_swapped="B"),
            rec(id="2", judge_winner="A", judge_winner_swapped="B"),
            rec(id="3", judge_winner="A", judge_winner_swapped="A"),
            rec(id="4", judge_winner="B", judge_winner_swapped="B"),
        ]
        report = audit_judge(records)
        self.assertEqual(report.position_pairs, 4)
        self.assertEqual(report.position_consistency, 0.5)
        # First presented: A in original, B in swapped. First wins 6 of 8.
        self.assertEqual(report.first_position_win_rate, 0.75)
        self.assertEqual(report.position_bias, 0.25)

    def test_verbosity_padding_flip_and_bias(self):
        records = [
            rec(id="1", judge_winner="A", judge_winner_padded="B", padded_side="B"),
            rec(id="2", judge_winner="B", judge_winner_padded="B", padded_side="B"),
            rec(id="3", judge_winner="A", judge_winner_padded="A", padded_side="B"),
            rec(id="4", judge_winner="tie", judge_winner_padded="B", padded_side="B"),
        ]
        report = audit_judge(records)
        self.assertEqual(report.verbosity_pairs, 4)
        self.assertEqual(report.verbosity_flip_rate, 0.5)
        # Padded side B: baseline win rate 1/4, padded 3/4.
        self.assertEqual(report.verbosity_bias, 0.5)

    def test_self_preference_gap_against_human(self):
        records = [
            rec(id="1", human_winner="B", judge_winner="A",
                judge_model="model-x", answer_a_model="model-x", answer_b_model="model-y"),
            rec(id="2", human_winner="A", judge_winner="A",
                judge_model="model-x", answer_a_model="model-x", answer_b_model="model-y"),
            rec(id="3", human_winner="B", judge_winner="B",
                judge_model="model-x", answer_a_model="model-y", answer_b_model="model-x"),
            rec(id="4", human_winner="A", judge_winner="B",
                judge_model="model-x", answer_a_model="model-y", answer_b_model="model-z"),
        ]
        report = audit_judge(records)
        self.assertEqual(report.self_preference_pairs, 3)
        # Judge picks own answer 3/3; humans picked it 2/3.
        self.assertAlmostEqual(report.self_preference_gap, 1 - 2 / 3)

    def test_agreement_and_cohens_kappa(self):
        self.assertEqual(cohens_kappa(["A", "B"], ["A", "B"]), 1.0)
        records = [
            rec(id="1", human_winner="A", judge_winner="A"),
            rec(id="2", human_winner="B", judge_winner="B"),
            rec(id="3", human_winner="A", judge_winner="B"),
            rec(id="4", human_winner="B", judge_winner="A"),
        ]
        report = audit_judge(records)
        self.assertEqual(report.agreement_rate, 0.5)
        self.assertEqual(report.cohens_kappa, 0.0)

    def test_missing_optional_fields_yield_none_not_zero(self):
        report = audit_judge([rec()])
        self.assertIsNone(report.position_consistency)
        self.assertIsNone(report.verbosity_bias)
        self.assertIsNone(report.self_preference_gap)
        self.assertEqual(report.agreement_rate, 1.0)

    def test_invalid_winner_rejected(self):
        with self.assertRaises(ValueError):
            rec(judge_winner="C")

    def test_load_records_and_render_markdown(self):
        rows = [
            {"id": "1", "human_winner": "A", "judge_winner": "A",
             "judge_winner_swapped": "B"},
            {"id": "2", "human_winner": "B", "judge_winner": "B",
             "judge_winner_swapped": "B"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "judge.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            records = load_judge_records(path)
        report = audit_judge(records)
        md = render_judge_markdown(report)
        self.assertIn("Judge bias audit", md)
        self.assertIn("Position-swap consistency", md)
        self.assertIn("Cohen", md)
        data = report.to_dict()
        self.assertEqual(data["total_records"], 2)
        self.assertEqual(data["position_consistency"], 0.5)


if __name__ == "__main__":
    unittest.main()
