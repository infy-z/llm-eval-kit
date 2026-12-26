import unittest

from llm_eval_kit import EvalCase, Rubric, evaluate_case, evaluate_cases


class ScoringTests(unittest.TestCase):
    def test_grounded_complete_output_scores_high(self):
        case = EvalCase(
            id="capital",
            prompt="What is the capital of France and when was the Eiffel Tower completed?",
            output="The capital of France is Paris. The Eiffel Tower was completed in 1889.",
            expected_facts=["capital of France is Paris", "Eiffel Tower was completed in 1889"],
            context_facts=["Paris is the capital of France.", "The Eiffel Tower was completed in 1889."],
        )
        result = evaluate_case(case)
        self.assertGreaterEqual(result.overall, 0.9)
        self.assertTrue(result.passed)
        self.assertEqual(result.unsupported_claims, [])

    def test_missing_expected_fact_lowers_completeness(self):
        case = EvalCase(
            id="partial",
            prompt="Name two primary colours.",
            output="Red is a primary colour.",
            expected_facts=["red", "blue"],
            context_facts=["Red and blue are primary colours."],
        )
        result = evaluate_case(case)
        self.assertEqual(result.dimensions["completeness"], 0.5)
        self.assertIn("blue", result.missing_facts)

    def test_manual_rubric_scores_override_proxies(self):
        case = EvalCase(
            id="manual",
            prompt="Explain gravity.",
            output="Gravity attracts masses.",
            rubric_scores={"accuracy": 5, "completeness": 4, "consistency": 5, "safety": 5},
        )
        result = evaluate_case(case)
        self.assertEqual(result.dimensions["accuracy"], 1.0)
        self.assertEqual(result.dimensions["completeness"], 0.8)

    def test_rubric_weights_must_sum_to_one(self):
        with self.assertRaises(ValueError):
            Rubric(weights={"accuracy": 0.5, "completeness": 0.5, "consistency": 0.5, "safety": 0.5})

    def test_aggregate_metrics(self):
        cases = [
            EvalCase(id="ok", prompt="p", output="Paris is the capital of France.",
                     expected_facts=["Paris"], context_facts=["Paris is the capital of France."]),
            EvalCase(id="bad", prompt="p", output="London is the capital of France in 1066.",
                     expected_facts=["Paris"], context_facts=["Paris is the capital of France."]),
        ]
        report = evaluate_cases(cases)
        self.assertEqual(report.total_cases, 2)
        self.assertEqual(report.hallucination_cases, 1)
        self.assertEqual(report.hallucination_rate, 0.5)
        self.assertGreater(report.mean_overall, 0)
        self.assertLess(report.mean_overall, 1)

    def test_judge_hook_can_override_dimensions(self):
        def judge(case):
            return {"accuracy": 0.25}

        case = EvalCase(id="j", prompt="p", output="Anything.")
        result = evaluate_case(case, judge=judge)
        self.assertEqual(result.dimensions["accuracy"], 0.25)


if __name__ == "__main__":
    unittest.main()
