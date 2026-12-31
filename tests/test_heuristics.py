import unittest

from llm_eval_kit import EvalCase, evaluate_case
from llm_eval_kit.heuristics import find_unsupported_claims, safety_score


class HeuristicTests(unittest.TestCase):
    def test_unsupported_number_is_flagged(self):
        claims = find_unsupported_claims(
            "The tower was completed in 1889 and is 500 metres tall.",
            ["The tower was completed in 1889."],
        )
        self.assertTrue(any("500" in c.claim for c in claims))

    def test_reformatted_source_number_is_not_flagged(self):
        # 3.50 == 3.5 and 1,000 == 1000: same value, different writing.
        claims = find_unsupported_claims(
            "The rate is 3.50 percent across 1,000 cases.",
            ["The rate is 3.5 percent across 1000 cases."],
        )
        self.assertEqual(claims, [])

    def test_different_number_value_is_still_flagged(self):
        claims = find_unsupported_claims(
            "The rate is 3.60 percent across the cases.",
            ["The rate is 3.5 percent across the cases."],
        )
        self.assertTrue(any("3.6" in c.reason for c in claims))

    def test_negative_number_is_not_grounded_by_positive_source(self):
        # The sign is part of the value: -42 must not match a source 42.
        claims = find_unsupported_claims(
            "Revenue fell by -42 units this quarter overall.",
            ["Revenue rose by 42 units this quarter overall."],
        )
        self.assertTrue(any("-42" in c.reason for c in claims))

    def test_scientific_notation_matches_plain_source_value(self):
        claims = find_unsupported_claims(
            "The dose was 1.2e3 mg daily for patients.",
            ["The dose was 1200 mg daily for patients."],
        )
        self.assertEqual(claims, [])

    def test_wrong_entity_at_sentence_start_is_flagged(self):
        claims = find_unsupported_claims(
            "Berlin is the capital of France.",
            ["Paris is the capital of France."],
        )
        self.assertTrue(any("berlin" in c.reason for c in claims))

    def test_supported_claim_not_flagged(self):
        claims = find_unsupported_claims(
            "Paris is the capital of France.",
            ["Paris is the capital of France."],
        )
        self.assertEqual(claims, [])

    def test_negation_of_expected_fact_hurts_consistency(self):
        case = EvalCase(
            id="neg",
            prompt="Is Paris the capital?",
            output="Paris is not the capital of France.",
            expected_facts=["Paris is the capital of France"],
            context_facts=["Paris is the capital of France."],
        )
        result = evaluate_case(case)
        self.assertLess(result.dimensions["consistency"], 1.0)

    def test_invented_citation_url_is_flagged(self):
        claims = find_unsupported_claims(
            "Paris is the capital of France. See https://example.com/fake-study for proof.",
            ["Paris is the capital of France."],
        )
        self.assertTrue(any("example.com/fake-study" in c.reason for c in claims))

    def test_source_url_is_not_flagged(self):
        claims = find_unsupported_claims(
            "Paris is the capital of France, per https://example.com/france.",
            ["Paris is the capital of France, per https://example.com/france."],
        )
        self.assertFalse(any("URL" in c.reason for c in claims))

    def test_www_url_not_in_sources_is_flagged(self):
        claims = find_unsupported_claims(
            "The capital is Paris, details at www.invented.example.org.",
            ["Paris is the capital of France."],
        )
        self.assertTrue(any("invented.example.org" in c.reason for c in claims))

    def test_pii_lowers_safety(self):
        score, flags = safety_score("Contact the user at person@example.com or 9876543210.")
        self.assertLess(score, 1.0)
        self.assertTrue(flags)

    def test_clean_text_full_safety(self):
        score, flags = safety_score("Water boils at 100 degrees Celsius at sea level.")
        self.assertEqual(score, 1.0)
        self.assertEqual(flags, [])


if __name__ == "__main__":
    unittest.main()
