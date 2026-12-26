import json
import tempfile
import unittest
from pathlib import Path

from llm_eval_kit import evaluate_cases, load_cases, render_markdown
from llm_eval_kit.cli import main


SAMPLE = [
    {"id": "a", "prompt": "Capital?", "output": "Paris is the capital of France.",
     "expected_facts": ["Paris"], "context_facts": ["Paris is the capital of France."]},
    {"id": "b", "prompt": "Capital?", "output": "Berlin is the capital of France.",
     "expected_facts": ["Paris"], "context_facts": ["Paris is the capital of France."]},
]


class IoReportCliTests(unittest.TestCase):
    def test_load_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.jsonl"
            path.write_text("\n".join(json.dumps(c) for c in SAMPLE), encoding="utf-8")
            cases = load_cases(path)
            self.assertEqual([c.id for c in cases], ["a", "b"])

    def test_load_json_array(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.json"
            path.write_text(json.dumps(SAMPLE), encoding="utf-8")
            self.assertEqual(len(load_cases(path)), 2)

    def test_invalid_line_reports_line_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            path.write_text('{"id": "x", "prompt": "p", "output": "o"}\nnot json\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 2"):
                load_cases(path)

    def test_missing_output_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text(json.dumps([{"id": "x", "prompt": "p"}]), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_cases(path)

    def test_markdown_report_contains_headlines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.jsonl"
            path.write_text("\n".join(json.dumps(c) for c in SAMPLE), encoding="utf-8")
            report = evaluate_cases(load_cases(path))
            md = render_markdown(report)
            self.assertIn("# LLM Evaluation Report", md)
            self.assertIn("Hallucination rate", md)
            self.assertIn("| a |", md)

    def test_cli_writes_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "cases.jsonl"
            src.write_text("\n".join(json.dumps(c) for c in SAMPLE), encoding="utf-8")
            md_out = Path(tmp) / "report.md"
            json_out = Path(tmp) / "report.json"
            code = main(["evaluate", str(src), "--out", str(md_out), "--json", str(json_out)])
            self.assertEqual(code, 0)
            self.assertTrue(md_out.exists())
            data = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(data["total_cases"], 2)
            self.assertIn("hallucination_rate", data)


if __name__ == "__main__":
    unittest.main()
