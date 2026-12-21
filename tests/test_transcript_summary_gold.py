import json
import unittest
from pathlib import Path

from benchmarks.evaluate_transcript_summary_gold import evaluate_rows


class TranscriptSummaryGoldTests(unittest.TestCase):
    def test_curated_gold_suite_passes(self):
        path = Path(__file__).resolve().parents[1] / "benchmarks" / "transcript_summary_gold.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        result = evaluate_rows(rows)
        self.assertEqual(result["false_accept"], 0, result["cases"])
        self.assertEqual(result["false_reject"], 0, result["cases"])
        self.assertEqual(result["behavior_failures"], 0, result["cases"])
        self.assertEqual(result["expected_issue_misses"], {}, result["cases"])
        self.assertEqual(result["case_count"], 36)


if __name__ == "__main__":
    unittest.main()
