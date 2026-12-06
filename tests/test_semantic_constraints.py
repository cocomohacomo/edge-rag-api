import unittest

from rag.semantic_constraints import validate_semantic_constraints
from rag.answering import _evaluate_final_output


class SemanticConstraintTests(unittest.TestCase):
    def _check(self, answer, evidence):
        return validate_semantic_constraints(answer, [{"source": "spec.md", "text": evidence}])

    def test_preserves_explicit_negation(self):
        result = self._check(
            "外部GPUを前提としません。",
            "外部GPUを前提としない。",
        )
        self.assertTrue(result["valid"])

    def test_rejects_negation_drop(self):
        result = self._check(
            "外部GPUを前提とします。",
            "外部GPUを前提としない。",
        )
        self.assertFalse(result["valid"])
        self.assertIn("missing_negation", result["failures"])

    def test_rejects_added_negation(self):
        result = self._check(
            "ネットワーク接続を必要としません。",
            "ネットワーク接続を必要とする。",
        )
        self.assertFalse(result["valid"])
        self.assertIn("unsupported_negation", result["failures"])

    def test_preserves_condition(self):
        result = self._check(
            "申請した場合は補助対象です。",
            "申請した場合は補助対象です。",
        )
        self.assertTrue(result["valid"])

    def test_rejects_condition_drop(self):
        result = self._check(
            "補助対象です。",
            "申請した場合は補助対象です。",
        )
        self.assertFalse(result["valid"])
        self.assertIn("missing_condition", result["failures"])

    def test_preserves_quantity_and_unit(self):
        result = self._check(
            "補助率は1/2です。",
            "補助率は1/2です。",
        )
        self.assertTrue(result["valid"])

    def test_rejects_quantity_change(self):
        result = self._check(
            "補助率は2/3です。",
            "補助率は1/2です。",
        )
        self.assertFalse(result["valid"])

    def test_preserves_deadline(self):
        result = self._check(
            "提出期限は12月15日までです。",
            "提出期限は12月15日までです。",
        )
        self.assertTrue(result["valid"])

    def test_rejects_deadline_change(self):
        result = self._check(
            "提出期限は12月20日までです。",
            "提出期限は12月15日までです。",
        )
        self.assertFalse(result["valid"])

    def test_final_output_gate_rejects_negation_loss(self):
        evidence = [{"evidence_id": "E1", "source": "spec.md",
                     "text": "外部GPUを前提としない。"}]
        gate = _evaluate_final_output(
            "外部GPUを前提とします。", "外部GPUの要件は？",
            [{"source": "spec.md", "text": evidence[0]["text"], "score": 1.0}],
            {"evidence": evidence, "attributes": []},
            {"supported": [], "insufficient": [], "has_conflict": False},
            completion_confirmed=True,
        )
        self.assertFalse(gate["checks"]["semantic_constraints_preserved"])
        self.assertFalse(gate["passed"])

    def test_final_output_gate_rejects_condition_loss(self):
        evidence = [{"evidence_id": "E1", "source": "rules.md",
                     "text": "申請した場合は補助対象です。"}]
        gate = _evaluate_final_output(
            "補助対象です。", "補助対象となる条件は？",
            [{"source": "rules.md", "text": evidence[0]["text"], "score": 1.0}],
            {"evidence": evidence, "attributes": []},
            {"supported": [], "insufficient": [], "has_conflict": False},
            completion_confirmed=True,
        )
        self.assertFalse(gate["checks"]["semantic_constraints_preserved"])
        self.assertFalse(gate["passed"])

    def test_contamination_recovery_uses_one_compact_retry_and_never_leaks_echo(self):
        from rag.answering import answer_with_pipeline

        responses = iter([
            "質問: 方式は何ですか？\\n根拠: 方式はSQLite FTS5です。",
            "方式はSQLite FTS5です。",
        ])
        calls = []

        def generate(prompt):
            calls.append(prompt)
            return next(responses)

        result = answer_with_pipeline(
            "方式は何ですか？",
            [{"source": "search.md", "text": "方式はSQLite FTS5です。", "score": 1.0}],
            generator=generate,
            continuation=False,
            force_generation=True,
        )
        self.assertEqual(len(calls), 2)
        self.assertEqual(result["status"], "generated")
        self.assertEqual(result["reason"], "contamination_recovered")
        self.assertEqual(result["answer"], "方式はSQLite FTS5です。")
        self.assertTrue(result["final_output_gate"]["passed"])
        self.assertEqual(result["generation_rounds"][0]["state"], "contaminated")
        self.assertEqual(result["generation_rounds"][1]["retry_type"], "contamination_recovery")


if __name__ == "__main__":
    unittest.main()
