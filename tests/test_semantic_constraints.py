import unittest

from rag.semantic_constraints import validate_semantic_constraints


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


if __name__ == "__main__":
    unittest.main()
