import json
import tempfile
import unittest
from pathlib import Path

from rag.semantic_constraints import validate_semantic_constraints
from benchmarks.evaluate_semantic_gold import evaluate


class SemanticConstraintTests(unittest.TestCase):
    def check(self, answer, evidence):
        return validate_semantic_constraints(answer, [{"source": "policy.md", "text": evidence}])

    def test_rejects_polarity_flip_with_same_predicate(self):
        self.assertFalse(self.check("外部GPUを前提とする。", "外部GPUを前提としない。")["valid"])

    def test_rejects_added_negation(self):
        self.assertFalse(self.check("ネットワーク接続を必要としない。", "ネットワーク接続を必要とする。")["valid"])

    def test_preserves_negation_equivalent_form(self):
        self.assertTrue(self.check("外部GPUを前提としません。", "外部GPUを前提としない。")["valid"])

    def test_preserves_prohibition_and_rejects_flip(self):
        self.assertTrue(self.check("第三者への再配布を禁止する。", "第三者への再配布を禁止する。")["valid"])
        self.assertFalse(self.check("第三者への再配布は禁止されていない。", "第三者への再配布を禁止する。")["valid"])

    def test_rejects_double_negation_scope_change(self):
        self.assertFalse(self.check("申請をする場合は対象外とする。", "申請をしない場合は対象外とする。")["valid"])

    def test_condition_type_and_target_are_both_checked(self):
        evidence = "所得に応じて補助額を決定する。"
        self.assertTrue(self.check("所得に応じて補助額を決定する。", evidence)["valid"])
        self.assertFalse(self.check("申請した場合に補助額を決定する。", evidence)["valid"])

    def test_condition_drop_is_rejected(self):
        self.assertFalse(self.check("補助対象とする。", "申請書を提出した場合に限り補助対象とする。")["valid"])

    def test_ratio_and_unit_are_exact(self):
        self.assertTrue(self.check("補助率は1/2とする。", "補助率は1/2とする。")["valid"])
        self.assertFalse(self.check("補助率は2/3とする。", "補助率は1/2とする。")["valid"])
        self.assertFalse(self.check("メモリ容量は8MBとする。", "メモリ容量は8GBとする。")["valid"])

    def test_deadline_date_and_operator_are_preserved(self):
        evidence = "提出期限は2026年12月20日までとする。"
        self.assertTrue(self.check(evidence, evidence)["valid"])
        self.assertFalse(self.check("提出期限は2026年12月21日までとする。", evidence)["valid"])
        self.assertFalse(self.check("提出期限は2026年12月20日です。", evidence)["valid"])

    def test_compound_quantity_unit_and_deadline(self):
        evidence = "補助率は1/2、上限額は80万円、申請期限は2026年12月20日までとする。"
        self.assertTrue(self.check(evidence, evidence)["valid"])
        self.assertFalse(self.check(
            "補助率は1/2、上限額は80円、申請期限は2026年12月20日までとする。",
            evidence)["valid"])

    def test_gold_dataset_has_zero_false_accept_and_reject(self):
        result = evaluate(Path("benchmarks/semantic_gold.jsonl"))
        self.assertEqual(result["false_accept"], 0, msg=str(result))
        self.assertEqual(result["false_reject"], 0, msg=str(result))


if __name__ == "__main__":
    unittest.main()
