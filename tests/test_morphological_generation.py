import unittest

from rag.morphological_generation import (
    SemanticAtom, bind_atoms, realize_atoms, compose_answer,
)


class MorphologicalGenerationTests(unittest.TestCase):
    def test_only_exactly_bound_supported_atoms_are_admitted(self):
        ledger = [
            {"attribute": "対象者", "status": "supported", "values": ["農業者"],
             "bindings": [{"value": "農業者", "quote": "農業者", "evidence_id": "E1", "source": "doc1"}]},
            {"attribute": "補助率", "status": "insufficient", "values": ["1/2"],
             "bindings": [{"value": "1/2", "quote": "1/2", "evidence_id": "E2", "source": "doc2"}]},
            {"attribute": "期間", "status": "supported", "values": ["4月"],
             "bindings": [{"value": "4月", "quote": "4月", "evidence_id": "", "source": "doc3"}]},
        ]
        atoms = bind_atoms(ledger)
        self.assertEqual([(a.attribute, a.value, a.evidence_id) for a in atoms],
                         [("対象者", "農業者", "E1")])

    def test_realizes_each_atom_as_a_template_sentence(self):
        atoms = [
            SemanticAtom("対象者", "農業者", "E1", "農業者", "doc1"),
            SemanticAtom("補助率", "1/2", "E2", "1/2", "doc2"),
        ]
        realized = realize_atoms(atoms)
        self.assertEqual([r.sentence for r in realized],
                         ["対象者は農業者です。", "補助率は1/2です。"])
        self.assertEqual(compose_answer(atoms), "対象者は農業者です。補助率は1/2です。")

    def test_deduplicates_same_atom_but_keeps_distinct_evidence(self):
        atom = SemanticAtom("期限", "12月15日", "E1", "12月15日", "doc")
        self.assertEqual(compose_answer([atom, atom]), "期限は12月15日です。")
        other = SemanticAtom("期限", "12月15日", "E2", "12月15日", "doc2")
        self.assertEqual(len(realize_atoms([atom, other])), 2)

    def test_empty_atoms_produce_empty_answer(self):
        self.assertEqual(compose_answer([]), "")


if __name__ == "__main__":
    unittest.main()
