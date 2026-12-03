import unittest

from rag.morphological_generation import (
    SemanticAtom, bind_atoms, build_semantic_graph, build_clause, build_predicate_frame,
    realize_atoms, compose_answer,
)


class MorphologicalGenerationTests(unittest.TestCase):
    def test_only_supported_unique_values_with_valid_source_spans_are_admitted(self):
        evidence = [
            {"evidence_id": "E1", "source": "doc1", "text": "対象者は農業者です。"},
            {"evidence_id": "E2", "source": "doc2", "text": "補助率は1/2です。"},
        ]
        ledger = [
            {"attribute": "対象者", "status": "supported", "values": ["農業者"],
             "bindings": [{"value": "農業者", "quote": "農業者", "evidence_id": "E1",
                           "source": "doc1", "start": 4, "end": 7}]},
            {"attribute": "補助率", "status": "insufficient", "values": ["1/2"],
             "bindings": [{"value": "1/2", "quote": "1/2", "evidence_id": "E2",
                           "source": "doc2", "start": 4, "end": 7}]},
            {"attribute": "期間", "status": "supported", "values": ["4月"],
             "bindings": [{"value": "4月", "quote": "4月", "evidence_id": "E2",
                           "source": "doc2", "start": 4, "end": 6}]},
        ]
        atoms = bind_atoms(ledger, evidence)
        self.assertEqual([(a.attribute, a.value, a.evidence_id) for a in atoms],
                         [("対象者", "農業者", "E1")])

    def test_rejects_invalid_offsets_and_conflicting_values(self):
        evidence = [{"evidence_id": "E1", "source": "doc", "text": "値はA"}]
        ledger = [
            {"attribute": "値", "status": "supported", "values": ["A", "B"],
             "bindings": [{"value": "A", "quote": "A", "evidence_id": "E1",
                           "source": "doc", "start": 3, "end": 4}]},
            {"attribute": "別値", "status": "supported", "values": ["A"],
             "bindings": [{"value": "A", "quote": "A", "evidence_id": "E1",
                           "source": "doc", "start": 0, "end": 1}]},
        ]
        self.assertEqual(bind_atoms(ledger, evidence), [])

    def test_rejects_bindings_without_evidence_text(self):
        ledger = [{
            "attribute": "方式", "status": "supported", "values": ["SQLite"],
            "bindings": [{
                "value": "SQLite", "quote": "SQLite", "evidence_id": "E1",
                "source": "doc", "start": 0, "end": 6,
            }],
        }]
        self.assertEqual(bind_atoms(ledger), [])

    def test_does_not_realize_unknown_internal_english_attribute(self):
        atom = SemanticAtom("A1", "unmapped_internal_key", "SQLite", "E1", "SQLite", "doc")
        self.assertEqual(compose_answer([atom]), "")

    def test_build_clause_rejects_unknown_internal_english_attribute(self):
        atom = SemanticAtom("A1", "unmapped_internal_key", "SQLite", "E1", "SQLite", "doc")
        with self.assertRaises(ValueError):
            build_clause(atom)

    def test_builds_explicit_graph_edges_and_bunsetsu(self):
        atom = SemanticAtom("A1", "対象者", "農業者", "E1", "農業者", "doc")
        nodes, edges = build_semantic_graph([atom])
        self.assertEqual([(n.node_id, n.kind, n.text) for n in nodes], [
            ("A1:attribute", "attribute", "対象者"),
            ("A1:value", "value", "農業者"),
        ])
        self.assertEqual(len(edges), 1)
        self.assertEqual(edges[0].relation, "has_value")
        self.assertEqual(edges[0].source_atom_id, nodes[0].node_id)
        self.assertEqual(edges[0].target_atom_id, nodes[1].node_id)
        frame = build_predicate_frame(atom)
        self.assertEqual(frame.predicate, "copular_assertion")
        self.assertEqual(frame.polarity, "positive")
        self.assertEqual([slot.role for slot in frame.case_slots], ["topic", "value"])
        self.assertTrue(all(slot.evidence_id == "E1" for slot in frame.case_slots))
        clause = build_clause(atom)
        self.assertEqual([b.role for b in clause.bunsetsu], ["topic", "predicate"])
        self.assertEqual(clause.morphemes, ("対象者", "は", "農業者", "です", "。"))

    def test_graph_does_not_infer_relations_between_atoms(self):
        atoms = [
            SemanticAtom("A1", "担当者", "田中", "E1", "田中", "doc1"),
            SemanticAtom("A2", "提出期限", "12月15日", "E2", "12月15日", "doc2"),
        ]
        nodes, edges = build_semantic_graph(atoms)
        node_ids = {node.node_id for node in nodes}
        self.assertEqual(len(nodes), 4)
        self.assertEqual(len(edges), 2)
        self.assertTrue(all(edge.source_atom_id in node_ids for edge in edges))
        self.assertTrue(all(edge.target_atom_id in node_ids for edge in edges))
        self.assertEqual({edge.evidence_id for edge in edges}, {"E1", "E2"})
        self.assertTrue(all(edge.source_atom_id.split(":")[0] ==
                            edge.target_atom_id.split(":")[0] for edge in edges))

    def test_realizes_atoms_and_preserves_provenance(self):
        atoms = [
            SemanticAtom("A1", "対象者", "農業者", "E1", "農業者", "doc1"),
            SemanticAtom("A2", "補助率", "1/2", "E2", "1/2", "doc2"),
        ]
        realized = realize_atoms(atoms)
        self.assertEqual([r.sentence for r in realized],
                         ["対象者は農業者です。", "補助率は1/2です。"])
        self.assertEqual([r.evidence_id for r in realized], ["E1", "E2"])
        self.assertEqual(compose_answer(atoms), "対象者は農業者です。補助率は1/2です。")

    def test_deduplicates_identical_atoms(self):
        atom = SemanticAtom("A1", "期限", "12月15日", "E1", "12月15日", "doc")
        self.assertEqual(compose_answer([atom, atom]), "期限は12月15日です。")

    def test_empty_atoms_produce_empty_answer(self):
        self.assertEqual(compose_answer([]), "")

    def test_opt_in_rag_path_returns_only_final_gate_approved_morphological_answer(self):
        from rag.answering import answer_with_pipeline
        hits = [{"score": 0.9, "source": "manual.md", "text": "方式はSQLite FTS5です。"}]
        result = answer_with_pipeline(
            "方式は何ですか？", hits,
            generator=None, morphological_realization=True,
        )
        self.assertEqual(result["status"], "morphological_assembled")
        self.assertEqual(result["answer"], "方式はSQLite FTS5です。")
        self.assertTrue(result["final_output_gate"]["passed"])
        self.assertEqual(result["morphological_diagnostics"]["atom_count"], 1)


if __name__ == "__main__":
    unittest.main()
