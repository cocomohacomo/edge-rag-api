"""Evaluate transcript-summary Gold cases through the production pipeline."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.summary_composer import compose_summary
from rag.summary_validator import validate_summary
from rag.transcript_ledger import build_transcript_ledger
from rag.transcript_normalizer import normalize_transcript
from rag.transcript_schema import TranscriptInput
from rag.topic_segmenter import segment_topics


def _pipeline(raw: dict):
    transcript = TranscriptInput.from_dict(raw)
    topics = segment_topics(normalize_transcript(transcript))
    ledger = build_transcript_ledger(topics, transcript)
    return transcript, ledger, compose_summary(ledger)


def _mutate(summary, mutation: dict):
    old, new = mutation["old"], mutation["new"]
    sentences = list(summary.narrative_summary)
    changed = False
    for index, sentence in enumerate(sentences):
        if old in sentence.text:
            sentences[index] = replace(sentence, text=sentence.text.replace(old, new, 1))
            changed = True
            break
    if not changed:
        raise ValueError(f"mutation target not found: {old!r}")
    return replace(summary, narrative_summary=tuple(sentences))


def _behavior_errors(ledger, summary, expected: dict) -> list[str]:
    actual_kinds = sorted(claim.kind for claim in ledger.claims)
    expected_kinds = sorted(expected["claim_kinds"])
    errors = []
    if actual_kinds != expected_kinds:
        errors.append(f"claim_kinds expected={expected_kinds} actual={actual_kinds}")
    structured = summary.structured_summary
    checks = {
        "decision_count": len(structured.decisions),
        "action_count": len(structured.action_items),
        "position_types": sorted(item.position_type for item in structured.speaker_positions),
        "unresolved_count": len(structured.unresolved_items),
        "condition_count": len(structured.risks_and_conditions),
    }
    for key, actual in checks.items():
        wanted = expected[key]
        if actual != (sorted(wanted) if key == "position_types" else wanted):
            errors.append(f"{key} expected={wanted} actual={actual}")
    if "condition_parts" in expected:
        actual_conditions = structured.conditions
        actual_parts = list(actual_conditions[0].condition_parts) if actual_conditions else []
        wanted_parts = expected["condition_parts"]
        if actual_parts != wanted_parts:
            errors.append(f"condition_parts expected={wanted_parts} actual={actual_parts}")
        actual_target = actual_conditions[0].applies_to if actual_conditions else None
        wanted_target = expected.get("condition_target")
        if actual_target != wanted_target:
            errors.append(f"condition_target expected={wanted_target!r} actual={actual_target!r}")
    if "action_owner" in expected or "action_deadline" in expected:
        action = structured.action_items[0] if structured.action_items else None
        actual_owner = action.owner if action else None
        actual_deadline = action.deadline if action else None
        if actual_owner != expected.get("action_owner"):
            errors.append(f"action_owner expected={expected.get('action_owner')!r} actual={actual_owner!r}")
        if actual_deadline != expected.get("action_deadline"):
            errors.append(f"action_deadline expected={expected.get('action_deadline')!r} actual={actual_deadline!r}")
    if "action_items" in expected:
        actual_actions = [
            {"owner": item.owner, "deadline": item.deadline}
            for item in structured.action_items
        ]
        wanted_actions = expected["action_items"]
        if actual_actions != wanted_actions:
            errors.append(f"action_items expected={wanted_actions} actual={actual_actions}")
    if "action_owner_deadline_null_count" in expected:
        actual = sum(item.owner is None and item.deadline is None
                     for item in structured.action_items)
        wanted = expected["action_owner_deadline_null_count"]
        if actual != wanted:
            errors.append(f"action_owner_deadline_null_count expected={wanted} actual={actual}")
    if "expected_statuses" in expected:
        actual = sorted(claim.status for claim in ledger.claims)
        wanted = sorted(expected["expected_statuses"])
        if actual != wanted:
            errors.append(f"claim_statuses expected={wanted} actual={actual}")
    if "expected_relations" in expected:
        actual = sorted(relation.relation for relation in ledger.relations)
        wanted = sorted(expected["expected_relations"])
        if actual != wanted:
            errors.append(f"claim_relations expected={wanted} actual={actual}")
    # Every emitted summary item must retain a valid reference into the original transcript.
    if any(not item.evidence for item in summary.narrative_summary):
        errors.append("narrative item without evidence")
    return errors


def evaluate_rows(rows: list[dict]) -> dict:
    tp = tn = fp = fn = behavior_failures = 0
    issue_hits: Counter[str] = Counter()
    issue_misses: Counter[str] = Counter()
    results = []
    for row in rows:
        transcript, ledger, summary = _pipeline(row["transcript"])
        behavior_errors = _behavior_errors(ledger, summary, row["expected"])
        if row.get("mutation"):
            summary = _mutate(summary, row["mutation"])
        report = validate_summary(ledger, summary, transcript)
        expected_valid = bool(row["expected_valid"])
        predicted_valid = report.valid
        if expected_valid and predicted_valid:
            tp += 1
        elif not expected_valid and not predicted_valid:
            tn += 1
            codes = {issue.code for issue in report.issues}
            if row["expected_issue"] in codes:
                issue_hits[row["expected_issue"]] += 1
            else:
                issue_misses[row["expected_issue"]] += 1
        elif not expected_valid and predicted_valid:
            fp += 1
            issue_misses[row["expected_issue"]] += 1
        else:
            fn += 1
        behavior_failures += bool(behavior_errors)
        results.append({
            "id": row["id"], "expected_valid": expected_valid,
            "predicted_valid": predicted_valid,
            "expected_issue": row.get("expected_issue"),
            "actual_issues": [issue.code for issue in report.issues],
            "behavior_errors": behavior_errors,
            "correct": expected_valid == predicted_valid and not behavior_errors,
        })
    total = len(rows)
    return {
        "schema_version": 1,
        "suite": "transcript_summary_gold",
        "case_count": total,
        "true_accept": tp,
        "true_reject": tn,
        "false_accept": fp,
        "false_reject": fn,
        "behavior_failures": behavior_failures,
        "accuracy": round((tp + tn) / total, 4) if total else 0.0,
        "false_accept_rate": round(fp / (fp + tn), 4) if fp + tn else 0.0,
        "false_reject_rate": round(fn / (fn + tp), 4) if fn + tp else 0.0,
        "expected_issue_hits": dict(sorted(issue_hits.items())),
        "expected_issue_misses": dict(sorted(issue_misses.items())),
        "cases": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", default="benchmarks/transcript_summary_gold.jsonl")
    parser.add_argument("--output", default="transcript-summary-gold-results.json")
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.gold).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    result = evaluate_rows(rows)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if (result["false_accept"] or result["false_reject"] or result["behavior_failures"]
            or result["expected_issue_misses"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
