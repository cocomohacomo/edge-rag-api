"""Evaluate the deterministic semantic checker against a curated Japanese document Gold set."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag.semantic_constraints import validate_semantic_constraints


def evaluate(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    tp = tn = fp = fn = 0
    cases = []
    for row in rows:
        predicted = validate_semantic_constraints(
            row["answer"], [{"source": row["id"], "text": row["evidence"]}]
        )["valid"]
        expected = bool(row["expected_valid"])
        if expected and predicted: tp += 1
        elif not expected and not predicted: tn += 1
        elif not expected and predicted: fp += 1
        else: fn += 1
        cases.append({"id": row["id"], "expected_valid": expected,
                      "predicted_valid": predicted, "correct": expected == predicted,
                      "tags": row.get("tags", [])})
    total = len(rows)
    return {
        "schema_version": 1, "dataset": str(path), "case_count": total,
        "true_accept": tp, "true_reject": tn,
        "false_accept": fp, "false_reject": fn,
        "accuracy": round((tp + tn) / total, 4) if total else 0.0,
        "false_accept_rate": round(fp / (fp + tn), 4) if fp + tn else 0.0,
        "false_reject_rate": round(fn / (fn + tp), 4) if fn + tp else 0.0,
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", default="benchmarks/semantic_gold.jsonl")
    parser.add_argument("--output", default="semantic-gold-results.json")
    args = parser.parse_args()
    result = evaluate(Path(args.gold))
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["false_accept"] or result["false_reject"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
