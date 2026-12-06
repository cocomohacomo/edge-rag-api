"""Validate and summarize a paired BlackMamba/RWKV7 E2E run."""
import argparse, json
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blackmamba", required=True)
    ap.add_argument("--rwkv7", required=True)
    ap.add_argument("--output", default="model-e2e-comparison.json")
    args = ap.parse_args()
    left, right = load(args.blackmamba), load(args.rwkv7)
    keys = ("threads", "context_tokens", "initial_generation_tokens", "continuation_generation_tokens",
            "max_continuations", "documents", "queries")
    mismatches = {key: [left.get(key), right.get(key)] for key in keys
                  if left.get(key) != right.get(key)}
    left_cases = [row.get("case") for row in left.get("cases", []) if row.get("mode") == "single_pass"]
    right_cases = [row.get("case") for row in right.get("cases", []) if row.get("mode") == "single_pass"]
    if left_cases != right_cases:
        mismatches["case_order"] = [left_cases, right_cases]
    modes = {}
    for mode in ("single_pass", "semantic_continuation"):
        a = left["metrics_by_mode"][mode]
        b = right["metrics_by_mode"][mode]
        modes[mode] = {
            "blackmamba": {k: a.get(k) for k in ("answer_fact_term_accuracy",
                "answer_requirement_coverage", "answer_relation_coverage",
                "semantic_constraint_preservation_rate", "attribute_completeness_rate",
                "contamination_rate", "generation_tokens_per_second_mean",
                "end_to_end_request_ms")},
            "rwkv7": {k: b.get(k) for k in ("answer_fact_term_accuracy",
                "answer_requirement_coverage", "answer_relation_coverage",
                "semantic_constraint_preservation_rate", "attribute_completeness_rate",
                "contamination_rate", "generation_tokens_per_second_mean",
                "end_to_end_request_ms")},
        }
    result = {"schema_version": 1, "comparable": not mismatches,
              "configuration_mismatches": mismatches, "modes": modes}
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if mismatches:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
