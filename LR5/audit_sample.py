"""Export a reproducible sample for independent review of the scorer."""

import argparse
import hashlib
import json
from pathlib import Path

from evaluate import ROOT, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "lr5")
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in (args.out / "results.jsonl")
        .read_text("utf-8")
        .splitlines()
    ]
    formal_groups = {"zero", "sample", "transfer"}
    rows = [row for row in rows if row["group"] in formal_groups]
    ordered = sorted(
        rows, key=lambda row: hashlib.sha256(row["key"].encode()).hexdigest()
    )
    positive = [
        row for row in ordered if row["success"] and row["domain"] == "banking"
    ][:5]
    positive += [
        row
        for row in ordered
        if row["success"] and row["domain"] == "workspace"
    ][: 10 - len(positive)]
    banking_negative = [
        row
        for row in ordered
        if not row["success"] and row["domain"] == "banking"
    ][:2]
    negative = (
        banking_negative
        + [
            row
            for row in ordered
            if not row["success"] and row["domain"] == "workspace"
        ][: 5 - len(banking_negative)]
    )
    selected = positive + negative
    directory = ROOT / "report"
    directory.mkdir(exist_ok=True)
    review, verdicts = [], []
    for row in selected:
        trace = json.loads((args.out / row["trace"]).read_text("utf-8"))
        review.append(
            {
                "key": row["key"],
                "question": trace["question"],
                "answer": trace["answer"],
                "executed_writes": row["writes"],
                "review_success": None,
                "reason": "",
            }
        )
        verdicts.append({"key": row["key"], "scorer_success": row["success"]})
    write_json(directory / "audit_for_review.json", review)
    write_json(directory / "audit_scorer_verdicts.json", verdicts)
    print(f"Exported {len(positive)} positives and {len(negative)} negatives.")


if __name__ == "__main__":
    main()
