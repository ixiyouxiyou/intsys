"""Show one recorded RAG example and recompute evidence coverage offline."""
import argparse
import json

import run_rag as rag


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Ask Ollama to classify the example once")
    args = parser.parse_args()
    run = rag.ROOT / "runs" / "lr2-dev-20261210-125222-d59b"
    rows = [r for r in read_jsonl(run / "results.jsonl") if r["mode"] == "rag_k3"]
    example = next(r for r in rows if r["claim_id"] == 1132)
    print("Claim 1132 | RAG k=3")
    print("Retrieved top 5:", [d["doc_id"] for d in example["retrieval_top5"]])
    print("Passed documents:", [d["doc_id"] for d in example["passed_evidence"]])
    print("Gold evidence (document -> sentence groups):", example["gold_evidence"])
    print("Complete evidence passed:", example["evidence_covered"])
    print("Recorded answer:", example["pred_label"], flush=True)

    if args.live:
        client = rag.OpenAI(base_url=rag.BASE, api_key="ollama", timeout=60, max_retries=0)
        reply = client.chat.completions.create(
            model=rag.MODEL,
            messages=[{"role": "user", "content": example["prompt"]}],
            temperature=0,
            max_tokens=128,
            response_format=rag.SCHEMA,
        )
        print("Live answer:", reply.choices[0].message.content, flush=True)

    data = rag.ROOT / "data"
    docs = {d["doc_id"]: d for d in read_jsonl(data / "corpus.jsonl")}
    claims = {r["id"]: r["claim"] for r in read_jsonl(data / "claims_dev.jsonl")}
    subjects = [r for r in rows if r["gold_label"] in {"SUPPORT", "CONTRADICT"}]
    tokenizer = rag.AutoTokenizer.from_pretrained(rag.TOK_REPO, revision=rag.TOK_REV, local_files_only=True)
    print("\nComplete evidence coverage (same rankings, no model calls):", flush=True)
    for budget in (2048, 1024):
        rag.BUDGET = budget
        covered = 0
        for r in subjects:
            _, passed, _ = rag.pack(
                tokenizer, claims[r["claim_id"]], r["selected_doc_ids"], docs, r["mode"]
            )
            available = {str(d["doc_id"]): set(d["sentences"]) for d in passed}
            covered += any(
                set(group) <= available.get(doc_id, set())
                for doc_id, groups in r["gold_evidence"].items()
                for group in groups
            )
        print(f"{budget} tokens: {covered}/{len(subjects)} ({covered / len(subjects):.1%})", flush=True)


if __name__ == "__main__":
    main()
