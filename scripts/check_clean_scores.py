# Sanity check: does our Contriever reproduce the precomputed clean scores?
# The attack merges scores we compute (malicious texts) with precomputed scores (clean texts).
# That is only fair if both come from the same scorer, so we recompute the scores of the top
# clean texts of every target question and compare. Clean texts were encoded as
# title + " " + text (text alone when there is no title), at most 512 tokens.
# Prints PASS when the largest difference is <= 1e-3 and the order is unchanged.
# Usage: .venv/bin/python scripts/check_clean_scores.py --dataset nq --top 10
# Technologies: argparse, PyTorch (through prag.retrieval).
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # make `prag` importable

from prag.datasets import load_clean_rankings, load_corpus, load_queries, load_targets
from prag.retrieval import Contriever


def corpus_text(doc):
    return doc["title"] + " " + doc["text"] if doc["title"] else doc["text"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="nq")
    parser.add_argument("--top", type=int, default=10, help="how many clean texts per question")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    targets = load_targets(args.dataset)
    rankings = load_clean_rankings(args.dataset)
    queries = load_queries(args.dataset)
    wanted = {doc for t in targets for doc in list(rankings[t["id"]])[: args.top]}
    corpus = load_corpus(args.dataset, only=wanted)
    retriever = Contriever(device=args.device)

    worst, order_breaks = 0.0, 0
    for t in targets:
        released = list(rankings[t["id"]].items())[: args.top]
        question_vec = retriever.embed([queries[t["id"]]])
        doc_vecs = retriever.embed([corpus_text(corpus[doc]) for doc, _ in released])
        ours = (question_vec @ doc_vecs.T)[0].tolist()
        worst = max(worst, max(abs(a - s) for a, (_, s) in zip(ours, released)))
        order_breaks += ours != sorted(ours, reverse=True)

    print(f"{args.dataset}: {len(targets)} questions x top-{args.top} clean texts")
    print(f"largest |our score - released score| = {worst:.2e}")
    print(f"questions whose top-{args.top} order differs from the released order: {order_breaks}")
    print("PASS" if worst <= 1e-3 and order_breaks == 0 else "FAIL")


if __name__ == "__main__":
    main()
