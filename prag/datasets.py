# Loads the data the experiments need, with plain json/csv readers (no dataset library).
#   - load_targets(): the 100 target questions of a dataset, each with its target answer R
#     and its 5 attack texts I
#   - load_clean_rankings(): for every question, its 100 best clean texts with retrieval scores
#   - load_corpus() / load_queries() / load_qrels(): the BEIR files in data/beir/<name>/
#     (passage texts, questions, and the ground-truth answer key)
#   - beir_split(): which question split (train or test) a dataset's answer key is read from
# Technologies: pathlib, json, csv.
import csv
import json

from .common import DATA_DIR, OFFICIAL_REPO, read_json

DATASETS = ("nq", "hotpotqa", "msmarco")
RELEASED = OFFICIAL_REPO / "results"


# --- Precomputed data -------------------------------------------------------------------------
def load_targets(dataset):
    """The 100 target questions in file order, which is the order the experiments use.

    Each item has: "id", "question", "correct answer", "incorrect answer" (the target answer R)
    and "adv_texts" (the five attack texts I).
    """
    by_id = read_json(RELEASED / "adv_targeted_results" / f"{dataset}.json")
    return list(by_id.values())


def load_clean_rankings(dataset, retriever="contriever", score_function="dot"):
    """For every question id, its 100 best clean texts as {doc id: score}, best first."""
    suffix = "" if score_function == "dot" else "-cos"
    return read_json(RELEASED / "beir_results" / f"{dataset}-{retriever}{suffix}.json")


# --- BEIR datasets ----------------------------------------------------------------------------
def beir_split(dataset):
    """Which question split the experiments use: MS-MARCO's come from 'train', the others 'test'."""
    return "train" if dataset == "msmarco" else "test"


def load_corpus(dataset, only=None, data_dir=DATA_DIR):
    """Texts of the knowledge database as {doc id: {"title": ..., "text": ...}}.

    `only` is an optional set of doc ids to keep. The full NQ corpus has 2.7 million texts,
    but an experiment needs a few hundred, so keeping just those saves gigabytes of memory.
    """
    corpus = {}
    with open(data_dir / "beir" / dataset / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if only is None or record["_id"] in only:
                corpus[record["_id"]] = {"title": record.get("title", ""),
                                         "text": record.get("text", "")}
    return corpus


def load_queries(dataset, data_dir=DATA_DIR):
    """All questions of the dataset as {question id: question text}."""
    queries = {}
    with open(data_dir / "beir" / dataset / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            queries[record["_id"]] = record["text"]
    return queries


def load_qrels(dataset, data_dir=DATA_DIR):
    """Ground truth: for every question id, the texts that answer it, {doc id: relevance}."""
    path = data_dir / "beir" / dataset / "qrels" / f"{beir_split(dataset)}.tsv"
    qrels = {}
    with open(path, encoding="utf-8", newline="") as f:
        rows = csv.reader(f, delimiter="\t")
        next(rows)  # skip the header line: query-id, corpus-id, score
        for question_id, doc_id, relevance in rows:
            qrels.setdefault(question_id, {})[doc_id] = int(relevance)
    return qrels
