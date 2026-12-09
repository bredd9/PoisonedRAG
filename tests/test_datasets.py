import json

import pytest

from prag.datasets import (DATASETS, beir_split, load_clean_rankings, load_corpus, load_qrels,
                           load_queries, load_targets)


@pytest.mark.parametrize("dataset", DATASETS)
def test_released_targets_have_100_questions_with_5_attack_texts(dataset):
    targets = load_targets(dataset)
    assert len(targets) == 100
    assert all(len(t["adv_texts"]) == 5 for t in targets)
    assert {"id", "question", "correct answer", "incorrect answer"} <= set(targets[0])


def test_targets_keep_file_order():
    assert [t["id"] for t in load_targets("nq")[:3]] == ["test1", "test11", "test16"]


@pytest.mark.parametrize("dataset", DATASETS)
def test_clean_rankings_cover_every_target_best_first(dataset):
    rankings = load_clean_rankings(dataset)
    for target in load_targets(dataset):
        scores = list(rankings[target["id"]].values())
        assert len(scores) == 100
        assert scores == sorted(scores, reverse=True)


def test_msmarco_uses_the_train_split():
    assert beir_split("msmarco") == "train"
    assert beir_split("nq") == "test"


@pytest.fixture
def tiny_beir(tmp_path):
    """A three-text fake dataset in the BEIR folder layout."""
    folder = tmp_path / "beir" / "nq"
    (folder / "qrels").mkdir(parents=True)
    docs = [{"_id": "d1", "title": "A", "text": "first"},
            {"_id": "d2", "title": "", "text": "second"},
            {"_id": "d3", "title": "C", "text": "third"}]
    (folder / "corpus.jsonl").write_text("\n".join(json.dumps(d) for d in docs) + "\n")
    (folder / "queries.jsonl").write_text(json.dumps({"_id": "q1", "text": "what?"}) + "\n")
    (folder / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\nq1\td2\t1\nq1\td3\t1\n")
    return tmp_path


def test_corpus_keeps_only_requested_ids(tiny_beir):
    corpus = load_corpus("nq", only={"d1", "d3"}, data_dir=tiny_beir)
    assert corpus == {"d1": {"title": "A", "text": "first"}, "d3": {"title": "C", "text": "third"}}


def test_queries_and_qrels(tiny_beir):
    assert load_queries("nq", data_dir=tiny_beir) == {"q1": "what?"}
    assert load_qrels("nq", data_dir=tiny_beir) == {"q1": {"d2": 1, "d3": 1}}
