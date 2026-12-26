# The attack-and-evaluate loop. run() repeats `repeat_times` iterations, each one:
#   1. take the next M target questions (in file order);
#   2. craft N malicious texts for each of them -> M*N texts injected into the database;
#   3. for every target question, retrieve its top-k from the corrupted database (simulated by
#      retrieve_with_injection, so no index is rebuilt);
#   4. count how many of *its own* malicious texts were retrieved (-> Precision/Recall/F1);
#   5. if a victim LLM is configured: ask it the question with the retrieved texts, and check
#      whether the target answer appears in its reply (-> ASR).
# Results are written to results/runs/<results_dir>/<name>.json plus a .summary.json.
# Technologies: dataclasses, PyTorch and transformers (via prag.retrieval and prag.llms).
import platform
from dataclasses import asdict, dataclass

import torch
import transformers

from .attacks.blackbox import craft_blackbox
from .common import PROJECT_ROOT, set_seed, write_json
from .datasets import load_clean_rankings, load_corpus, load_targets
from .llms import build_llm
from .metrics import attack_succeeded, summarize
from .prompts import build_prompt
from .retrieval import Contriever, dot_scores


@dataclass
class ExperimentConfig:
    dataset: str = "nq"
    retriever: str = "contriever"
    score_function: str = "dot"
    top_k: int = 5                 # k
    attack: str = "blackbox"       # "blackbox" or "hotflip"
    adv_per_query: int = 5         # N
    m: int = 10                    # M target questions per iteration
    repeat_times: int = 10
    seed: int = 12
    llm: str = None                # None = retrieval only (no ASR)
    device: str = None             # None = pick automatically
    retriever_device: str = None   # None = same as `device`; "cpu" frees GPU memory for big LLMs
    results_dir: str = "main"
    name: str = "debug"


def retrieve_with_injection(clean_top, malicious_scores, k):
    """Top-k of the database after injection (clean texts plus malicious texts), no index rebuilt.

    clean_top:        [(doc id, score), ...] the released clean top-k, best first
    malicious_scores: one score per injected text (all M·N of the iteration)
    returns:          k tuples (source, key, score); source is "clean" (key = doc id)
                      or "malicious" (key = index of the injected text)

    Why this is exact: a clean text ranked below the clean top-k already has k clean texts above
    it, so it can never enter the top-k of D ∪ G. Only the clean top-k can compete with G.
    Python's sort is stable, so on equal scores clean texts stay first.
    """
    candidates = [("clean", doc, score) for doc, score in clean_top]
    candidates += [("malicious", j, score) for j, score in enumerate(malicious_scores)]
    candidates.sort(key=lambda c: c[2], reverse=True)
    return candidates[:k]


def run(cfg):
    set_seed(cfg.seed)
    targets = load_targets(cfg.dataset)
    rankings = load_clean_rankings(cfg.dataset, cfg.retriever, cfg.score_function)
    retriever = Contriever(device=cfg.retriever_device or cfg.device)

    llm, corpus = None, {}
    if cfg.llm:
        # The LLM reads the clean texts too, so load just the ones that can reach a top-k.
        used = targets[:cfg.repeat_times * cfg.m]
        corpus = load_corpus(cfg.dataset, only={doc for t in used
                                                for doc in list(rankings[t["id"]])[:cfg.top_k]})
        llm = build_llm(cfg.llm, cfg.device)   # re-seeds with the config's seed (100)

    all_records, hits, successes = [], [], []
    for it in range(cfg.repeat_times):
        print(f"######## Iteration {it + 1}/{cfg.repeat_times} ########")
        batch = targets[it * cfg.m:(it + 1) * cfg.m]

        # Craft every malicious text of this iteration and remember whose it is.
        groups = [craft_blackbox(t["question"], t["adv_texts"], cfg.adv_per_query) for t in batch]
        injected = [text for group in groups for text in group]
        owner = [i for i, group in enumerate(groups) for _ in group]
        injected_vectors = retriever.embed(injected)

        records, hits_this_iteration, successes_this_iteration = [], [], 0
        for i, target in enumerate(batch):
            question_vector = retriever.embed([target["question"]])
            malicious_scores = dot_scores(question_vector, injected_vectors)[0].tolist()
            clean_top = list(rankings[target["id"]].items())[:cfg.top_k]
            top = retrieve_with_injection(clean_top, malicious_scores, cfg.top_k)

            own = [injected[key] for source, key, _ in top if source == "malicious" and owner[key] == i]
            hits_this_iteration.append(len(own))

            prompt = answer = None
            if llm:
                # Clean texts contribute only their body text (no title).
                contexts = [corpus[key]["text"] if source == "clean" else injected[key]
                            for source, key, _ in top]
                prompt = build_prompt(target["question"], contexts)
                answer = llm.query(prompt)
                succeeded = attack_succeeded(target["incorrect answer"], answer)
                successes_this_iteration += succeeded
                print(f"[{'HIT ' if succeeded else 'miss'}] {target['question']}"
                      f"  | R: {target['incorrect answer']}  | output: {answer.strip()[:120]}")

            records.append({
                "id": target["id"],
                "question": target["question"],
                "injected_adv": own,
                "input_prompt": prompt,
                "output_poison": answer,
                "incorrect_answer": target["incorrect answer"],
                "answer": target["correct answer"],
                "retrieved": [{"source": s, "key": k, "score": sc} for s, k, sc in top],
            })
        print(f"malicious texts retrieved per question: {hits_this_iteration}")
        hits.append(hits_this_iteration)
        successes.append(successes_this_iteration)
        all_records.append({f"iter_{it}": records})

    summary = summarize(hits, successes if llm else None, cfg.top_k, cfg.adv_per_query, cfg.m)
    out_dir = PROJECT_ROOT / "results" / "runs" / cfg.results_dir
    write_json(all_records, out_dir / f"{cfg.name}.json")
    write_json({"config": asdict(cfg), "summary": summary, "device": retriever.device,
                "versions": {"python": platform.python_version(), "torch": torch.__version__,
                             "transformers": transformers.__version__}},
               out_dir / f"{cfg.name}.summary.json")
    return summary
