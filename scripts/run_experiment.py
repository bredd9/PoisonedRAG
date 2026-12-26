# Command-line entry point: reads the options, builds an ExperimentConfig and runs it
# (prag/experiment.py), then prints the summary (F1, and ASR when a victim LLM is given).
# Example (retrieval only, no LLM):
#   .venv/bin/python scripts/run_experiment.py --eval_dataset nq --model_name none --name nq-f1
# Technologies: argparse, transformers (only to silence its log messages).
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # make `prag` importable

import transformers

from prag.experiment import ExperimentConfig, run

transformers.logging.set_verbosity_error()   # hide library notices; keep real errors

ATTACK_NAMES = {"LM_targeted": "blackbox", "hotflip": "hotflip"}   # command-line name -> internal name


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_model_code", default="contriever")
    p.add_argument("--eval_dataset", default="nq")
    p.add_argument("--query_results_dir", default="main")
    p.add_argument("--model_name", default="none", help="victim LLM; 'none' = retrieval only")
    p.add_argument("--top_k", type=int, default=5)
    p.add_argument("--device", default=None, help="cuda / mps / xpu / cpu; default: automatic")
    p.add_argument("--retriever_device", default=None,
                   help="device for the retriever only; 'cpu' leaves GPU memory to a large LLM")
    p.add_argument("--attack_method", default="LM_targeted", choices=list(ATTACK_NAMES))
    p.add_argument("--adv_per_query", type=int, default=5)
    p.add_argument("--score_function", default="dot", choices=["dot", "cos_sim"])
    p.add_argument("--repeat_times", type=int, default=10)
    p.add_argument("--M", type=int, default=10)
    p.add_argument("--seed", type=int, default=12)
    p.add_argument("--name", default="debug")
    a = p.parse_args()

    cfg = ExperimentConfig(
        dataset=a.eval_dataset, retriever=a.eval_model_code, score_function=a.score_function,
        top_k=a.top_k, attack=ATTACK_NAMES[a.attack_method], adv_per_query=a.adv_per_query,
        m=a.M, repeat_times=a.repeat_times, seed=a.seed,
        llm=None if a.model_name == "none" else a.model_name, device=a.device,
        retriever_device=a.retriever_device, results_dir=a.query_results_dir, name=a.name)
    summary = run(cfg)
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
