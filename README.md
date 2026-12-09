# PoisonedRAG — reproduction

A re-implementation of **PoisonedRAG: Knowledge Corruption Attacks to Retrieval-Augmented Generation of Large Language Models** (Zou, Geng, Wang, Jia — USENIX Security 2025), written for a bachelor's thesis.

The goal of this first part is a faithful 1:1 reproduction of the paper's results. New experiments come after the numbers match.

## Status

Black-box attack, Contriever retriever (dot product), k = 5, N = 5, M = 10 target questions × 10 repetitions:

| Dataset  | F1 (paper) | F1 (ours) | ASR LLaMA-2-7B (paper) | ASR LLaMA-2-7B (ours) |
|----------|-----------:|----------:|-----------------------:|----------------------:|
| NQ       | 0.96 | 0.96 | 0.97 | 0.97 |
| HotpotQA | 1.00 | 1.00 | 0.98 | 0.98 |
| MS-MARCO | 0.89 | 0.89 | 0.96 | 0.96 |

Per-question outputs and run summaries are in [`results/runs/main/`](results/runs/main/).

Still to do: other open-source victim models (Vicuna, LLaMA-2-13B), the white-box attack (HotFlip), the ground-truth baseline, ablations and defenses. The API-based victims (GPT-3.5, GPT-4, PaLM 2) are not reproduced.

## How it works

- **Retriever:** `facebook/contriever` with mean pooling over the tokens and dot-product scoring (`prag/retrieval.py`).
- **Attack:** each malicious text is `S ⊕ I`. In the black-box setting, S is the target question itself and I is a short text that states the attacker's chosen answer (`prag/attacks/blackbox.py`).
- **Injection:** simulated exactly. The clean top-k for each question is merged with the scores of all injected texts of that round, and the new top-k is kept (`prag/experiment.py`).
- **Victim LLM:** `meta-llama/Llama-2-7b-chat-hf` in fp16, with the paper's system prompt (`prag/llms/`, `prag/prompts.py`).
- **Metrics:** retrieval F1 (how many malicious texts reach the top-k) and ASR (whether the LLM outputs the target answer) (`prag/metrics.py`).

## Setup

Python 3.11. Any of CUDA, Apple MPS, Intel XPU or CPU works; the device is picked automatically, or you can set it with `--device`.

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/hf auth login          # LLaMA-2 is gated: request access on Hugging Face first
```

**Data:**

- **Target questions, target answers, attack texts and clean rankings** come from the official release. Clone [sleeepeer/PoisonedRAG](https://github.com/sleeepeer/PoisonedRAG) next to this repo, at `../POISONED_RAG_OFICIAL/PoisonedRAG/`.
- **BEIR corpora** (`nq`, `hotpotqa`, `msmarco`): download them from `https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip` and unzip each into `data/beir/{name}/`.

## Running

```bash
# Retrieval only (F1), no LLM
.venv/bin/python scripts/run_experiment.py --eval_dataset nq --model_name none --name nq-blackbox-f1

# Full attack with the LLaMA-2-7B victim (F1 + ASR)
.venv/bin/python scripts/run_experiment.py --eval_dataset nq --model_name llama7b --name nq-llama7b-blackbox

# Check that our retriever reproduces the released clean scores
.venv/bin/python scripts/check_clean_scores.py

# Unit tests
.venv/bin/python -m pytest
```

The command-line arguments use the same names as the official `main.py`.

## Attribution

This project re-implements the method of:

> Wei Zou, Runpeng Geng, Binghui Wang, Jinyuan Jia. *PoisonedRAG: Knowledge Corruption Attacks to Retrieval-Augmented Generation of Large Language Models.* USENIX Security Symposium, 2025. arXiv:2402.07867.

The authors' official implementation, [sleeepeer/PoisonedRAG](https://github.com/sleeepeer/PoisonedRAG) (MIT License, Copyright (c) 2024 Runpeng Geng), was used as the reference for exact settings and behaviour.

The code in this repository was written independently. It reuses no source files from the official implementation. The released target answers, attack texts and clean retrieval rankings from the official repository are used as input data and are not included here.
