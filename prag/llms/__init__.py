# Victim LLMs: build_llm() reads a config file from configs/llms/ and returns the matching wrapper.
# Each wrapper is imported only when needed, so running LLaMA does not require the packages of
# the other providers (FastChat, OpenAI, Google) to be installed.
# Technologies: pathlib, JSON config files.
from pathlib import Path

from ..common import PROJECT_ROOT, read_json

CONFIG_DIR = PROJECT_ROOT / "configs" / "llms"


def build_llm(name, device=None):
    """`name` is a config in configs/llms/ (e.g. "llama7b") or a path to a .json config file."""
    path = Path(name) if str(name).endswith(".json") else CONFIG_DIR / f"{name}.json"
    config = read_json(path)
    provider = config["model_info"]["provider"].lower()
    if provider == "llama":
        from .llama import Llama
        return Llama(config, device)
    if provider == "vicuna":
        from .vicuna import Vicuna
        return Vicuna(config, device)
    raise ValueError(f"Unknown LLM provider: {provider}")
