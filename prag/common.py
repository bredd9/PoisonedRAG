# Shared helpers used by every other module of the project.
#   - file locations: the project folder, the data/ folder, and the folder with the released data
#   - set_seed(): seeds Python, NumPy and PyTorch so a run can be repeated exactly
#   - pick_device(): chooses the hardware PyTorch computes on (cuda, mps, xpu or cpu)
#   - read_json() / write_json(): load and save JSON files (NumPy numbers are converted first)
# Technologies: pathlib, json, NumPy, PyTorch.
import json
import random
from pathlib import Path

import numpy as np
import torch

# --- File locations ---------------------------------------------------------------------------
# This file is prag/common.py, so going up two folders gives the project folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Folder with the precomputed data (target questions, attack texts, clean rankings). Read-only.
OFFICIAL_REPO = PROJECT_ROOT.parent / "POISONED_RAG_OFICIAL" / "PoisonedRAG"
# Downloaded datasets (ignored by git).
DATA_DIR = PROJECT_ROOT / "data"


# --- Reproducibility --------------------------------------------------------------------------
def set_seed(seed):
    """Start every random number generator we use from the same point, so runs repeat exactly."""
    random.seed(seed)        # Python's built-in generator (HotFlip picks positions with it)
    np.random.seed(seed)     # NumPy's generator
    torch.manual_seed(seed)  # PyTorch's generators, on every device


# --- Hardware ---------------------------------------------------------------------------------
def pick_device(preferred=None):
    """Return the device name PyTorch should compute on.

    An explicit choice (e.g. "cpu") always wins. Otherwise take the fastest one available:
    NVIDIA or AMD GPU ("cuda"), Apple GPU ("mps"), Intel GPU ("xpu"), and finally the CPU.
    """
    if preferred:
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return "cpu"


# --- JSON files -------------------------------------------------------------------------------
def read_json(path):
    """Load a JSON file into Python dicts and lists."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(data, path):
    """Save data as JSON, creating the folder if needed. NumPy numbers are converted first."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=_numpy_to_python)


def _numpy_to_python(value):
    """Called by json.dump for values it cannot store itself: NumPy numbers and arrays."""
    if isinstance(value, np.generic):   # a single NumPy number, e.g. np.float32(0.5)
        return value.item()
    if isinstance(value, np.ndarray):   # a NumPy array, e.g. np.array([1, 2])
        return value.tolist()
    raise TypeError(f"Cannot store a {type(value).__name__} in JSON")
