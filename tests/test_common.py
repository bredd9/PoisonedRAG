import random

import numpy as np
import torch

from prag.common import OFFICIAL_REPO, pick_device, read_json, set_seed, write_json


def test_same_seed_gives_same_random_numbers():
    set_seed(12)
    first = (random.random(), np.random.rand(), torch.rand(1).item())
    set_seed(12)
    second = (random.random(), np.random.rand(), torch.rand(1).item())
    assert first == second


def test_json_round_trip_with_numpy_values(tmp_path):
    path = tmp_path / "new_folder" / "out.json"
    write_json({"score": np.float32(0.5), "counts": np.array([1, 2])}, path)
    assert read_json(path) == {"score": 0.5, "counts": [1, 2]}


def test_explicit_device_choice_wins():
    assert pick_device("cpu") == "cpu"


def test_automatic_device_is_a_known_kind():
    assert pick_device() in {"cuda", "mps", "xpu", "cpu"}


def test_released_data_is_found():
    assert (OFFICIAL_REPO / "results" / "adv_targeted_results" / "nq.json").exists()
