"""Test cho phần chia fold lặp lại và kiểm định theo cặp dùng trong scripts/run_benchmark.py."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from src.evaluate import assign_folds, paired_test
from src.learned_fusion import make_model

CATEGORIES = {f"{cat}{i}": cat for cat in ("BK", "DS", "VT") for i in range(5)}


@pytest.mark.parametrize("repeat", [0, 1, 7])
def test_each_fold_has_one_video_per_category(repeat):
    folds = assign_folds(CATEGORIES, repeat)
    assert Counter((CATEGORIES[v], f) for v, f in folds.items()) == {(c, f): 1 for c in ("BK", "DS", "VT") for f in range(5)}


def test_folds_are_reproducible_and_vary_between_repeats():
    assert assign_folds(CATEGORIES, 3) == assign_folds(dict(reversed(CATEGORIES.items())), 3)
    assert len({tuple(sorted(assign_folds(CATEGORIES, r).items())) for r in range(6)}) == 6


def test_first_repeat_keeps_sorted_split():
    assert [assign_folds(CATEGORIES, 0)[f"BK{i}"] for i in range(5)] == [0, 1, 2, 3, 4]


def test_paired_test_detects_consistent_difference():
    b = np.random.default_rng(0).normal(size=50)
    r = paired_test(b + 0.1 + 0.01 * np.arange(50) / 50, b)
    assert r["diff"] == pytest.approx(0.1049)
    assert 0.1 < r["ci_low"] < r["diff"] < r["ci_high"] < 0.11
    assert r["p_value"] < 1e-6 and r["wins"] == r["n"] == 50


def test_paired_test_on_noise_is_not_significant():
    rng = np.random.default_rng(1)
    r = paired_test(rng.normal(size=50), rng.normal(size=50))
    assert r["p_value"] > 0.05 and r["ci_low"] < 0 < r["ci_high"]


def test_model_seed_is_configurable():
    assert make_model("gbm").random_state == 0
    assert make_model("gbm", seed=4).random_state == 4
