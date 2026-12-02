"""Tests for the walk-forward validation splitter."""
from __future__ import annotations

import pandas as pd
import pytest

from src.model.validate import assert_chronological, walk_forward_splits


def _times(n: int) -> pd.Series:
    return pd.Series(pd.date_range("2026-11-20 01:30", periods=n, freq="h", tz="UTC"))


def test_expanding_window_and_chronological_order():
    ts = _times(50)
    splits = walk_forward_splits(ts, min_train=20, test_window=5)
    assert splits
    previous_train = 0
    for train_idx, test_idx in splits:
        assert len(train_idx) > previous_train        # training window expands
        previous_train = len(train_idx)
        assert len(test_idx) == 5
        assert max(train_idx) < min(test_idx)         # train strictly before test
    assert_chronological(splits, ts)


def test_no_shuffling_preserves_time_order():
    ts = _times(40)
    for _, test_idx in walk_forward_splits(ts, min_train=10, test_window=4):
        assert list(test_idx) == sorted(test_idx)


def test_not_enough_data_gives_no_splits():
    assert walk_forward_splits(_times(10), min_train=20, test_window=5) == []


def test_folds_cover_later_data():
    ts = _times(60)
    splits = walk_forward_splits(ts, min_train=20, test_window=10)
    tested = sorted({i for _, test_idx in splits for i in test_idx})
    assert tested[0] == 20
    assert tested[-1] == 59


def test_assert_chronological_catches_a_bad_split():
    ts = _times(10)
    bad = [(list(range(0, 6)), list(range(3, 8)))]   # overlapping
    with pytest.raises(AssertionError):
        assert_chronological(bad, ts)
