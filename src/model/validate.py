"""Walk-forward (expanding window) validation for time series.

Why not a random split?
-----------------------
A random train/test split lets the model see the future: a row from day 8 can
land in the training set while day 3 is being tested. Financial series are
autocorrelated, so that inflates every metric and is worthless as evidence.

Walk-forward instead mimics reality:

    fold 1: train [bars 0..29]      -> test [30..34]
    fold 2: train [bars 0..34]      -> test [35..39]
    fold 3: train [bars 0..39]      -> test [40..44] ...

The training window expands, the test window is always *after* it, and no row
is ever shuffled. Splits are made on timestamps, shared by all tickers, so a
fold never mixes the same hour across the train/test boundary.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def walk_forward_splits(timestamps: pd.Series, min_train: int,
                        test_window: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return ``(train_idx, test_idx)`` pairs over sorted unique timestamps."""
    unique = np.sort(pd.Series(timestamps).dropna().unique())
    n = len(unique)
    if n <= min_train:
        return []
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    start = min_train
    values = pd.Series(timestamps).to_numpy()
    while start < n:
        cutoff = unique[start]
        end_time = unique[min(start + test_window, n) - 1]
        train_idx = np.where(values < cutoff)[0]
        test_mask = (values >= cutoff) & (values <= end_time)
        test_idx = np.where(test_mask)[0]
        if len(train_idx) and len(test_idx):
            splits.append((train_idx, test_idx))
        start += test_window
    return splits


def assert_chronological(splits: list[tuple[np.ndarray, np.ndarray]],
                         timestamps: pd.Series) -> None:
    """Verify that each fold trains strictly before it tests."""
    ts = pd.to_datetime(pd.Series(timestamps), utc=True).to_numpy()
    for train_idx, test_idx in splits:
        if ts[train_idx].max() >= ts[test_idx].min():
            raise AssertionError("walk-forward fold trains on data at/after its test window")
