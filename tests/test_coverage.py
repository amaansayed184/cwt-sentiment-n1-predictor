"""Coverage-audit tests: a configured source with no posts must be surfaced."""
from __future__ import annotations

import pandas as pd

from src.config import load_config
from src.ingest.coverage import (COLUMNS, MISSING, OK, source_coverage,
                                 ticker_coverage, uncovered)


def _posts(rows: list[tuple[str, str]]) -> pd.DataFrame:
    """Minimal posts frame: one row per (ticker, source) mention."""
    return pd.DataFrame([{"ticker": t, "source": s} for t, s in rows])


def test_every_configured_pair_is_present_even_with_zero_posts():
    cfg = load_config()
    coverage = source_coverage(_posts([("005930.KS", "naver")]), cfg)
    expected = sum(len(ex.sources) * len(ex.tickers) for ex in cfg.exchanges)
    assert len(coverage) == expected
    assert list(coverage.columns) == COLUMNS


def test_missing_source_is_marked_and_surfaced_per_ticker():
    cfg = load_config()
    # Telegram delivered for every ticker; Naver only for Samsung; LIHKG for
    # two of the five HK tickers.
    coverage = source_coverage(
        _posts([
            ("005930.KS", "naver"), ("005930.KS", "telegram"),
            ("000660.KS", "telegram"), ("035420.KS", "telegram"),
            ("035720.KS", "telegram"), ("005380.KS", "telegram"),
            ("0700.HK", "telegram"), ("0005.HK", "telegram"),
            ("3690.HK", "telegram"), ("1299.HK", "telegram"),
            ("1299.HK", "lihkg"), ("9988.HK", "telegram"),
            ("9988.HK", "lihkg"),
        ]),
        cfg,
    )
    missing = uncovered(coverage)
    # Four KRX tickers have no Naver posts, and four HK tickers have no LIHKG posts.
    krx_missing = set(missing[missing["exchange"] == "KRX"]["ticker"])
    assert krx_missing == {"000660.KS", "035420.KS", "035720.KS", "005380.KS"}
    assert all(row.status == MISSING and row.posts == 0
               for row in missing.itertuples(index=False))
    assert set(missing[missing["exchange"] == "KRX"]["source"]) == {"naver"}

    hk_missing = missing[missing["exchange"] == "HKEX"]
    assert set(hk_missing["source"]) == {"lihkg"}
    assert "0700.HK" in set(hk_missing["ticker"])


def test_covered_pairs_are_counted_not_just_flagged():
    cfg = load_config()
    coverage = source_coverage(
        _posts([("005930.KS", "naver")] * 3 + [("005930.KS", "telegram")]), cfg
    )
    row = coverage[(coverage["ticker"] == "005930.KS") & (coverage["source"] == "naver")]
    assert row["posts"].iloc[0] == 3
    assert row["status"].iloc[0] == OK


def test_ticker_coverage_counts_real_sources_per_ticker():
    cfg = load_config()
    coverage = source_coverage(
        _posts([("005930.KS", "naver"), ("005930.KS", "telegram"),
                ("000660.KS", "telegram")]),
        cfg,
    )
    per_ticker = ticker_coverage(coverage).set_index("ticker")
    assert per_ticker.loc["005930.KS", "sources_covered"] == 2
    assert per_ticker.loc["000660.KS", "sources_covered"] == 1
    assert per_ticker.loc["000660.KS", "sources_configured"] == 2


def test_empty_posts_frame_still_reports_every_configured_pair_as_missing():
    cfg = load_config()
    coverage = source_coverage(pd.DataFrame(columns=["ticker", "source"]), cfg)
    assert not coverage.empty
    assert len(uncovered(coverage)) == len(coverage)
