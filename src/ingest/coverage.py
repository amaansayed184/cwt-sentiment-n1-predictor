"""Per-ticker social-source coverage audit.

A source being *configured* for an exchange does not mean it returned posts for
every ticker on that exchange. In this project it did not: Naver returned posts
for Samsung only, and LIHKG matched two of the five HK tickers, so several
tickers are single-source. The brief requires two different social sources per
exchange, so that shortfall has to be measured and reported, not implied away by
an exchange-level total.

This module builds the full (exchange, ticker, configured source) grid, counts
the committed posts in each cell and marks every cell with zero posts as
``missing``. It runs automatically at the end of the ingest stage and can be
re-run against the committed data at any time:

    python -m src.ingest.coverage           # print the audit, write the CSV
    python -m src.ingest.coverage --strict  # exit 1 if any cell is empty
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from src.config import DATA_PROCESSED, Config, load_config
from src.logutil import get_logger

log = get_logger("coverage")

COLUMNS = ["exchange", "ticker", "source", "posts", "status"]
# status values
OK = "ok"
MISSING = "missing"


def source_coverage(posts: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Count posts per configured (exchange, ticker, source) cell.

    Returns one row per *configured* combination, including the ones with zero
    posts, so a missing source is visible rather than absent from the table.
    """
    if posts is None or posts.empty or "ticker" not in posts.columns:
        counts: dict[tuple[str, str], int] = {}
    else:
        counts = (
            posts.groupby(["ticker", "source"]).size().astype(int).to_dict()
        )

    rows: list[dict] = []
    for exchange in cfg.exchanges:
        for ticker in exchange.tickers:
            for source in exchange.sources:
                n = int(counts.get((ticker.ticker, source), 0))
                rows.append({
                    "exchange": exchange.id,
                    "ticker": ticker.ticker,
                    "source": source,
                    "posts": n,
                    "status": OK if n > 0 else MISSING,
                })
    return pd.DataFrame(rows, columns=COLUMNS)


def uncovered(coverage: pd.DataFrame) -> pd.DataFrame:
    """The cells where a configured source returned zero posts for a ticker."""
    if coverage.empty:
        return coverage
    return coverage[coverage["status"] == MISSING].reset_index(drop=True)


def ticker_coverage(coverage: pd.DataFrame) -> pd.DataFrame:
    """One row per ticker: how many configured sources actually produced posts."""
    if coverage.empty:
        return pd.DataFrame(columns=["exchange", "ticker", "sources_covered", "posts"])
    out = (
        coverage.assign(covered=(coverage["status"] == OK).astype(int))
        .groupby(["exchange", "ticker"], as_index=False)
        .agg(sources_covered=("covered", "sum"),
             sources_configured=("source", "count"),
             posts=("posts", "sum"))
    )
    return out


def log_coverage(coverage: pd.DataFrame) -> None:
    """Log a one-line summary and a warning for every empty cell."""
    missing = uncovered(coverage)
    for row in missing.itertuples(index=False):
        log.warning("%s: no %s posts in the window - this ticker is missing one "
                    "of its configured sources", row.ticker, row.source)
    if missing.empty:
        log.info("social coverage: every configured (ticker, source) pair has posts")
    else:
        tickers = sorted(missing["ticker"].unique())
        log.warning("social coverage: %d of %d configured (ticker, source) pairs "
                    "returned zero posts (%d tickers affected: %s)",
                    len(missing), len(coverage), len(tickers), ", ".join(tickers))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit per-ticker social source coverage")
    parser.add_argument("--posts", default=str(DATA_PROCESSED / "posts.parquet"),
                        help="normalised posts parquet (default: data/processed/posts.parquet)")
    parser.add_argument("--out", default=str(DATA_PROCESSED / "source_coverage.csv"),
                        help="where to write the coverage CSV")
    parser.add_argument("--strict", action="store_true",
                        help="exit 1 when any configured source returned zero posts")
    args = parser.parse_args(argv)

    posts = pd.read_parquet(args.posts)
    coverage = source_coverage(posts, load_config())

    # Console table: sources as columns, tickers as rows, so the gaps are obvious.
    print(coverage.pivot_table(index=["exchange", "ticker"], columns="source",
                               values="posts", aggfunc="sum", fill_value=0).to_string())

    out = Path(args.out)
    coverage.to_csv(out, index=False)
    ticker_coverage(coverage).to_csv(out.with_name("ticker_source_coverage.csv"), index=False)

    missing = uncovered(coverage)
    print(f"\n{len(coverage) - len(missing)}/{len(coverage)} configured "
          f"(ticker, source) pairs have posts; {len(missing)} returned zero.")
    if not missing.empty:
        print(missing.to_string(index=False))

    log_coverage(coverage)
    return 1 if (args.strict and not missing.empty) else 0


if __name__ == "__main__":
    sys.exit(main())
