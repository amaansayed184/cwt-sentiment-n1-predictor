#!/usr/bin/env python
"""Single entry point for the whole pipeline.

Examples
--------
    python run_pipeline.py --exchange all                 # everything, both exchanges
    python run_pipeline.py --exchange HKEX                # one exchange
    python run_pipeline.py --exchange all --stages ingest  # only scrape
    python run_pipeline.py --exchange all --stages report  # rebuild the HTML only

Stages
------
ingest     scrape social posts (Apify), fetch news (Exa) and prices (yfinance)
sentiment  score every post / article and extract stated positions
features   align posts to hourly bars and build the model table
model      walk-forward validation + the live n+1 forecast
report     signal cards, HTML report per exchange, combined index

Each stage writes a parquet/CSV artefact into ``data/processed`` so stages can
be re-run independently, and each logs clearly what was missing.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from datetime import datetime, timezone

import pandas as pd
from dotenv import load_dotenv

from src.config import DATA_PROCESSED, DATA_RAW, REPORTS_DIR, load_config
from src.logutil import get_logger

log = get_logger("pipeline")

STAGES = ["ingest", "sentiment", "features", "model", "report"]
P = DATA_PROCESSED


# ---------------------------------------------------------------------------
# Stage 1 - ingestion
# ---------------------------------------------------------------------------
def stage_ingest(cfg, exchange_ids: list[str]) -> None:
    from src.ingest.apify_client import ApifyClient, total_spent_usd
    from src.ingest.news import fetch_all_news
    from src.ingest.prices import download_prices
    from src.ingest.social import dedupe, fetch_exchange

    log.info("=== STAGE 1/5: ingestion ===")
    exchanges = [cfg.exchange(e) for e in exchange_ids]

    # -- social ---------------------------------------------------------
    client = ApifyClient(dump_raw=True)
    records: list[dict] = []
    for exchange in exchanges:
        log.info("scraping %s sources: %s", exchange.id, exchange.sources)
        records.extend(fetch_exchange(client, exchange, cfg))

    posts = pd.DataFrame(dedupe(records))
    # Enforce the observation window. LIHKG listing mode returns threads that are
    # "active in the last N days", which can include an old thread that just got
    # a new reply, so the filter is applied to the post timestamp itself.
    if not posts.empty:
        from datetime import timedelta

        window_start = datetime.now(timezone.utc) - timedelta(days=cfg.lookback_days)
        stamps = pd.to_datetime(posts["timestamp_utc"], utc=True)
        keep = stamps >= window_start
        if (~keep).any():
            log.info("dropping %d posts older than the %d-day window",
                     int((~keep).sum()), cfg.lookback_days)
        posts = posts[keep].reset_index(drop=True)

    if posts.empty:
        log.error("no social posts ingested - downstream sentiment will be empty")
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M")
        posts.to_parquet(P / "posts.parquet", index=False)
        posts.to_json(DATA_RAW / f"social_normalised_{stamp}.json",
                      orient="records", force_ascii=False, indent=1)
        log.info("saved %d posts for %d tickers (Apify spend so far $%.2f)",
                 len(posts), posts["ticker"].nunique(), total_spent_usd())

    # -- coverage audit ------------------------------------------------
    # An exchange-level post total hides a source that worked for only one of
    # its tickers, so every configured (ticker, source) pair is checked and the
    # empty ones are logged and written out. This is the honest measure of
    # "two social sources per exchange".
    from src.ingest.coverage import log_coverage, source_coverage, ticker_coverage

    coverage = source_coverage(posts, cfg)
    coverage.to_csv(P / "source_coverage.csv", index=False)
    ticker_coverage(coverage).to_csv(P / "ticker_source_coverage.csv", index=False)
    log_coverage(coverage)

    # -- news -----------------------------------------------------------
    news = pd.DataFrame(fetch_all_news(cfg))
    if not news.empty:
        news.to_parquet(P / "news.parquet", index=False)
    else:
        news = pd.DataFrame(columns=["exchange", "ticker", "title", "url", "published_at",
                                     "source", "snippet", "summary", "sentiment_text"])
        news.to_parquet(P / "news.parquet", index=False)
        log.warning("no news ingested")

    # -- prices ---------------------------------------------------------
    bars_h, bars_d = download_prices(cfg)
    if bars_h.empty:
        log.error("no hourly price data - cannot build features")
    else:
        bars_h.to_parquet(P / "bars_hourly.parquet", index=False)
        bars_d.to_parquet(P / "bars_daily.parquet", index=False)
        log.info("saved %d hourly and %d daily bars", len(bars_h), len(bars_d))


# ---------------------------------------------------------------------------
# Stage 2 - sentiment
# ---------------------------------------------------------------------------
def stage_sentiment(cfg) -> None:
    from src.features.build import score_news
    from src.sentiment.aggregate import direction_from_score, post_weight, weighted_sentiment
    from src.sentiment.position import extract_position
    from src.sentiment.scorer import resolve_backend, score_many

    log.info("=== STAGE 2/5: sentiment scoring ===")
    backend = resolve_backend(cfg.sentiment_cfg.get("backend", "lexicon"))
    log.info("sentiment backend: %s", backend)

    posts = pd.read_parquet(P / "posts.parquet")
    posts["sentiment"] = score_many(posts["text"].tolist(), backend)
    posts["position"] = [extract_position(t) for t in posts["text"]]
    posts["weight"] = [
        post_weight(row, cfg) for _, row in posts.iterrows()
    ] if not posts.empty else []
    posts.to_parquet(P / "posts_scored.parquet", index=False)

    # Per-ticker summary used by the signal cards.
    summary = []
    for ticker, g in posts.groupby("ticker"):
        score = weighted_sentiment(g["sentiment"], g["weight"])
        summary.append({
            "ticker": ticker,
            "mentions": int(len(g)),
            "weighted_sentiment": round(score, 4),
            "direction": direction_from_score(score, cfg),
            "mean_sentiment": round(float(g["sentiment"].mean()), 4),
        })
    pd.DataFrame(summary).to_csv(P / "ticker_sentiment_summary.csv", index=False)
    log.info("scored %d posts across %d tickers", len(posts), posts["ticker"].nunique())

    news = pd.read_parquet(P / "news.parquet")
    news = score_news(news, backend)
    news.to_parquet(P / "news_scored.parquet", index=False)
    log.info("scored %d news articles", len(news))


# ---------------------------------------------------------------------------
# Stage 3 - features
# ---------------------------------------------------------------------------
def stage_features(cfg) -> None:
    from src.features.align import assert_no_lookahead, assign_posts_to_bars
    from src.features.build import build_feature_table
    from src.sentiment.aggregate import aggregate_posts

    log.info("=== STAGE 3/5: alignment + features ===")
    posts = pd.read_parquet(P / "posts_scored.parquet")
    bars = pd.read_parquet(P / "bars_hourly.parquet")
    news = pd.read_parquet(P / "news_scored.parquet")

    aligned_frames = []
    for ticker, p in posts.groupby("ticker"):
        b = bars[bars["ticker"] == ticker]
        if b.empty:
            log.warning("%s: no price bars - dropping its posts", ticker)
            continue
        a = assign_posts_to_bars(p, b)
        assert_no_lookahead(a)                 # hard guarantee, raises if violated
        aligned_frames.append(a)

    aligned = pd.concat(aligned_frames, ignore_index=True) if aligned_frames else posts.iloc[0:0]
    aligned.to_parquet(P / "posts_aligned.parquet", index=False)
    log.info("aligned %d posts to bars (%d dropped as untradeable/after last bar)",
             len(aligned), len(posts) - len(aligned))

    agg = aggregate_posts(aligned, cfg)
    agg.to_parquet(P / "sentiment_bars.parquet", index=False)

    table = build_feature_table(bars, aligned, news, cfg)
    table.to_parquet(P / "features.parquet", index=False)
    log.info("feature table rows=%d", len(table))


# ---------------------------------------------------------------------------
# Stage 4 - model
# ---------------------------------------------------------------------------
def stage_model(cfg) -> None:
    from src.model.train import next_bar_forecast, run_validation

    log.info("=== STAGE 4/5: walk-forward validation ===")
    table = pd.read_parquet(P / "features.parquet")
    from src.model.train import metrics_by_ticker

    predictions, metrics = run_validation(table, cfg)
    if not predictions.empty:
        predictions.to_csv(P / "predictions.csv", index=False)
        metrics.to_csv(P / "model_metrics.csv", index=False)
        # Pooled metrics mix a 195,000 KRW stock with a 130 HKD stock, so the
        # per-ticker breakdown is what the report shows alongside them.
        metrics_by_ticker(predictions).to_csv(P / "model_metrics_by_ticker.csv", index=False)
        log.info("wrote %d out-of-sample predictions", len(predictions))
    else:
        log.error("no predictions produced (insufficient bars)")

    forecast = next_bar_forecast(table, cfg)
    if not forecast.empty:
        forecast.to_csv(P / "next_bar_forecast.csv", index=False)
        log.info("wrote live n+1 forecast for %d tickers", len(forecast))


# ---------------------------------------------------------------------------
# Stage 5 - report
# ---------------------------------------------------------------------------
def stage_report(cfg) -> None:
    from src.report.build_report import build_all_reports

    log.info("=== STAGE 5/5: signal cards + HTML report ===")
    paths = build_all_reports(cfg)
    for p in paths:
        log.info("report: %s", p)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CWT sentiment -> n+1 price pipeline")
    parser.add_argument("--exchange", default="all",
                        help="HKEX, KRX or all (default: all)")
    parser.add_argument("--stages", default="all",
                        help=f"comma-separated subset of {STAGES} (default: all)")
    args = parser.parse_args(argv)

    load_dotenv()
    cfg = load_config()

    exchange_ids = ([ex.id for ex in cfg.exchanges] if args.exchange.lower() == "all"
                    else [args.exchange])
    requested = STAGES if args.stages == "all" else [s.strip() for s in args.stages.split(",")]
    unknown = [s for s in requested if s not in STAGES]
    if unknown:
        log.error("unknown stages: %s", unknown)
        return 2

    log.info("start: exchange=%s stages=%s", exchange_ids, requested)
    failures: list[str] = []
    for stage in requested:
        try:
            if stage == "ingest":
                stage_ingest(cfg, exchange_ids)
            elif stage == "sentiment":
                stage_sentiment(cfg)
            elif stage == "features":
                stage_features(cfg)
            elif stage == "model":
                stage_model(cfg)
            elif stage == "report":
                stage_report(cfg)
        except Exception as exc:
            # A failing stage is reported, not hidden; later stages may still work.
            log.error("stage '%s' failed: %s", stage, exc)
            log.debug(traceback.format_exc())
            failures.append(stage)

    if failures:
        log.error("finished with failures in: %s", ", ".join(failures))
        return 1
    log.info("pipeline complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
