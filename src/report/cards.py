"""Build the per-ticker "signal card" required by the brief.

Each card is a small, human-readable summary of one asset:

    ticker, asset name, current price, 24h / 10-day change, sentiment score,
    direction, confidence, mentions per source, dominant retail position,
    support / resistance, the top news headline + one-line summary and a
    divergence flag.

Everything here is computed from the stored artefacts, so the cards can be
rebuilt without re-scraping.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from src.config import DATA_PROCESSED, Exchange, Ticker, Config
from src.features.levels import support_resistance
from src.logutil import get_logger
from src.sentiment.aggregate import direction_from_score, post_weight, weighted_sentiment
from src.sentiment.position import summarise_positions

log = get_logger("cards")


def _safe_float(value, default: float = 0.0) -> float:
    try:
        if value is None or pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _price_context(bars_h: pd.DataFrame, bars_d: pd.DataFrame, ticker: str) -> dict:
    """Current price plus 24h and 10-day percentage changes."""
    h = bars_h[bars_h["ticker"] == ticker].sort_values("bar_start_utc")
    d = bars_d[bars_d["ticker"] == ticker].sort_values("bar_start_utc")
    if h.empty:
        return {"current_price": None, "change_24h": None, "change_10d": None,
                "last_bar_end_utc": None}

    current = float(h["close"].iloc[-1])
    change_24h = change_10d = None
    if len(d) >= 2:
        change_24h = (float(d["close"].iloc[-1]) / float(d["close"].iloc[-2]) - 1.0)
    if len(d) >= 11:
        change_10d = (float(d["close"].iloc[-1]) / float(d["close"].iloc[-11]) - 1.0)
    return {
        "current_price": round(current, 3),
        "change_24h": None if change_24h is None else round(change_24h * 100, 2),
        "change_10d": None if change_10d is None else round(change_10d * 100, 2),
        "last_bar_end_utc": str(h["bar_end_utc"].iloc[-1]),
    }


def _confidence(posts: pd.DataFrame, cfg: Config) -> tuple[int, dict]:
    """Blend mention volume, post agreement and cross-source agreement.

    A high score needs all three: enough posts, posts that agree with each
    other, and the two sources telling the same story. That is deliberately
    conservative - two noisy mentions should not look confident.
    """
    n = len(posts)
    volume = min(1.0, n / 20.0)                       # 20+ posts -> full marks
    dispersion = _safe_float(posts["sentiment"].std(), 0.0) if n > 1 else 1.0
    agreement = max(0.0, 1.0 - min(1.0, dispersion))  # std of 1.0 -> no agreement

    per_source = posts.groupby("source").apply(
        lambda g: weighted_sentiment(g["sentiment"], g["weight"]), include_groups=False)
    if len(per_source) >= 2:
        spread = float(per_source.max() - per_source.min())
        source_agreement = max(0.0, 1.0 - min(1.0, spread))
    else:
        source_agreement = 0.4                        # single source: less certain

    score = 0.45 * volume + 0.30 * agreement + 0.25 * source_agreement
    detail = {"volume": round(volume, 2), "agreement": round(agreement, 2),
              "source_agreement": round(source_agreement, 2)}
    return int(round(score * 100)), detail


def divergence_flag(change_24h: float | None, social_score: float, news_score: float) -> str:
    """Flag the two mismatches the brief asks for."""
    flags: list[str] = []
    if change_24h is not None:
        price_up = change_24h > 0.3
        price_down = change_24h < -0.3
        if price_up and social_score < -0.1:
            flags.append("price up but social sentiment negative")
        if price_down and social_score > 0.1:
            flags.append("price down but social sentiment positive")
    if social_score * news_score < 0 and abs(social_score) > 0.1 and abs(news_score) > 0.1:
        flags.append("social and news sentiment disagree")
    return "; ".join(flags) if flags else "none"


def build_cards(cfg: Config) -> list[dict]:
    """Compute one signal card per ticker and save ``signal_cards.json``."""
    posts = pd.read_parquet(DATA_PROCESSED / "posts_scored.parquet")
    news = pd.read_parquet(DATA_PROCESSED / "news_scored.parquet")
    bars_h = pd.read_parquet(DATA_PROCESSED / "bars_hourly.parquet")
    bars_d = pd.read_parquet(DATA_PROCESSED / "bars_daily.parquet")

    forecast_path = DATA_PROCESSED / "next_bar_forecast.csv"
    forecast = pd.read_csv(forecast_path) if forecast_path.exists() else pd.DataFrame()

    cards: list[dict] = []
    for exchange in cfg.exchanges:
        for ticker in exchange.tickers:
            tp = posts[posts["ticker"] == ticker.ticker]
            tn = news[news["ticker"] == ticker.ticker]

            score = weighted_sentiment(tp["sentiment"], tp["weight"]) if len(tp) else 0.0
            news_score = float(tn["sentiment"].mean()) if len(tn) else 0.0
            price = _price_context(bars_h, bars_d, ticker.ticker)

            src_counts = tp.groupby("source").size().to_dict() if len(tp) else {}
            positions = summarise_positions(tp["text"].tolist()) if len(tp) else {
                "position": "none", "long": 0, "short": 0, "none": 0, "stated_total": 0}

            levels = {"support": [], "resistance": [], "method": "insufficient price data"}
            if price["current_price"] is not None:
                levels = support_resistance(
                    bars_h[bars_h["ticker"] == ticker.ticker],
                    bars_d[bars_d["ticker"] == ticker.ticker],
                    price["current_price"],
                )

            top_news = None
            if len(tn):
                tn_sorted = tn.assign(
                    published_at=pd.to_datetime(tn["published_at"], utc=True, errors="coerce")
                ).sort_values("published_at", ascending=False)
                row = tn_sorted.iloc[0]
                top_news = {
                    "title": row.get("title"),
                    "url": row.get("url"),
                    "published_at": str(row.get("published_at")),
                    "summary": (row.get("summary") or row.get("snippet") or "")[:300],
                    "source": row.get("source"),
                }

            conf, conf_detail = _confidence(tp, cfg) if len(tp) else (0, {})

            n_forecast = {}
            if not forecast.empty and "ticker" in forecast:
                frow = forecast[forecast["ticker"] == ticker.ticker]
                if not frow.empty:
                    n_forecast = frow.iloc[0].to_dict()
                    n_forecast = {k: (None if pd.isna(v) else v) for k, v in n_forecast.items()}

            cards.append({
                "exchange": exchange.id,
                "exchange_name": exchange.name,
                "currency": exchange.currency,
                "ticker": ticker.ticker,
                "code": ticker.code,
                "name": ticker.name,
                "name_local": ticker.name_local,
                **price,
                "sentiment": round(float(score), 4),
                "mean_sentiment": round(float(tp["sentiment"].mean()), 4) if len(tp) else 0.0,
                "news_sentiment": round(news_score, 4),
                "direction": direction_from_score(score, cfg),
                "confidence": conf,
                "confidence_detail": conf_detail,
                "mentions": int(len(tp)),
                "mentions_by_source": {k: int(v) for k, v in src_counts.items()},
                "position": positions["position"],
                "position_counts": {"long": positions["long"], "short": positions["short"],
                                    "none": positions["none"]},
                "support": levels.get("support", []),
                "resistance": levels.get("resistance", []),
                "levels_method": levels.get("method"),
                "dist_support_pct": levels.get("dist_support_pct"),
                "dist_resistance_pct": levels.get("dist_resistance_pct"),
                "top_news": top_news,
                "news_count": int(len(tn)),
                "divergence": divergence_flag(price["change_24h"], score, news_score),
                "forecast_n1": {
                    "ridge_pred_close": n_forecast.get("ridge_pred_close"),
                    "gbm_pred_close": n_forecast.get("gbm_pred_close"),
                    "ridge_pred_ret_pct": (None if n_forecast.get("ridge_pred_ret") is None
                                           else round(float(n_forecast["ridge_pred_ret"]) * 100, 3)),
                    "gbm_pred_ret_pct": (None if n_forecast.get("gbm_pred_ret") is None
                                         else round(float(n_forecast["gbm_pred_ret"]) * 100, 3)),
                },
            })

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "definition_of_n_plus_1": (
            "n+1 = the next hourly bar of the exchange's trading session after the last "
            "bar in the data (e.g. the 11:00-12:00 HKT bar after the 10:00-11:00 bar)."
        ),
        "cards": cards,
    }
    path = DATA_PROCESSED / "signal_cards.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("signal cards written: %s (%d tickers)", path, len(cards))
    return cards
