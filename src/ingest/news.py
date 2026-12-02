"""News ingestion through the Exa search API.

For each ticker we ask Exa for the most recent, most relevant news in the
observation window (``category=news`` + ``startPublishedDate``), and ask for a
short per-article summary so the report can show a one-line news summary.

API docs: https://docs.exa.ai/reference/search
"""
from __future__ import annotations

import os
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import requests

from src.config import Config, Exchange
from src.logutil import get_logger

log = get_logger("news")

EXA_URL = "https://api.exa.ai/search"
NEWS_COLUMNS = [
    "exchange", "ticker", "title", "url", "published_at", "source",
    "snippet", "summary", "sentiment_text",
]


def _domain(url: str) -> str:
    try:
        return url.split("/")[2].replace("www.", "")
    except Exception:
        return ""


def fetch_ticker_news(ticker, exchange: Exchange, cfg: Config, api_key: str,
                      start_date: str) -> list[dict]:
    """Return up to N news articles for one ticker (empty list on failure)."""
    news_cfg = cfg.news_cfg
    query = news_cfg.get("query_template", "{name} stock news").format(
        name=ticker.name, name_local=ticker.name_local, code=ticker.code)

    payload: dict[str, Any] = {
        "query": f"{query} {ticker.name_local}".strip(),
        "numResults": int(news_cfg.get("results_per_ticker", 6)),
        "type": "auto",
        "category": news_cfg.get("category", "news"),
        "startPublishedDate": start_date,
        "contents": {
            "text": {"maxCharacters": 1200},
            "summary": {
                "query": f"What is the key development for {ticker.name} and is it "
                         f"positive or negative for the share price? One sentence.",
            },
        },
    }

    for attempt in (1, 2):
        try:
            resp = requests.post(
                EXA_URL,
                headers={"x-api-key": api_key, "Content-Type": "application/json"},
                json=payload,
                timeout=60,
            )
            if resp.status_code == 429 and attempt == 1:
                log.warning("Exa rate limit for %s, retrying in 3s", ticker.ticker)
                time.sleep(3)
                continue
            resp.raise_for_status()
            data = resp.json()
            break
        except requests.RequestException as exc:
            log.warning("Exa failed for %s (attempt %d): %s", ticker.ticker, attempt, exc)
            if attempt == 2:
                return []
            time.sleep(2)
    else:                                             # pragma: no cover
        return []

    rows: list[dict] = []
    for res in data.get("results", []):
        text = (res.get("text") or "").strip()
        highlights = res.get("highlights") or []
        summary = (res.get("summary") or "").strip()
        snippet = (highlights[0] if highlights else text)[:400]
        published = res.get("publishedDate") or res.get("published_date")
        rows.append({
            "exchange": exchange.id,
            "ticker": ticker.ticker,
            "title": (res.get("title") or "").strip(),
            "url": res.get("url") or "",
            "published_at": published,
            "source": res.get("author") or _domain(res.get("url") or ""),
            "snippet": snippet,
            "summary": summary,
            # Text used for news sentiment: title + summary/snippet
            "sentiment_text": f"{res.get('title') or ''}. {summary or snippet}",
        })
    log.info("Exa: %d articles for %s", len(rows), ticker.ticker)
    return rows


def fetch_all_news(cfg: Config, api_key: str | None = None) -> list[dict]:
    """Fetch news for every ticker of every configured exchange."""
    api_key = api_key or os.getenv("EXA_API_KEY", "")
    if not api_key:
        log.error("EXA_API_KEY missing - skipping news ingestion")
        return []

    start = (datetime.now(timezone.utc) - timedelta(days=cfg.lookback_days)).isoformat(
        timespec="milliseconds").replace("+00:00", "Z")

    rows: list[dict] = []
    for exchange in cfg.exchanges:
        for ticker in exchange.tickers:
            rows.extend(fetch_ticker_news(ticker, exchange, cfg, api_key, start))
    log.info("Exa total: %d articles", len(rows))
    return rows
