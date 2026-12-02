"""Social-post ingestion from Apify actors, normalised into one schema.

Sources implemented (all from the assignment's allowed list):

* ``lihkg``    - LIHKG 財經台 thread listings + thread bodies/replies
* ``naver``    - Naver Finance 종목토론실 (stock discussion board)
* ``telegram`` - public Telegram channel posts found by keyword

Every source is mapped to the same columns so downstream code never needs to
know which site a post came from. Fields a source does not expose (e.g. views
on LIHKG, followers on Naver) are stored as ``None``, never invented.

Output columns (the "one schema" required by the brief):
    exchange, ticker, source, post_id, timestamp_utc, text, language,
    likes, reposts_or_replies, views, author_id, author_followers, url
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone
from typing import Any, Iterable

from src.config import Config, Exchange, Ticker
from src.ingest.apify_client import ApifyClient
from src.logutil import get_logger

log = get_logger("social")

COLUMNS = [
    "exchange", "ticker", "source", "post_id", "timestamp_utc", "text", "language",
    "likes", "reposts_or_replies", "views", "author_id", "author_followers", "url",
]

# LIHKG category 15 is 財經台 (finance) - where HK stock threads are posted.
LIHKG_FINANCE_CATEGORY = "15"
# Most HK stock chatter happens inside generic finance threads, so before paying
# for a thread body we keep anything that looks equity-related at all.
STOCK_HINT = re.compile(
    r"港股|恒指|恒生|牛熊|期指|IPO|新股|股票|財經|美股|A股|業績|財報|撈底|止蝕|"
    r"目標價|反彈|跌市|升市|大市|call|put|long|short|騰訊|阿里|美團|友邦|滙豐|匯豐",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def detect_language(text: str) -> str:
    """Very small heuristic language tag: ko / zh / en.

    We only need this to route posts to the right lexicon, so a character-range
    test is enough (and avoids another model download).
    """
    if re.search(r"[\uac00-\ud7a3]", text):
        return "ko"
    if re.search(r"[\u4e00-\u9fff]", text):
        return "zh"
    return "en"


def matches_ticker(text: str, ticker: Ticker) -> bool:
    """True when ``text`` mentions the ticker by code, cashtag or name."""
    if not text:
        return False
    haystack = text.lower()
    for term in ticker.all_terms:
        term_l = term.lower()
        if not term_l:
            continue
        # Short numeric codes (0700, 9988) must not match inside longer numbers.
        if term_l.isdigit():
            if re.search(rf"(?<!\d){re.escape(term_l)}(?!\d)", haystack):
                return True
        elif term_l in haystack:
            return True
    return False


def _iso_utc(value: Any) -> str | None:
    """Parse a timestamp with an offset and return it as ISO-8601 UTC.

    Sources give us ``+08:00`` (LIHKG uses Z), ``+09:00`` (Naver, KST) and
    ``+00:00`` (Telegram). Anything unparseable becomes ``None`` rather than a
    guessed time - a wrong timestamp would silently poison the price alignment.
    """
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:                       # treat naive as UTC, but warn
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _record(exchange: Exchange, ticker: Ticker, source: str, post_id: Any,
            timestamp: Any, text: str, likes: Any, replies: Any, views: Any,
            author_id: Any, followers: Any, url: str) -> dict:
    return {
        "exchange": exchange.id,
        "ticker": ticker.ticker,
        "source": source,
        "post_id": str(post_id) if post_id is not None else None,
        "timestamp_utc": _iso_utc(timestamp),
        "text": (text or "").strip(),
        "language": detect_language(text or ""),
        "likes": _int_or_none(likes),
        "reposts_or_replies": _int_or_none(replies),
        "views": _int_or_none(views),
        "author_id": str(author_id) if author_id is not None else None,
        "author_followers": _int_or_none(followers),
        "url": url,
    }


# ---------------------------------------------------------------------------
# LIHKG
# ---------------------------------------------------------------------------
def fetch_lihkg(client: ApifyClient, exchange: Exchange, cfg: Config,
                since: date) -> list[dict]:
    """Scrape LIHKG 財經台 threads from the window, keep those about our tickers.

    The actor's paid full-text search is unreliable on the free plan, so we take
    the finance-category listing (cheap, one event per thread) and filter titles
    locally, then fetch bodies + replies only for matched threads.
    """
    actor = cfg.actor_cfg("lihkg")
    actor_id = actor.get("actor_id")
    listing = client.run_actor(
        actor_id,
        {
            "mode": "thread-list",
            "catIds": [LIHKG_FINANCE_CATEGORY],
            "maxItems": int(actor.get("max_items_per_keyword", 25)) * 10,
            "dateFrom": f"{cfg.lookback_days}d",
        },
        estimate_usd=0.60,
    )
    if not listing:
        log.warning("LIHKG returned no listing rows - source unavailable today")
        return []

    # Candidates: titles that name one of our tickers, plus titles that look
    # like equity discussion at all (the body often names the stock later).
    candidates: list[str] = []
    for row in listing:
        title = row.get("title") or ""
        if any(matches_ticker(title, t) for t in exchange.tickers) or STOCK_HINT.search(title):
            candidates.append(str(row.get("thread_id")))

    max_threads = 50
    thread_ids = candidates[:max_threads]
    log.info("LIHKG: %d/%d finance threads are equity-related, fetching %d bodies",
             len(candidates), len(listing), len(thread_ids))
    if not thread_ids:
        return []

    rows = client.run_actor(
        actor_id,
        {"mode": "thread", "threadIds": thread_ids, "maxReplies": 20},
        estimate_usd=0.40,
    )

    # Replies are short and often omit the ticker, so a thread's ticker context
    # is inherited by every reply inside it. Matching is done per thread first.
    thread_tickers: dict[str, list[Ticker]] = {}
    for row in rows:
        if row.get("reply_id") is not None:
            continue
        thread_id = str(row.get("thread_id"))
        full_text = f"{row.get('title') or ''} {row.get('own_text') or row.get('content') or ''}"
        found = [t for t in exchange.tickers if matches_ticker(full_text, t)]
        if found:
            thread_tickers[thread_id] = found

    records: list[dict] = []
    for row in rows:
        thread_id = str(row.get("thread_id"))
        text = row.get("own_text") or row.get("content") or ""
        title = row.get("title") or ""
        full_text = f"{title} {text}".strip()
        is_reply = row.get("reply_id") is not None

        # A reply that names its own ticker wins; otherwise it inherits the
        # tickers of the thread it belongs to.
        tickers = [t for t in exchange.tickers if matches_ticker(text, t)]
        if not tickers:
            tickers = thread_tickers.get(thread_id, [])
        if not tickers:
            continue
        text = text if is_reply else full_text
        for ticker in tickers:
            records.append(_record(
                exchange, ticker, "lihkg",
                post_id=row.get("reply_id") or row.get("thread_id"),
                timestamp=row.get("created_at"),
                text=text,
                likes=row.get("like_count"),
                replies=None if is_reply else row.get("reply_count"),
                views=None,                      # LIHKG has no public view count
                author_id=row.get("author"),
                followers=None,                  # LIHKG exposes no follower count
                url=row.get("thread_url") or "",
            ))
    log.info("LIHKG: %d normalised posts", len(records))
    return records


# ---------------------------------------------------------------------------
# Naver Finance discussion board
# ---------------------------------------------------------------------------
def fetch_naver(client: ApifyClient, exchange: Exchange, cfg: Config,
                since: date) -> list[dict]:
    """Scrape Naver 종목토론실, one actor run per stock.

    One run for all five stocks was tried first, but a busy board (Samsung) used
    up the run's time budget and the other four returned nothing. Running per
    stock keeps each board independent and a failure isolated.
    """
    actor = cfg.actor_cfg("naver")
    records: list[dict] = []

    for ticker in exchange.tickers:
        rows = client.run_actor(
            actor.get("actor_id"),
            {
                "stocks": [ticker.code],
                "dateFrom": since.isoformat(),
                "maxResults": int(actor.get("max_results_per_stock", 120)),
            },
            estimate_usd=0.02,
        )
        kept = 0
        for row in rows:
            code = str(row.get("stockCode") or "").zfill(6)
            if code != ticker.code:
                continue                         # ignore other tickers
            title = (row.get("title") or "").strip()
            body = (row.get("text") or "").strip()
            text = f"{title} {body}".strip() if title and title not in body else body
            records.append(_record(
                exchange, ticker, "naver",
                post_id=row.get("postId"),
                timestamp=row.get("writtenAt"),
                text=text,
                likes=row.get("likes"),
                replies=None,                    # board has no reply count
                views=row.get("views"),
                author_id=row.get("authorProfileId") or row.get("author"),
                followers=None,                  # not exposed
                url=row.get("url") or "",
            ))
            kept += 1
        log.info("Naver %s: %d posts", ticker.code, kept)

    log.info("Naver: %d normalised posts", len(records))
    return records


# ---------------------------------------------------------------------------
# Telegram (public channels, keyword search)
# ---------------------------------------------------------------------------
def fetch_telegram(client: ApifyClient, exchange: Exchange, cfg: Config,
                   since: date) -> list[dict]:
    """Keyword-search public Telegram channels for each ticker's local name."""
    actor = cfg.actor_cfg("telegram")
    # One search keyword per ticker: the local-language company name gives the
    # cleanest recall (a bare "0700" matches light-rail timetables).
    keywords = [t.name_local for t in exchange.tickers]
    country = "hk" if exchange.id.upper() == "HKEX" else "kr"
    language = "zh" if exchange.id.upper() == "HKEX" else "ko"

    rows = client.run_actor(
        actor.get("actor_id"),
        {
            "mode": "keyword",
            "keywords": keywords,
            "maxResultsPerKeyword": int(actor.get("max_results_per_keyword", 30)),
            "countryCode": country,
            "languageCode": language,
            "afterDate": f"{cfg.lookback_days} days",
        },
        estimate_usd=0.30,
    )

    records: list[dict] = []
    for row in rows:
        text = (row.get("text") or "").strip()
        if not text:
            continue
        hit = [t for t in exchange.tickers if matches_ticker(text, t)]
        if not hit:
            continue
        channel = row.get("channel_info") or {}
        reactions = row.get("reactions") or {}
        reaction_total = sum(int(v) for v in reactions.values() if isinstance(v, (int, float))) \
            if isinstance(reactions, dict) else None
        for ticker in hit:
            records.append(_record(
                exchange, ticker, "telegram",
                post_id=row.get("id"),
                timestamp=row.get("date"),
                text=text,
                likes=reaction_total,
                replies=None,
                views=row.get("view_count"),
                author_id=row.get("source_id") or row.get("sender"),
                followers=channel.get("subscribers") if isinstance(channel, dict) else None,
                url=row.get("source_url") or "",
            ))
    log.info("Telegram: %d normalised posts (from %d raw items)", len(records), len(rows))
    return records


SOURCES = {
    "lihkg": fetch_lihkg,
    "naver": fetch_naver,
    "telegram": fetch_telegram,
}


def fetch_exchange(client: ApifyClient, exchange: Exchange, cfg: Config) -> list[dict]:
    """Run every configured source for one exchange, tolerating source failures."""
    since = (datetime.now(timezone.utc) - timedelta(days=cfg.lookback_days)).date()
    records: list[dict] = []
    for source in exchange.sources:
        fn = SOURCES.get(source)
        if fn is None:
            log.warning("%s: source '%s' has no implementation - skipping", exchange.id, source)
            continue
        try:
            records.extend(fn(client, exchange, cfg, since))
        except Exception as exc:                  # one bad source must not stop the run
            log.error("%s: source '%s' failed: %s", exchange.id, source, exc)
    return records


def dedupe(records: Iterable[dict]) -> list[dict]:
    """Drop duplicate (source, post_id, ticker) rows and rows without a timestamp."""
    seen: set[tuple] = set()
    out: list[dict] = []
    for rec in records:
        if not rec.get("timestamp_utc") or not rec.get("text"):
            continue
        key = (rec["source"], rec["post_id"], rec["ticker"], rec["timestamp_utc"])
        if key in seen:
            continue
        seen.add(key)
        out.append(rec)
    return out
