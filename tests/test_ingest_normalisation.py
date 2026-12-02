"""Ingestion-normalisation tests that run without spending Apify credits.

The scraper code is exercised through a fake Apify client, so the mapping from
actor fields to our one schema is tested offline.
"""
from __future__ import annotations

import pandas as pd

from src.config import load_config
from src.ingest.social import (COLUMNS, dedupe, fetch_lihkg, fetch_naver,
                               matches_ticker)


class FakeClient:
    """Minimal stand-in for ApifyClient returning canned actor rows."""

    def __init__(self, responses: dict[str, list[dict]]):
        self.responses = responses
        self.calls: list[dict] = []

    def run_actor(self, actor_id, run_input, **kwargs):
        self.calls.append({"actor_id": actor_id, "input": run_input})
        if "lihkg" in actor_id:
            return (self.responses["lihkg_thread"] if run_input.get("mode") == "thread"
                    else self.responses["lihkg_list"])
        return self.responses.get("naver", [])


def _lihkg_listing() -> list[dict]:
    return [
        {"thread_id": "1", "title": "騰訊 0700 業績討論", "category": "財經台",
         "created_at": "2026-12-01T02:00:00.000Z", "reply_count": 3,
         "like_count": 5, "thread_url": "https://lihkg.com/thread/1"},
        {"thread_id": "2", "title": "今日午餐食咩好", "category": "財經台",
         "created_at": "2026-12-01T03:00:00.000Z", "reply_count": 1,
         "like_count": 0, "thread_url": "https://lihkg.com/thread/2"},
    ]


def _lihkg_threads() -> list[dict]:
    """One thread row plus one reply that never names the ticker itself."""
    return [
        {"thread_id": "1", "title": "騰訊 0700 業績討論",
         "content": "騰訊今次業績好勁，我買入咗", "own_text": "騰訊今次業績好勁，我買入咗",
         "author": "abc", "reply_count": 3, "like_count": 5,
         "created_at": "2026-12-01T02:00:00.000Z",
         "thread_url": "https://lihkg.com/thread/1"},
        {"thread_id": "1", "reply_id": "99", "title": None,
         "content": "同意，等佢爆升", "own_text": "同意，等佢爆升",
         "author": "def", "like_count": 2, "created_at": "2026-12-01T02:30:00.000Z",
         "thread_url": "https://lihkg.com/thread/1"},
        {"thread_id": "2", "title": "今日午餐食咩好", "content": "食麵",
         "own_text": "食咁麵", "author": "ghi", "reply_count": 1, "like_count": 0,
         "created_at": "2026-12-01T03:00:00.000Z",
         "thread_url": "https://lihkg.com/thread/2"},
    ]


def _naver_rows() -> list[dict]:
    return [
        {"stockCode": "005930", "stockName": "삼성전자", "postId": "1",
         "title": "삼성전자 좋다", "text": "매수한다", "writtenAt": "2026-12-01T10:00:00+09:00",
         "author": "user1", "authorProfileId": "p1", "likes": 3, "views": 10,
         "url": "https://naver.com/1"},
        # Belongs to another ticker: must be filtered out of a 005930 run.
        {"stockCode": "000660", "stockName": "SK하이닉스", "postId": "2",
         "title": "하이닉스", "text": "숏", "writtenAt": "2026-12-01T11:00:00+09:00",
         "author": "user2", "authorProfileId": "p2", "likes": 1, "views": 5,
         "url": "https://naver.com/2"},
    ]


def test_lihkg_reply_inherits_its_thread_ticker():
    cfg = load_config()
    exchange = cfg.exchange("HKEX")
    tencent = next(t for t in exchange.tickers if t.ticker == "0700.HK")
    single = type(exchange)(id="HKEX", name=exchange.name, city=exchange.city,
                            timezone=exchange.timezone, currency=exchange.currency,
                            sources=["lihkg"], tickers=[tencent])

    client = FakeClient({"lihkg_list": _lihkg_listing(), "lihkg_thread": _lihkg_threads()})
    rows = fetch_lihkg(client, single, cfg, since=pd.Timestamp("2026-11-22").date())

    # Thread body + its reply, both attributed to Tencent. The lunch thread is out.
    assert len(rows) == 2
    assert {r["ticker"] for r in rows} == {"0700.HK"}
    assert set(COLUMNS) == set(rows[0].keys())
    # Timestamps are normalised to UTC regardless of source offset.
    assert all(r["timestamp_utc"].endswith("+00:00") for r in rows)


def test_lihkg_only_fetches_equity_related_threads():
    cfg = load_config()
    exchange = cfg.exchange("HKEX")
    client = FakeClient({"lihkg_list": _lihkg_listing(), "lihkg_thread": _lihkg_threads()})
    fetch_lihkg(client, exchange, cfg, since=pd.Timestamp("2026-11-22").date())
    thread_call = [c for c in client.calls if c["input"].get("mode") == "thread"][0]
    assert thread_call["input"]["threadIds"] == ["1"]      # only the Tencent thread


def test_naver_filters_other_tickers_and_keeps_kst_order():
    cfg = load_config()
    exchange = cfg.exchange("KRX")
    client = FakeClient({"naver": _naver_rows()})
    rows = fetch_naver(client, exchange, cfg, since=pd.Timestamp("2026-11-22").date())

    # One run per stock, and only that stock's rows are kept.
    assert len(client.calls) == len(exchange.tickers)
    samsung = [r for r in rows if r["ticker"] == "005930.KS"]
    assert len(samsung) == 1
    assert samsung[0]["text"].startswith("삼성전자 좋다")
    # 10:00 KST is 01:00 UTC.
    assert samsung[0]["timestamp_utc"] == "2026-12-01T01:00:00+00:00"


def test_missing_fields_stay_null_instead_of_being_invented():
    cfg = load_config()
    exchange = cfg.exchange("KRX")
    client = FakeClient({"naver": _naver_rows()})
    rows = fetch_naver(client, exchange, cfg, since=pd.Timestamp("2026-11-22").date())
    samsung = rows[0]
    assert samsung["author_followers"] is None          # Naver exposes none
    assert samsung["reposts_or_replies"] is None


def test_matches_ticker_handles_codes_cashtags_and_names():
    cfg = load_config()
    tencent = next(t for t in cfg.exchange("HKEX").tickers if t.code == "0700")
    assert matches_ticker("0700 業績", tencent)
    assert matches_ticker("$0700 calls", tencent)
    assert matches_ticker("騰訊今日", tencent)
    # A longer number must not match the code 0700.
    assert not matches_ticker("成交額 107000 元", tencent)


def test_dedupe_drops_repeats_and_rows_without_timestamp():
    rows = [
        {"source": "lihkg", "post_id": "1", "ticker": "0700.HK",
         "timestamp_utc": "2026-12-01T02:00:00+00:00", "text": "a"},
        {"source": "lihkg", "post_id": "1", "ticker": "0700.HK",
         "timestamp_utc": "2026-12-01T02:00:00+00:00", "text": "a"},
        {"source": "lihkg", "post_id": "2", "ticker": "0700.HK",
         "timestamp_utc": None, "text": "b"},
    ]
    assert len(dedupe(rows)) == 1
