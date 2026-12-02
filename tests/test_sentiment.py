"""Tests for sentiment scoring, aggregation and position extraction."""
from __future__ import annotations

import pandas as pd

from src.config import load_config
from src.sentiment.aggregate import (aggregate_posts, direction_from_score,
                                     post_weight, weighted_sentiment)
from src.sentiment.lexicon import BULLISH, BEARISH
from src.sentiment.position import extract_position, summarise_positions
from src.sentiment.scorer import score_lexicon


def test_bullish_and_bearish_text_have_the_right_sign():
    assert score_lexicon("騰訊業績好勁，準備爆升，買入") > 0.1
    assert score_lexicon("阿里巴巴跌穿支持位，沽空") < -0.1
    assert score_lexicon("삼성전자 실적 개선, 목표가 상향") > 0.1
    assert score_lexicon("SK하이닉스 급락, 손절한다") < -0.1
    assert score_lexicon("Tencent shares rally after upgrade") > 0.1
    assert score_lexicon("Tencent falls after downgrade") < -0.1


def test_neutral_text_scores_zero():
    assert score_lexicon("今日天氣唔錯") == 0.0
    assert score_lexicon("") == 0.0


def test_negation_flips_the_sign():
    positive = score_lexicon("買入")
    negated = score_lexicon("唔買入")
    assert positive > 0 > negated


def test_score_is_bounded():
    text = " ".join(["爆升"] * 50)
    assert -1.0 <= score_lexicon(text) <= 1.0


def test_every_lexicon_entry_is_a_number():
    for table in (BULLISH, BEARISH):
        for lang, entries in table.items():
            assert entries, lang
            assert all(isinstance(v, float) for v in entries.values())


def test_engagement_weight_is_log_scaled_and_capped():
    cfg = load_config()
    quiet = {"likes": 0, "reposts_or_replies": 0, "views": 0, "author_followers": 0}
    loud = {"likes": 1_000_000, "reposts_or_replies": 100_000,
            "views": 50_000_000, "author_followers": 10_000_000}
    w_quiet, w_loud = post_weight(quiet, cfg), post_weight(loud, cfg)
    assert 1.0 <= w_quiet < w_loud
    assert w_loud <= float(cfg.sentiment_cfg["max_weight"])


def test_weighted_sentiment_favours_heavier_posts():
    scores = pd.Series([1.0, -1.0])
    weights = pd.Series([10.0, 1.0])
    assert weighted_sentiment(scores, weights) > 0.5


def test_direction_thresholds():
    cfg = load_config()
    assert direction_from_score(0.5, cfg) == "bullish"
    assert direction_from_score(-0.5, cfg) == "bearish"
    assert direction_from_score(0.0, cfg) == "neutral"


def test_aggregate_produces_one_row_per_bar():
    cfg = load_config()
    bar = pd.Timestamp("2026-12-01 02:00", tz="UTC")
    posts = pd.DataFrame([
        {"ticker": "0700.HK", "bar_start_utc": bar, "source": "lihkg", "post_id": "1",
         "sentiment": 0.6, "likes": 5, "reposts_or_replies": 1, "views": None,
         "author_followers": 10},
        {"ticker": "0700.HK", "bar_start_utc": bar, "source": "telegram", "post_id": "2",
         "sentiment": -0.2, "likes": 1, "reposts_or_replies": 0, "views": 100,
         "author_followers": 9000},
    ])
    out = aggregate_posts(posts, cfg)
    assert len(out) == 1
    row = out.iloc[0]
    assert row["mentions"] == 2
    assert -0.2 < row["weighted_sentiment"] < 0.6
    assert row["bull_ratio"] == 0.5
    assert row["mentions_lihkg"] == 1 and row["mentions_telegram"] == 1


def test_position_extraction():
    assert extract_position("我買入咗騰訊") == "long"
    assert extract_position("沽空美團") == "short"
    assert extract_position("삼성전자 매수했어") == "long"
    assert extract_position("오늘 날씨") == "none"
    summary = summarise_positions(["買入", "買入", "買入", "沽空"])
    assert summary["position"] == "net long"
    assert summary["long"] == 3 and summary["short"] == 1
