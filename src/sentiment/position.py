"""Retail position extraction ("long / short / none") from post text.

The brief asks for the position *as stated in posts*. This is a rule-based
reader over three languages; it is deliberately conservative - a post only
counts if it contains an explicit entry/exit verb, not just a general opinion.
An LLM backend can be swapped in later without changing the callers.
"""
from __future__ import annotations

import re

LONG_PATTERNS = [
    r"買入", r"买入", r"買咗", r"买咗", r"上車", r"上车", r"加倉", r"加仓",
    r"長倉", r"长仓", r"好倉", r"好仓", r"做多", r"撈底", r"捞底", r"持有",
    r"매수", r"매수했", r"존버", r"홀딩", r"풀매수", r"담았다",
    r"\blong\b", r"\bbought\b", r"\bbuying\b", r"\bholding\b", r"\bholder\b",
    r"\baccumulat",
]

SHORT_PATTERNS = [
    r"沽空", r"做空", r"淡倉", r"淡仓", r"賣出", r"卖出", r"減持", r"减持",
    r"清倉", r"清仓", r"止蝕", r"止损", r"走貨", r"走货",
    r"매도", r"매도했", r"숏", r"공매도", r"손절", r"팔았",
    r"\bshort\b", r"\bshorting\b", r"\bsold\b", r"\bsell\b", r"\bselling\b",
    r"\bexit",
]

_LONG_RE = re.compile("|".join(LONG_PATTERNS), re.IGNORECASE)
_SHORT_RE = re.compile("|".join(SHORT_PATTERNS), re.IGNORECASE)


def extract_position(text: str) -> str:
    """Return 'long', 'short' or 'none' for one post."""
    if not text:
        return "none"
    longs = len(_LONG_RE.findall(text))
    shorts = len(_SHORT_RE.findall(text))
    if longs > shorts:
        return "long"
    if shorts > longs:
        return "short"
    return "none"


def summarise_positions(texts: list[str]) -> dict:
    """Aggregate per-post positions into the ticker-level "dominant position".

    Returns e.g. ``{"position": "net long", "long": 12, "short": 4, "none": 30}``.
    "None" wins when there is no clear majority, because most posts are opinions
    rather than statements of an open position.
    """
    counts = {"long": 0, "short": 0, "none": 0}
    for text in texts:
        counts[extract_position(text)] += 1
    stated = counts["long"] + counts["short"]
    if stated == 0 or counts["long"] == counts["short"]:
        label = "none"
    elif counts["long"] > counts["short"] * 1.5:
        label = "net long"
    elif counts["short"] > counts["long"] * 1.5:
        label = "net short"
    else:
        label = "mixed"
    return {"position": label, "long": counts["long"], "short": counts["short"],
            "none": counts["none"], "stated_total": stated}
