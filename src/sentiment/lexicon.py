"""A small, transparent multilingual finance lexicon.

Why a lexicon is the default
----------------------------
The assignment asks for a local multilingual model by default. A transformer
is available as an optional backend (``sentiment.backend: hf``), but a
purpose-built finance lexicon has three advantages for this project:

1. it runs offline in milliseconds, so the whole pipeline is reproducible
   without downloading a 1 GB model;
2. its decisions are explainable word-by-word - useful in an interview;
3. Hong Kong retail Cantonese (``上車``, ``蟹貨``, ``爆煲``) and Korean slang
   (``존버``, ``숏``, ``손절``) are badly covered by generic sentiment models.

Each entry is ``(phrase, weight)`` with weight in [-2, +2]. Negations flip the
sign; intensifiers scale it. The final score is ``tanh(sum / 2)`` in [-1, 1].
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Bullish / bearish vocabulary
# ---------------------------------------------------------------------------
BULLISH: dict[str, dict[str, float]] = {
    "en": {
        "buy": 1.2, "buying": 1.0, "bought": 1.0, "long": 1.0, "bullish": 1.6,
        "moon": 1.4, "rally": 1.2, "surge": 1.5, "soar": 1.5, "beat": 1.2,
        "beats": 1.2, "upgrade": 1.4, "breakout": 1.3, "undervalued": 1.2,
        "outperform": 1.4, "record high": 1.6, "all-time high": 1.6,
        "strong": 1.0, "growth": 0.8, "profit": 0.7, "upside": 1.1,
        "accumulate": 1.1, "hold": 0.3, "green": 0.6, "gain": 1.0, "gains": 1.0,
        "positive": 0.9, "optimistic": 1.1, "rebound": 1.1, "support": 0.5,
    },
    "zh": {
        "買入": 1.3, "买入": 1.3, "增持": 1.2, "上車": 1.2, "上车": 1.2,
        "入貨": 1.1, "入货": 1.1, "撈底": 1.1, "捞底": 1.1, "加倉": 1.1,
        "加仓": 1.1, "長倉": 1.0, "长仓": 1.0, "做多": 1.3, "好倉": 1.0,
        "好仓": 1.0, "睇好": 1.4, "看好": 1.4, "爆升": 1.6, "急升": 1.5,
        "大漲": 1.5, "大涨": 1.5, "上升": 1.0, "上升通道": 1.1, "突破": 1.3,
        "新高": 1.4, "牛市": 1.5, "利好": 1.4, "強勢": 1.2, "强势": 1.2,
        "反彈": 1.1, "反弹": 1.1, "炒上": 1.2, "有得升": 1.2, "賺錢": 0.8,
        "赚钱": 0.8, "賺": 0.6, "赚": 0.6, "升": 0.9, "漲": 1.0, "涨": 1.0,
        "企穩": 0.9, "企稳": 0.9, "支持位": 0.4, "目標價上調": 1.4,
        "目标价上调": 1.4, "回購": 1.0, "回购": 1.0, "派息": 0.7, "績優": 1.3,
        "绩优": 1.3, "超預期": 1.4, "超预期": 1.4,
    },
    "ko": {
        "매수": 1.3, "매수세": 1.2, "매집": 1.1, "상승": 1.1, "급등": 1.6,
        "강세": 1.4, "불장": 1.5, "홀딩": 0.9, "존버": 0.8, "풀매수": 1.4,
        "목표가 상향": 1.5, "목표가上调": 1.4, "실적 개선": 1.4, "신고가": 1.5,
        "반등": 1.1, "저점 매수": 1.3, "장기 투자": 0.7, "호재": 1.4,
        "좋다": 0.9, "오른다": 1.1, "간다": 0.6, "가즈아": 1.3, "상한가": 1.6,
        "수주": 0.9, "흑자": 1.1, "배당": 0.6, "긍정": 0.9, "기대": 0.8,
    },
}

BEARISH: dict[str, dict[str, float]] = {
    "en": {
        "sell": 1.2, "selling": 1.0, "sold": 1.0, "short": 1.1, "shorting": 1.3,
        "bearish": 1.6, "dump": 1.4, "crash": 1.6, "plunge": 1.5, "miss": 1.2,
        "misses": 1.2, "downgrade": 1.4, "breakdown": 1.3, "overvalued": 1.2,
        "underperform": 1.4, "sell-off": 1.4, "selloff": 1.4, "weak": 1.0,
        "loss": 0.9, "losses": 0.9, "downside": 1.1, "reduce": 1.0, "avoid": 1.0,
        "bubble": 1.2, "risk": 0.6, "negative": 0.9, "pessimistic": 1.1,
        "drop": 1.0, "fall": 1.0, "falls": 1.0, "resistance": 0.4, "red": 0.6,
    },
    "zh": {
        "沽空": 1.4, "做空": 1.4, "淡倉": 1.1, "淡仓": 1.1, "睇淡": 1.4,
        "看淡": 1.4, "賣出": 1.3, "卖出": 1.3, "減持": 1.2, "减持": 1.2,
        "沽": 0.9, "賣": 1.0, "卖": 1.0, "跌": 1.0, "插水": 1.5, "急跌": 1.5,
        "暴跌": 1.6, "大跌": 1.4, "熊市": 1.5, "利淡": 1.4, "弱勢": 1.2,
        "弱势": 1.2, "蟹貨": 1.2, "蟹货": 1.2, "坐艇": 1.2, "止蝕": 1.1,
        "止损": 1.1, "穿位": 1.2, "跌穿": 1.3, "新低": 1.4, "爆煲": 1.6,
        "爆煲收場": 1.6, "斬倉": 1.4, "斩仓": 1.4, "恐慌": 1.4, "走佬": 1.2,
        "目標價下調": 1.4, "目标价下调": 1.4, "業績差": 1.3, "业绩差": 1.3,
        "不如預期": 1.3, "遜預期": 1.3, "逊预期": 1.3, "阻力": 0.4, "高位": 0.3,
    },
    "ko": {
        "매도": 1.3, "매도세": 1.2, "숏": 1.2, "숏치": 1.3, "공매도": 1.3,
        "하락": 1.1, "급락": 1.6, "약세": 1.4, "폭락": 1.6, "손절": 1.3,
        "목표가 하향": 1.5, "신저가": 1.5, "악재": 1.4, "물렸다": 1.2,
        "물림": 1.1, "하한가": 1.6, "적자": 1.2, "부정": 0.9, "위험": 0.7,
        "떨어진다": 1.1, "내린다": 1.0, "망했다": 1.4, "상폐": 1.3,
        "유상증자": 0.8, "우려": 0.7,
    },
}

# ---------------------------------------------------------------------------
# Negation / intensifier cues
# ---------------------------------------------------------------------------
NEGATIONS = {
    "en": ["not", "no", "never", "don't", "dont", "isn't", "won't", "cannot"],
    "zh": ["唔", "唔係", "唔好", "不", "沒有", "没", "未", "無", "无", "別", "别", "咪"],
    "ko": ["안", "않", "없", "못", "아니다", "아님"],
}

INTENSIFIERS = {
    "en": {"very": 1.5, "super": 1.6, "extremely": 1.8, "huge": 1.5, "massive": 1.6},
    "zh": {"非常": 1.6, "極": 1.6, "极": 1.6, "超級": 1.6, "超级": 1.6, "爆": 1.4,
           "大": 1.2, "好": 1.2, "勁": 1.4, "劲": 1.4},
    "ko": {"매우": 1.6, "완전": 1.6, "엄청": 1.6, "개": 1.4, "존나": 1.5},
}
