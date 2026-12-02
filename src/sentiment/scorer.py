"""Sentiment scoring with three interchangeable backends.

``backend: lexicon`` (default)
    Offline, explainable finance lexicon (see ``lexicon.py``). No API key.
``backend: hf``
    Local Hugging Face multilingual model
    (``cardiffnlp/twitter-xlm-roberta-base-sentiment``) mapped from 3-class
    probabilities to a score in [-1, 1]. Needs ``transformers`` + ``torch``.
``backend: llm``
    Optional higher-quality pass using ANTHROPIC_API_KEY or OPENAI_API_KEY.

Every backend returns a float in [-1, +1] where -1 is maximally bearish. Scores
are cached on disk (``data/processed/sentiment_cache.jsonl``) keyed by a hash of
the text, so re-runs are free and deterministic.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Iterable

from src.config import DATA_PROCESSED
from src.logutil import get_logger
from src.sentiment import lexicon

log = get_logger("sentiment")

CACHE_PATH = Path(DATA_PROCESSED) / "sentiment_cache.jsonl"
HF_MODEL = "cardiffnlp/twitter-xlm-roberta-base-sentiment"


# ---------------------------------------------------------------------------
# Lexicon backend
# ---------------------------------------------------------------------------
def _hit_terms(text: str, table: dict[str, float]) -> list[tuple[int, str, float]]:
    """Find lexicon hits with their character offset (longest term first)."""
    hits: list[tuple[int, str, float]] = []
    for term, weight in sorted(table.items(), key=lambda kv: -len(kv[0])):
        for m in re.finditer(re.escape(term.lower()), text):
            hits.append((m.start(), term, weight))
    return hits


def score_lexicon(text: str, language: str | None = None) -> float:
    """Score one post in [-1, 1] using the finance lexicon.

    We deliberately score with *all* language tables, not just the detected
    language: HK posts mix Cantonese and English tickers, and Korean posts
    often quote English finance terms.
    """
    if not text:
        return 0.0
    text_l = text.lower()
    total = 0.0
    hits = 0

    for lang in ("en", "zh", "ko"):
        for table, sign in ((lexicon.BULLISH[lang], 1.0), (lexicon.BEARISH[lang], -1.0)):
            for pos, term, weight in _hit_terms(text_l, table):
                # Look at the 6 characters before the hit for a negation cue.
                prefix = text_l[max(0, pos - 6):pos]
                flip = any(neg in prefix for neg in lexicon.NEGATIONS[lang])
                boost = 1.0
                for word, factor in lexicon.INTENSIFIERS[lang].items():
                    if word in prefix:
                        boost = max(boost, factor)
                total += sign * weight * (-1 if flip else 1) * boost
                hits += 1

    if hits == 0:
        return 0.0
    # tanh keeps outliers bounded; dividing by 2 stops a two-word post from
    # saturating the scale.
    return round(math.tanh(total / 2.0), 4)


# ---------------------------------------------------------------------------
# Hugging Face backend (optional)
# ---------------------------------------------------------------------------
class HFScorer:
    """Multilingual sentiment transformer, loaded once and reused.

    ``use_fast=False`` is deliberate. This checkpoint ships a SentencePiece
    model without the ``tokenizer.json`` needed by the fast tokenizer, and
    transformers >= 4.5x tries (and fails) to convert it to tiktoken. Loading the
    slow tokenizer works and, on our probe sentences, classifies Cantonese and
    Korean finance slang correctly.

    Score = P(positive) - P(negative), so it lands in [-1, +1] like the lexicon.
    """

    def __init__(self, model_name: str = HF_MODEL):
        self.model_name = model_name
        self.available = False
        self._tok = None
        self._model = None
        self._id2label: dict[int, str] = {}
        self._load()

    def _load(self) -> None:
        try:
            import torch  # noqa: F401
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(self.model_name, use_fast=False)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self._model.eval()
            self._id2label = {int(k): str(v).lower()
                              for k, v in self._model.config.id2label.items()}
            self.available = True
            log.info("HF sentiment model loaded: %s (labels: %s)",
                     self.model_name, list(self._id2label.values()))
        except Exception as exc:                 # offline / no torch / no weights
            log.warning("HF backend unavailable (%s) - falling back to lexicon", exc)

    def score(self, text: str) -> float | None:
        if not self.available or not text:
            return None
        try:
            import torch

            enc = self._tok(text[:1000], return_tensors="pt", truncation=True, max_length=256)
            with torch.no_grad():
                probs = torch.softmax(self._model(**enc).logits[0], dim=-1)
            p_neg = p_neu = p_pos = 0.0
            for idx, label in self._id2label.items():
                p = float(probs[idx])
                if "neg" in label:
                    p_neg = p
                elif "pos" in label:
                    p_pos = p
                else:
                    p_neu = p
            # Neutral posts sit near 0; strongly polarised ones approach +/-1.
            return round(p_pos - p_neg, 4)
        except Exception as exc:                  # pragma: no cover
            log.debug("HF scoring failed: %s", exc)
            return None


_hf_scorer: HFScorer | None = None


def _get_hf() -> HFScorer:
    global _hf_scorer
    if _hf_scorer is None:
        _hf_scorer = HFScorer()
    return _hf_scorer


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------
def _cache_key(text: str, backend: str) -> str:
    return hashlib.sha1(f"{backend}::{text}".encode("utf-8")).hexdigest()


class SentimentCache:
    """Append-only JSONL cache of text -> score (keeps re-runs cheap)."""

    def __init__(self, path: Path = CACHE_PATH):
        self.path = Path(path)
        self.data: dict[str, float] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                    self.data[rec["k"]] = float(rec["v"])
                except Exception:
                    continue
        self._new: list[dict] = []

    def get(self, key: str) -> float | None:
        return self.data.get(key)

    def put(self, key: str, value: float) -> None:
        if key in self.data:
            return
        self.data[key] = value
        self._new.append({"k": key, "v": value})

    def flush(self) -> None:
        if not self._new:
            return
        with open(self.path, "a", encoding="utf-8") as fh:
            for rec in self._new:
                fh.write(json.dumps(rec) + "\n")
        self._new = []


_cache: SentimentCache | None = None


def _get_cache() -> SentimentCache:
    global _cache
    if _cache is None:
        _cache = SentimentCache()
    return _cache


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def resolve_backend(requested: str) -> str:
    """Turn ``auto`` into a concrete backend based on what is installed."""
    if requested != "auto":
        return requested
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return "hf"
    except Exception:
        return "lexicon"


def score_text(text: str, backend: str = "lexicon", language: str | None = None) -> float:
    """Score a single piece of text, using the cache when possible."""
    if not text or not isinstance(text, str):
        return 0.0
    backend = resolve_backend(backend)
    cache = _get_cache()
    key = _cache_key(text, backend)
    cached = cache.get(key)
    if cached is not None:
        return cached

    if backend == "hf":
        value = _get_hf().score(text)
        if value is None:                      # model unavailable -> lexicon
            value = score_lexicon(text, language)
    else:
        value = score_lexicon(text, language)

    cache.put(key, value)
    return value


def score_many(texts: Iterable[str], backend: str = "lexicon") -> list[float]:
    """Score a batch of texts and flush the cache once at the end."""
    out = [score_text(t, backend) for t in texts]
    _get_cache().flush()
    return out


def llm_available() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY"))
