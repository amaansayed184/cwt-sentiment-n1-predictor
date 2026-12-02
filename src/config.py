"""Configuration loading for the sentiment pipeline.

All tunables live in ``config/assets.yaml``; this module only reads that file,
resolves project paths and exposes small helpers so the rest of the code never
hard-codes a ticker, actor id or threshold.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# ---------------------------------------------------------------------------
# Project paths (all relative to the repository root)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "assets.yaml"
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
LOGS_DIR = PROJECT_ROOT / "logs"

for _d in (DATA_RAW, DATA_PROCESSED, REPORTS_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


@dataclass
class Ticker:
    """One tradable asset and the search terms used to find posts about it."""

    ticker: str            # yfinance symbol, e.g. "0700.HK"
    code: str              # exchange code, e.g. "0700"
    name: str
    name_local: str
    keywords: list[str]
    exchange_id: str = ""

    @property
    def all_terms(self) -> list[str]:
        """Every string that counts as a mention of this ticker."""
        return list(dict.fromkeys([self.code, self.name, self.name_local, *self.keywords]))


@dataclass
class Exchange:
    """An exchange (HKEX / KRX) with its tickers and allowed social sources."""

    id: str
    name: str
    city: str
    timezone: str
    currency: str
    sources: list[str]
    tickers: list[Ticker] = field(default_factory=list)


@dataclass
class Config:
    """Thin wrapper over the parsed YAML document."""

    raw: dict[str, Any]

    # -- settings ---------------------------------------------------------
    @property
    def settings(self) -> dict[str, Any]:
        return self.raw.get("settings", {})

    @property
    def lookback_days(self) -> int:
        return int(self.settings.get("lookback_days", 10))

    @property
    def bar_interval(self) -> str:
        return str(self.settings.get("bar_interval", "1h"))

    @property
    def sentiment_cfg(self) -> dict[str, Any]:
        return self.raw.get("sentiment", {})

    @property
    def model_cfg(self) -> dict[str, Any]:
        return self.raw.get("model", {})

    @property
    def news_cfg(self) -> dict[str, Any]:
        return self.raw.get("news", {})

    def actor_cfg(self, source: str) -> dict[str, Any]:
        return self.raw.get("actors", {}).get(source, {})

    # -- exchanges / tickers ---------------------------------------------
    @property
    def exchanges(self) -> list[Exchange]:
        out: list[Exchange] = []
        for ex in self.raw.get("exchanges", []):
            tickers = [
                Ticker(
                    ticker=t["ticker"],
                    code=str(t["code"]),
                    name=t["name"],
                    name_local=t.get("name_local", t["name"]),
                    keywords=list(t.get("keywords", [])),
                    exchange_id=ex["id"],
                )
                for t in ex.get("tickers", [])
            ]
            out.append(
                Exchange(
                    id=ex["id"],
                    name=ex["name"],
                    city=ex.get("city", ""),
                    timezone=ex["timezone"],
                    currency=ex.get("currency", ""),
                    sources=list(ex.get("sources", [])),
                    tickers=tickers,
                )
            )
        return out

    def exchange(self, exchange_id: str) -> Exchange:
        for ex in self.exchanges:
            if ex.id.lower() == exchange_id.lower():
                return ex
        raise KeyError(f"Unknown exchange id: {exchange_id}")

    def tickers(self, exchange_id: str | None = None) -> list[Ticker]:
        if exchange_id in (None, "", "all"):
            return [t for ex in self.exchanges for t in ex.tickers]
        return self.exchange(exchange_id).tickers


def load_config(path: Path | str | None = None) -> Config:
    """Load the YAML config (defaults to ``config/assets.yaml``)."""
    cfg_path = Path(path) if path else CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as fh:
        return Config(yaml.safe_load(fh) or {})
