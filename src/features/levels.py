"""Support and resistance levels.

Three independent methods are combined, then the levels nearest to the current
price are kept (two per side). This is the "be creative" part of the brief, so
each method contributes something different:

1. **Swing highs / lows (hourly).** A bar is a swing high if its high is the
   maximum of the surrounding ``k`` bars on each side. These are the prices
   where traders actually reversed.
2. **Classic floor-trader pivots (daily).** From the last completed day's
   high/low/close: ``P=(H+L+C)/3``, ``R1=2P-L``, ``S1=2P-H``, ``R2=P+(H-L)``,
   ``S2=P-(H-L)``. Intraday traders watch these all day.
3. **Range extremes.** The 20-bar high/low and the 10-day high/low capture the
   obvious ceilings and floors of the recent range.
"""
from __future__ import annotations

import pandas as pd


def swing_levels(bars: pd.DataFrame, k: int = 5) -> list[float]:
    """Prices of local swing highs and lows in the hourly series."""
    if len(bars) < 2 * k + 1:
        return []
    highs = bars["high"].to_numpy()
    lows = bars["low"].to_numpy()
    levels: list[float] = []
    for i in range(k, len(bars) - k):
        window_h = highs[i - k:i + k + 1]
        window_l = lows[i - k:i + k + 1]
        if highs[i] == window_h.max():
            levels.append(float(highs[i]))
        if lows[i] == window_l.min():
            levels.append(float(lows[i]))
    return levels


def floor_pivots(daily: pd.DataFrame) -> list[float]:
    """Classic floor-trader pivot levels from the last completed daily bar."""
    if daily.empty:
        return []
    last = daily.iloc[-1]
    h, l, c = float(last["high"]), float(last["low"]), float(last["close"])
    p = (h + l + c) / 3
    return [p, 2 * p - l, 2 * p - h, p + (h - l), p - (h - l)]


def range_levels(bars: pd.DataFrame, daily: pd.DataFrame) -> list[float]:
    """20-bar high/low plus 10-day high/low."""
    out: list[float] = []
    if len(bars) >= 5:
        out += [float(bars["high"].tail(20).max()), float(bars["low"].tail(20).min())]
    if len(daily) >= 2:
        last10 = daily.tail(10)
        out += [float(last10["high"].max()), float(last10["low"].min())]
    return out


def support_resistance(bars: pd.DataFrame, daily: pd.DataFrame, price: float,
                       n_each: int = 2) -> dict:
    """Return the ``n_each`` nearest supports and resistances around ``price``.

    Levels within 0.15% of the price are snapped to "at price" and ignored as
    targets (they carry no information about the next move).
    """
    candidates = swing_levels(bars) + floor_pivots(daily) + range_levels(bars, daily)
    tolerance = price * 0.0015
    supports = sorted({round(v, 3) for v in candidates if v < price - tolerance}, reverse=True)
    resistances = sorted({round(v, 3) for v in candidates if v > price + tolerance})
    return {
        "price": round(price, 3),
        "support": supports[:n_each],
        "resistance": resistances[:n_each],
        # Distance features are what the model actually consumes.
        "nearest_support": supports[0] if supports else None,
        "nearest_resistance": resistances[0] if resistances else None,
        "dist_support_pct": round((price - supports[0]) / price, 5) if supports else None,
        "dist_resistance_pct": round((resistances[0] - price) / price, 5) if resistances else None,
        "method": "swing highs/lows (hourly, k=5) + floor-trader pivots (daily) + 20-bar / 10-day range",
    }
