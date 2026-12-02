# Concepts — the plain-language version

This file explains every idea the project uses, why it was chosen, and what it
does *not* claim. Read this before the interview; the README describes the code,
this describes the thinking.

---

## 1. What "sentiment" means here

Sentiment is a number between **-1 and +1** attached to one piece of text:

| score | meaning |
|---|---|
| +1 | maximally bullish ("爆升", "역대급 실적", "to the moon") |
| 0 | neutral, factual, or no opinion detected |
| -1 | maximally bearish ("爆煲", "손절", "downgrade") |

That score is *not* a prediction by itself. It is a feature: a compressed
summary of what a crowd is saying, which the model can then weigh against price
history.

### Why engagement weighting matters

One viral post with 50,000 likes is not the same as one post with 2 likes, but it
is also not 25,000 times more informative. We therefore use `log1p` on likes,
replies, views and author followers, then cap the total weight at 12:

```
weight = 1 + 1.0·log(1+likes) + 1.0·log(1+replies)
           + 0.15·log(1+views) + 0.5·log(1+followers)      (capped at 12)
```

Log scaling keeps big accounts loud but not omnipotent; the cap stops a single
viral thread from setting a ticker's whole score.

### Why a lexicon by default, and a transformer as an option

The brief suggests a local multilingual Hugging Face model. A transformer is
available (`sentiment.backend: hf`) but the default is a **finance lexicon**
covering English, Traditional/Simplified Chinese and Korean, because:

* Hong Kong retail Cantonese is full of slang (`上車` = enter a position,
  `蟹貨` = a losing position, `爆煲` = blow up) that generic sentiment models
  read as neutral;
* Korean retail slang (`존버` = hold through pain, `숏` = short, `손절` = stop
  loss) is similarly specialised;
* the lexicon is deterministic, free, instant, and every decision can be
  explained word by word — which is exactly what an interview needs;
* there is no 1 GB model download and no API key, so a reviewer can reproduce
  the whole pipeline.

The trade-off is real: a lexicon misses sarcasm, irony and context. The
`hf` and `llm` backends exist to measure that difference, not to hide it.

---

## 2. The n+1 prediction

"n" is the **current hourly bar**. "n+1" is **the next hourly bar in the same
trading session**.

For Tencent on a Tuesday:

* if the last completed bar is 10:00–11:00 HKT, n+1 is 11:00–12:00 HKT;
* the target is `close(n+1) / close(n) - 1`, a **return**, not a price level;
* the predicted price is then `close(n) × (1 + predicted return)`.

Predicting a return instead of a price is deliberate. Prices are non-stationary
(they trend), so a model trained on price levels mostly learns "tomorrow looks
like today" and scores well while being useless. Returns are much closer to
stationary, so the model is forced to learn something real.

The report also shows a *live* forecast for the next bar after the data ends.
That number has no actual value to compare against yet — it is a forecast, not
a validated result, and it is labelled that way.

---

## 3. No look-ahead leakage (the most important rule)

Leakage is when the model accidentally sees the future during training or
feature building. It produces beautiful backtests and loses money live.

The project's rule:

> A feature used to predict bar *t+1* may only use information that existed
> **before bar *t* closed**.

How it is enforced:

1. **Timestamps.** Every post is converted to UTC. LIHKG gives `Z`, Naver gives
   `+09:00` (KST), Telegram gives `+00:00`. A wrong timezone is a silent leak.
2. **Bar assignment.** A post is assigned to the bar it was written in. If it
   was written while the market was closed, it is assigned to the **next** bar,
   because that is when it could first be traded on.
3. **An assertion.** `assert_no_lookahead` checks `post_time < bar_end` for
   every single post and raises if any row violates it. It runs in the pipeline.
4. **A unit test with a corrupted future.** `tests/test_features.py` multiplies
   every price after bar 20 by three and asserts that all features before bar 20
   are byte-for-byte identical. If a feature secretly used future prices, that
   test fails.
5. **Walk-forward validation.** Training data always ends strictly before the
   test window (see below) — never a random split.

---

## 4. Walk-forward validation

A random train/test split is wrong for time series: it lets the model train on
day 8 and be tested on day 3, and the autocorrelation between neighbouring bars
inflates every metric.

Walk-forward (expanding window) mimics real life:

```
fold 1: train bars 0..29   → test 30..34
fold 2: train bars 0..34   → test 35..39
fold 3: train bars 0..39   → test 40..44   ...
```

* the training window only grows;
* the test window is always strictly in the future of its training data;
* nothing is shuffled;
* splits are made on timestamps shared by all tickers, so one fold never mixes
  the same hour across the boundary.

### The metrics, in plain words

| metric | what it means | how to read it |
|---|---|---|
| RMSE | average error in price units, penalising big misses | lower is better; compare to naive |
| MAE | average absolute error in price units | lower is better, easier to interpret |
| MAPE | average error as % of price | comparable across tickers |
| directional accuracy | % of bars where the sign of the predicted return was right | 50% = coin flip |

### The naive baseline is the real test

The naive model says "the price at n+1 equals the price at n". Its RMSE is
therefore the natural scale of one-bar price movement. A model that cannot beat
it has learned nothing useful, no matter how impressive its R² looks.

Two comparisons are reported for every learned model:

* **with sentiment features** vs **without** — does sentiment add anything
  beyond price history?
* **vs naive** — does the model add anything at all?

A negative answer is a legitimate result. With ten days of data (~60 hourly
bars per ticker) the out-of-sample sample is tiny, and the honest conclusion is
usually "not enough data to detect an edge".

---

## 5. Support and resistance

Support is a price where buying has repeatedly appeared; resistance is a price
where selling has. They are not physical laws — they are conventions traders
watch, which is partly why they work.

Three methods are combined, then the two nearest levels on each side of the
current price are kept:

1. **Swing highs / lows (hourly).** A bar is a swing high if its high is the
   maximum of the 5 bars either side. These are actual reversal points.
2. **Floor-trader pivots (daily).** From the last completed day's high (H),
   low (L) and close (C):
   `P = (H+L+C)/3`, `R1 = 2P-L`, `S1 = 2P-H`, `R2 = P+(H-L)`, `S2 = P-(H-L)`.
3. **Range extremes.** The 20-bar high/low and the 10-day high/low.

Why combine them? Each captures a different horizon: intraday reversals, the
previous day's balance point, and the recent range. Agreement between methods
is itself information; disagreement is a warning that the level is weak.

Levels within 0.15% of the current price are ignored as targets, because a
level you are already sitting on says nothing about the next move.

The model receives two derived features — distance to the nearest resistance and
distance to the nearest support, in percent — rather than the raw levels.

---

## 6. Direction, confidence, position and divergence

**Direction** is a discretisation of the engagement-weighted sentiment score:
`bullish` above +0.15, `bearish` below −0.15, otherwise `neutral`. Thresholds
live in `config/assets.yaml`.

**Confidence** blends three things, because any one alone is misleading:

```
confidence = 45%·mention volume + 30%·post agreement + 25%·cross-source agreement
```

Twenty posts that agree, from two sources, is confident. Three posts from one
source is not, even if they all shout.

**Position** is the dominant *stated* retail position — `net long`, `net short`,
`mixed` or `none` — extracted with explicit entry/exit verbs (`買入`, `沽空`,
`매수`, `숏`, `bought`, `short`). A post that merely says "I like this stock"
counts as `none`, because it is an opinion, not a position.

**Divergence flags** mark the two mismatches worth noticing:

* price up but social sentiment negative (or the reverse) — the crowd may be
  fading the move;
* social and news sentiment disagree — retail and professional narratives have
  split.

These are descriptive flags, not trading signals.

---

## 7. What this project does not claim

* It does not claim sentiment predicts prices. It measures whether, with this
  data, it does — and reports the answer honestly.
* It does not claim the levels are "correct". They are computed conventions.
* Ten days is a *pipeline demonstration*, not a research result. A real study
  needs months of history, more sources, intraday tick data and transaction-cost
  aware backtesting.
