# Retail sentiment → n+1 price prediction (HKEX & KRX)

A Python pipeline that scrapes retail social posts and news for ten Hong Kong and
Korean stocks, scores the sentiment of every post, aggregates it onto hourly
price bars, and tests — honestly — whether that sentiment helps predict the
**next hourly price**.

Built for the CrowdWisdomTrading internship assessment (see
[`docs/CONCEPTS.md`](docs/CONCEPTS.md) for the plain-language explanation of every
idea, and [`DECISIONS.md`](DECISIONS.md) for why each choice was made).

---

## Headline result (read this first)

> **Sentiment did not beat the naive "price stays the same" baseline on this
> dataset.** Every learned model was worse than the baseline out-of-sample, and
> the models with sentiment features were slightly worse than the same models
> without them.

| Model | Sentiment features | RMSE % of price | Directional accuracy |
|---|---|---:|---:|
| **Naive baseline** | – | **1.121** | n/a (predicts no direction) |
| Ridge | without | 1.242 | 42.1% |
| Ridge | with | 1.300 | 41.0% |
| Gradient boosting | without | 1.357 | 46.3% |
| Gradient boosting | with | 1.371 | 46.3% |

That is a **negative result, reported as one**. With ten days of data there are
only ~58 hourly bars per ticker and **three walk-forward folds (285 out-of-sample
predictions in total)**. In that sample the best forecast of the next hour is
still "roughly unchanged", which is exactly what efficient short-horizon prices
look like.

What would be needed to test the hypothesis properly is in
[Limitations](#limitations-and-what-id-do-next) — not more tuning on this sample.

---

## Quick start

```bash
# 1. install (Python 3.11+; tested on 3.12)
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt      # Windows
# source .venv/bin/activate && pip install -r requirements.txt   # macOS/Linux

# 2. credentials
cp .env.example .env        # add APIFY_TOKEN and EXA_API_KEY

# 3. run everything
python run_pipeline.py --exchange all

# or one stage at a time
python run_pipeline.py --exchange HKEX --stages ingest
python run_pipeline.py --exchange all  --stages report

# 4. tests
python -m pytest -q
```

Then open `reports/index.html` (double-click — it works offline).

`make setup`, `make run`, `make test`, `make report` wrap the same commands.

### Re-running the report from the committed data

The repository ships the scraped data (`data/processed/*.parquet`) and the
generated reports, so a reviewer can inspect results **without** spending any
Apify or Exa credits:

```bash
python run_pipeline.py --exchange all --stages report
```

---

## Architecture

```mermaid
flowchart LR
    A[Apify actors<br/>LIHKG · Naver · Telegram] --> N[one normalised<br/>post schema]
    B[Exa news API] --> NS[news + summaries]
    C[yfinance] --> P[hourly + daily bars]
    N --> S[sentiment scoring<br/>HF transformer / lexicon]
    S --> W[engagement-weighted<br/>per-hour aggregation]
    P --> AL[align posts to bars<br/>post_time < bar_end]
    W --> AL
    AL --> F[feature table<br/>lagged returns · sentiment · S/R distance]
    NS --> F
    F --> V[walk-forward<br/>validation]
    F --> FC[live n+1 forecast]
    V --> R[signal cards + HTML report]
    FC --> R
```

```
run_pipeline.py            CLI: ingest → sentiment → features → model → report
config/assets.yaml         every exchange, ticker, keyword, threshold, actor id
src/
  ingest/
    apify_client.py        retries, cost log, budget guard, raw dumps
    social.py              LIHKG / Naver / Telegram → one 13-column schema
    news.py                Exa search with date filter + per-article summary
    prices.py              yfinance hourly + daily, converted to UTC
  sentiment/
    lexicon.py             EN / ZH / KO finance vocabulary
    scorer.py              HF transformer backend, lexicon fallback, disk cache
    position.py            long / short / none extraction from post text
    aggregate.py           engagement weighting + per-bar aggregation
  features/
    align.py               post → bar assignment + no-look-ahead assertion
    build.py               feature matrix and n+1 target
    levels.py              support / resistance (3 methods)
  model/
    validate.py            expanding-window walk-forward splitter
    train.py               naive / ridge / GBM, with and without sentiment
  report/
    cards.py               the per-ticker signal card
    build_report.py        Plotly HTML per exchange + index
tests/                     37 pytest tests
docs/                      CONCEPTS.md, REPRODUCE.md, APIFY_COSTS.md
```

---

## What each stage does (plain language)

**1. Ingestion.** Social posts come from Apify actors, prices from yfinance, news
from Exa. All timestamps are converted to UTC — LIHKG gives `Z`, Naver gives
`+09:00` KST, Telegram gives `+00:00`. Everything is normalised into one schema:
`exchange, ticker, source, post_id, timestamp_utc, text, language, likes,
reposts_or_replies, views, author_id, author_followers, url`. Fields a source does
not expose are stored as `null` — never invented.

**2. Sentiment.** Each post is scored in **[-1, +1]** by a multilingual
transformer (`cardiffnlp/twitter-xlm-roberta-base-sentiment`, run with
`use_fast=False` because its tokenizer files break the fast tokenizer) with an
automatic fallback to a hand-built EN/ZH/KO finance lexicon. Scores are cached on
disk, so re-runs are free and identical.

**3. Aggregation.** Posts are weighted by `log1p` of likes, replies, views and
author followers, capped at 12, then averaged per ticker per hourly bar. Log
scaling keeps large accounts loud without letting one viral post set the tone.

**4. Alignment.** A post is assigned to the hourly bar it was written in, or the
next bar if the market was closed. `assert_no_lookahead` verifies
`post_time < bar_end` for every row, and a unit test corrupts future prices and
proves features before that point do not change.

**5. Features.** Lagged returns, volatility, volume change, high-low range,
distance to the 20-bar high/low, per-bar sentiment, sentiment change, mention
count change, bull ratio, dispersion, news sentiment and news count.

**6. Model.** Target = the **next hourly bar's return**. Three families — naive
(price stays), ridge, gradient boosting — each trained with and without sentiment
features, validated with an expanding-window walk-forward split (no shuffling, no
random splits, no tuning on test data).

**7. Report.** One self-contained interactive HTML page per exchange plus an index:
ranked ticker table, sentiment heatmap, mentions per source, price charts with
support/resistance and a sentiment overlay, predicted vs actual n+1, the model
comparison, news headlines, and the methodology/limitations section.

### What "n+1" means here

`n` is the **current hourly bar**; `n+1` is the **next hourly bar in that
exchange's session**. If the last completed bar is 10:00–11:00 HKT, n+1 is
11:00–12:00 HKT. The target is `close(n+1)/close(n) − 1`; the predicted price is
`close(n) × (1 + predicted return)`.

The signal cards also show a **live forecast** for the first bar after the data
ends. It has no actual value to compare against yet and is labelled as a
forecast, not a validated result.

---

## Data collected

Window: **22 Nov – 2 Dec 2026** (10 days).

| Exchange | Source | Actor | Posts |
|---|---|---|---:|
| HKEX | LIHKG 財經台 | `claude_code_reviewer~lihkg-scraper-en` | 4 |
| HKEX | Telegram channels | `lofomachines~telegram-keyword-search-scraper` | 126 |
| KRX | Naver 종목토론실 | `hgservices~naver-stock-discussion-scraper` | 283 |
| KRX | Telegram channels | `lofomachines~telegram-keyword-search-scraper` | 95 |

Plus **60 news articles** (6 per ticker, Exa, with a one-sentence summary each)
and **645 hourly / 1,265 daily price bars**.

LIHKG volume is genuinely thin: the finance board is dominated by generic
megathreads ("美股認真討論區", "定期存款討論區") and only a handful of threads in
the window name one of the five stocks. This is reported, not hidden.

---

## Signal cards

Each ticker gets a JSON card (`data/processed/signal_cards.json`) and a row in the
report. Example (SK Hynix, 2 Dec 2026):

```json
{
  "ticker": "000660.KS",
  "current_price": 1283000.0,
  "change_24h": 2.46,
  "sentiment": 0.0366,
  "direction": "neutral",
  "confidence": 74,
  "mentions": 16,
  "mentions_by_source": {"telegram": 16},
  "position": "net long",
  "support": [1266666.667, 1242333.333],
  "resistance": [1299333.333, 1323666.667],
  "divergence": "none",
  "top_news": {"title": "SK hynix Soars 20% in a Week as Memory Stocks Rebound and It Doubles Its Buyback"},
  "forecast_n1": {"ridge_pred_close": 1291444.16, "gbm_pred_close": 1287795.56}
}
```

Every card also carries `confidence_detail` (volume / agreement / cross-source
agreement) and `levels_method` so the numbers can be audited.

---

## Support and resistance

Three methods are combined and the two nearest levels each side of the price kept:

1. **Swing highs/lows** on hourly bars (a bar is a swing if it is the extreme of
   the 5 bars either side).
2. **Floor-trader pivots** from the last completed day: `P=(H+L+C)/3`,
   `R1=2P−L`, `S1=2P−H`, `R2=P+(H−L)`, `S2=P−(H−L)`.
3. **Range extremes**: 20-bar high/low and 10-day high/low.

Levels within 0.15% of the current price are ignored as targets. The model itself
only sees *distance* to the nearest level, not the raw price.

---

## Tests

```bash
python -m pytest -q      # 37 passed
```

| File | Covers |
|---|---|
| `test_alignment.py` | post→bar assignment, overnight/weekend posts, pending bars, the look-ahead assertion |
| `test_features.py` | corrupts all future prices and asserts earlier features are unchanged; target definition |
| `test_sentiment.py` | lexicon signs in 3 languages, negation, bounds, weighting, aggregation, position extraction |
| `test_levels.py` | supports below / resistances above, ordering, pivot formulas |
| `test_walkforward.py` | expanding window, strict chronology, no shuffling, fold coverage |
| `test_ingest_normalisation.py` | actor → schema mapping, reply inherits thread ticker, per-stock filtering, nulls preserved |

---

## Costs

* **Apify: ≈$0.15** for every scrape in this project (free plan, $5/month). Every
  run and its USD charge is in `logs/apify_runs.jsonl`, summarised in
  [`docs/APIFY_COSTS.md`](docs/APIFY_COSTS.md).
* **Exa: ≈$0.07** per full news run.

> **Note on this submission:** the Apify account's monthly free allowance was
> exhausted part-way through (by earlier usage on the same account, not by this
> project), so the final re-runs were blocked. The committed dataset is the real
> scrape from before that limit was hit, and the pipeline re-runs end-to-end from
> it without spending credits. With a fresh token,
> `python run_pipeline.py --exchange all --stages ingest` reproduces the scrape.

---

## Limitations and what I'd do next

**Limitations**

1. **Ten days is too short.** ~58 hourly bars per ticker → 3 walk-forward folds →
   285 out-of-sample predictions. Every metric has wide uncertainty.
2. **LIHKG is thin** (4 posts in the window) — the finance board discusses stocks
   in megathreads rather than per-ticker threads.
3. **Telegram is partly news**, not pure retail chatter — it adds volume but not
   always opinion.
4. **Missing fields:** LIHKG has no view or follower counts; Naver has no follower
   counts. They stay null and contribute zero weight.
5. **Notional overlap** between social attention and news: both partly reflect the
   same events, so the "sentiment adds value" test is not a clean causal test.
6. **No transaction costs or execution model** — this measures forecast error, not
   tradable edge.

**Next steps, in order of expected value**

1. **Longer history** (6–12 months) with daily and hourly bars — the single
   biggest constraint on statistical power.
2. **More HK sources** (Futu/Moomoo community via a custom Playwright actor,
   AAStocks comment sections) to fix the LIHKG thinness.
3. **Better sentiment**: a finance-tuned multilingual model, or an LLM pass over
   posts above an engagement threshold, with the lexicon as the cheap baseline.
4. **Richer targets**: next-hour *and* next-day return, plus a classification
   target (up/down/flat) with probability calibration.
5. **Backtest with costs** — a directional model is only interesting if it
   survives spreads and fees.

---

## Reproducibility

* Actor ids, exact input JSON and example run ids: [`docs/REPRODUCE.md`](docs/REPRODUCE.md).
* Every design decision and why: [`DECISIONS.md`](DECISIONS.md).
* Concepts explained for an interview: [`docs/CONCEPTS.md`](docs/CONCEPTS.md).
* Milestone status and known issues: [`PROGRESS.md`](PROGRESS.md).

Secrets are read from `.env` only; `.env` is git-ignored and never committed.

---

*Not investment advice. This is a measurement exercise on public data.*
