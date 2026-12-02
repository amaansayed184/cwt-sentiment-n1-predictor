# Progress

## Done

- **Milestone 0 — setup.** Python 3.12 virtualenv, package layout
  (`src/ingest`, `src/sentiment`, `src/features`, `src/model`, `src/report`),
  `requirements.txt`, `.env.example`, `.gitignore`, data-driven
  `config/assets.yaml`.
- **Milestone 1 — actor discovery.** Probed the Apify store for every allowed
  source; confirmed LIHKG, Naver discussion boards and Telegram; documented the
  missing Futu/Moomoo and Daum actors and switched to allowed fallbacks.
  Tiny paid test runs before any real run; every run's cost logged.
- **Milestone 2 — ingestion.** Apify social ingestion normalised into one
  schema (13 columns), Exa news with a 10-day filter and per-article summaries,
  yfinance hourly + daily prices. Raw actor payloads saved to `data/raw`.
- **Milestone 3 — sentiment.** Lexicon backend (EN/ZH/KO finance vocabulary,
  negation, intensifiers), engagement-weighted aggregation per hourly bar,
  position extraction, direction and confidence.
- **Milestone 4 — signal cards.** Price, 24h/10d change, sentiment, direction,
  confidence, mentions per source, dominant position, support/resistance,
  top news + one-line summary, divergence flag, live n+1 forecast.
- **Milestone 5 — prediction + validation.** Feature table with explicit lag
  handling, walk-forward expanding-window validation, naive/ridge/GBM with and
  without sentiment, RMSE/MAE/MAPE/directional accuracy.
- **Milestone 6 — report.** Self-contained Plotly HTML per exchange plus an
  index page.
- **Milestone 7 — tests.** 31 pytest tests covering UTC alignment, the
  no-look-ahead guarantee, sentiment aggregation, support/resistance and
  walk-forward splitting. All passing.

## Final state

- End-to-end run complete: 508 posts, 60 news articles, 645 hourly bars, 585
  feature rows, 3 walk-forward folds, 285 out-of-sample predictions per model.
- Reports generated from that data (`reports/index.html`).
- README, CONCEPTS, REPRODUCE, APIFY_COSTS, DECISIONS and the submission email
  are written and consistent with the numbers in `data/processed/`.
- 42 tests passing (including the source-coverage audit).

## Next (for a follow-up, not this submission)

- Longer price history and more HK sources once Apify credits reset.

## Known issues

- **Uneven per-ticker source coverage.** Two sources are configured per exchange,
  but only 13 of 20 (ticker, source) pairs returned posts: Naver covered Samsung
  only, LIHKG covered 2 of 5 HK tickers, so 7 of 10 tickers are Telegram-only.
  `src/ingest/coverage.py` audits this on every ingest run and
  `make coverage --strict` fails on a zero-post pair; the README states it.
- **LIHKG volume is low.** 財經台 carries few per-ticker threads; only a handful
  of the 250 listed threads mention the five tickers. Documented, not hidden.
- **Telegram is channel content, not pure retail chatter.** Keyword search
  surfaces finance news channels as well as discussion channels; view counts
  and subscriber counts are available, replies are not.
- **Naver exposes no follower counts and LIHKG no view counts** — stored as
  null, handled downstream, never invented.
- **Only ~60 hourly bars per ticker**, so the out-of-sample sample is small and
  every metric has wide uncertainty.
- **No PDF export** — requires Kaleido/Chromium; the interactive HTML is the
  deliverable.
- **Apify free credits were exhausted mid-project** (the account's $5 monthly
  allowance, largely used before this project). The committed dataset is the real
  scrape from before the block; the two ingestion improvements made afterwards
  (LIHKG reply→thread attribution, one Naver run per stock) are covered by offline
  tests in `tests/test_ingest_normalisation.py` but were not exercised against the
  live API.
