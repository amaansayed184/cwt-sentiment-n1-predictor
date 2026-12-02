# Decisions log

One line per decision: what was chosen and why. Chronological.

## Data sources and scraping

- **Apify LIHKG actor `claude_code_reviewer~lihkg-scraper-en` over the alternatives** — the other LIHKG actors had 1 user and no free-plan track record; this one has structured output fields (likes, reply counts, thread URL) and cost $0.002/thread.
- **LIHKG scraped by finance-category listing (cat 15) instead of keyword search** — the actor's paid search endpoint returned 0 rows on the free plan; category listing + local keyword filter is reliable and cheaper.
- **LIHKG thread bodies fetched for equity-related titles, then matched on title+body** — 財經台 is dominated by generic megathreads, so title-only matching found only 3 of 250 threads; body matching finds the stock name inside the post.
- **Futu/Moomoo Community has no usable Apify actor → fell back to Telegram, an allowed HK source** — store search returned only unrelated "moomoo" grocery actors.
- **Daum Finance forum has no Apify actor → Korean second source is Telegram, an allowed source** — the only Daum actors are search/news scrapers, not the stock forum.
- **Telegram keyword search over channel listings** — it is the only maintained generic actor that returns post text + view counts + channel subscriber counts without login.
- **Telegram queries use the local-language company name only** — a bare "0700" matched Hong Kong light-rail timetables, so keyword precision beats keyword count.
- **Naver `maxResults` raised from 80 to 500 per stock** — 80 posts covered under two days on busy boards, leaving the 10-day window nearly empty for KRX.
- **No scraping outside the allowed source list and no paid actor rentals** — the brief forbids other sources and Blocker 4 requires approval for rentals; nothing needed one.
- **Social coverage is audited per (ticker, source) pair, not per exchange** — an exchange total hides a source that worked for one ticker only (Naver returned 283 Samsung posts and nothing for the other four KRX boards). The ingest stage now writes `source_coverage.csv` and logs a warning for every zero-post cell, and `python -m src.ingest.coverage --strict` fails on any gap; the README reports the real 13/20 coverage instead of implying two sources per ticker.
- **Coverage gaps are reported, never filled by reattributing posts** — a Telegram post is counted for every ticker it mentions and for no other, so a single-source ticker stays visibly single-source rather than inheriting sibling posts to look balanced.
- **Budget guard at $4 with a per-run estimate check** — the brief asks to stop near $4; actual spend is logged in `logs/apify_runs.jsonl` and reported in `docs/APIFY_COSTS.md`.

## Sentiment

- **HF transformer is the default backend, lexicon is the fallback** — the brief asks for a local multilingual model; after verifying `cardiffnlp/twitter-xlm-roberta-base-sentiment` classifies Cantonese and Korean finance slang correctly, it became the default, and any post where it fails falls back to the lexicon instead of failing the run.
- **HF tokenizer loaded with `use_fast=False` and transformers pinned to 4.57.1** — this checkpoint ships SentencePiece files without `tokenizer.json`, so the fast tokenizer's tiktoken conversion fails; the slow tokenizer works and is accurate on probe sentences.
- **A DistilBERT multilingual sentiment model was rejected** — it labelled every bearish Cantonese/Korean finance sentence as positive with ~0.5 confidence, so it would have added noise rather than signal.
- **Scores in [-1, +1] via `tanh(sum/2)`** — bounded output keeps one emotional post from saturating the aggregate.
- **`log1p` engagement weighting with a cap of 12** — keeps large accounts loud without letting one viral post dominate.
- **Score all three language tables per post, not only the detected language** — HK posts mix Cantonese and English tickers; Korean posts quote English finance terms.
- **Position extraction is rule-based with explicit entry verbs** — the brief asks for the position *as stated*; "I like it" is not a position.
- **Missing engagement fields stored as null and treated as 0 weight, never imputed** — NaN is truthy in Python, which silently poisoned weights once; `_num()` now handles it explicitly.

## Alignment and validation

- **Naver scraped one stock per actor run** — a single run for all five boards let Samsung consume the time budget and returned nothing for the other four.
- **A post is assigned to the bar it was written in, or the next bar if the market was closed** — that is the first moment it could be traded on; an assertion enforces `post_time < bar_end`.
- **Posts after the last price bar get a "pending" pseudo-bar** — they carry no price so they cannot enter the model, but they are the freshest sentiment for the signal cards.
- **Posts older than the price history are assigned to the first bar** — they were available before that bar closed, so this is not leakage.
- **Target = next-bar return, not next-bar price** — returns are closer to stationary, so the model cannot win by predicting "same as today".
- **Walk-forward expanding splits over shared timestamps** — random splits leak across the time boundary and inflate metrics.
- **Walk-forward windows shrink automatically when data is short** — 10 days gives ~60 hourly bars, so the configured 60/20 would yield zero folds; the pipeline logs the adjustment.
- **Every learned model is trained with and without sentiment features** — the only way to answer whether sentiment adds value.
- **LightGBM with sklearn GradientBoosting fallback** — keeps the pipeline runnable on machines where LightGBM's binary wheel is unavailable.

## Engineering

- **Python 3.12 virtualenv rather than the system's Python 3.15** — PyTorch and LightGBM wheels are not published for 3.15 yet.
- **Parquet for processed data, JSON for raw actor payloads** — parquet keeps dtypes and is fast; raw JSON is what reviewers can diff against the actor.
- **Lazy imports inside pipeline stages** — a missing optional dependency (e.g. plotly) degrades one stage instead of breaking the whole run.
- **Stage-level failure reporting with a non-zero exit code** — the brief asks the pipeline to finish and say what was missing rather than crash.
- **No PDF export** — Plotly's static export needs the Kaleido/Chromium binary; the interactive HTML is the deliverable and the README says so instead of shipping a broken script.
- **Ingestion enforces the 10-day window on post timestamps** — LIHKG's listing mode returns threads *active* recently, which pulled in an October thread; filtering on the post time keeps the stated window honest.
- **Apify exhaustion treated as a documented blocker, not worked around** — all actor runs were blocked by the account's monthly free-usage cap; the committed dataset is the real pre-block scrape and the pipeline re-runs from it without credits.
