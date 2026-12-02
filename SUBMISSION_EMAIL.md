# Submission email draft

**To:** gilad@crowdwisdomtrading.com
**Subject:** Sentiment → n+1 price prediction pipeline — internship assessment (HKEX + KRX)

> Hi Gilad,
>
> Thanks for the assignment — here is my submission.
>
> **Repository:** https://github.com/amaansayed184/cwt-sentiment-n1-predictor
>
> **What it does.** A Python pipeline that scrapes retail social posts for five
> HKEX and five KRX stocks (10-day window), fetches recent news, aligns every
> post to hourly price bars, scores sentiment, and tests whether sentiment helps
> predict the next hourly price. It produces a per-ticker signal card (price,
> sentiment, direction, confidence, stated retail position, support/resistance,
> top news, divergence flag) and an interactive HTML report per exchange.
>
> **Data sources (2 social sources configured per exchange, from your allowed list)**
>
> | Exchange | Source | Apify actor |
> |---|---|---|
> | HKEX | LIHKG 財經台 | `claude_code_reviewer~lihkg-scraper-en` |
> | HKEX | Telegram channels | `lofomachines~telegram-keyword-search-scraper` |
> | KRX | Naver 종목토론실 | `hgservices~naver-stock-discussion-scraper` |
> | KRX | Telegram channels | `lofomachines~telegram-keyword-search-scraper` |
>
> **Per-ticker coverage, stated plainly:** both sources are configured per
> exchange, but only **13 of the 20 (ticker, source) pairs actually returned
> posts**. Naver delivered Samsung (005930) only and LIHKG 2 of the 5 HK tickers,
> so **7 of the 10 tickers are Telegram-only** and their sentiment comparison is
> single-source, not cross-source. Per-ticker counts live in
> `data/processed/source_coverage.csv`; `make coverage` re-checks them and exits
> non-zero if any configured source returned zero posts.
>
> News: Exa (`category=news`, 10-day filter, 6 articles per ticker, each with a
> one-sentence summary). Prices: yfinance hourly + daily.
>
> Futu/Moomoo Community and Daum Finance forums have no working Apify actor, so I
> used Telegram as the second allowed source per exchange and documented the
> substitution in `DECISIONS.md`.
>
> **Honest result.** Sentiment did **not** beat the naive "next price = current
> price" baseline out-of-sample. Walk-forward validation (expanding window, no
> shuffling, no test-set tuning) over ~58 hourly bars per ticker gave:
>
> | Model | Sentiment features | RMSE (% of price) | Directional accuracy |
> |---|---|---:|---:|
> | Naive baseline | – | **1.121** | n/a |
> | Ridge | without | 1.242 | 42.1% |
> | Ridge | with | 1.300 | 41.0% |
> | Gradient boosting | without | 1.357 | 46.3% |
> | Gradient boosting | with | 1.371 | 46.3% |
>
> Ten days is simply too short: 508 posts, 60 news articles and three validation
> folds. I've written up what would make this a real test (longer history, more
> HK sources, a finance-tuned model, cost-aware backtesting) rather than tuning on
> the test set to manufacture a positive number.
>
> **How to reproduce (no need to trust my artefacts)**
>
> ```bash
> git clone <repo>
> cd cwt-sentiment-n1-predictor
> python -m venv .venv && .venv/Scripts/pip install -r requirements.txt
> cp .env.example .env          # add APIFY_TOKEN and EXA_API_KEY
> python run_pipeline.py --exchange all
> ```
>
> The repo also ships the scraped data and generated reports, so
> `python run_pipeline.py --stages report` works with no API keys at all.
>
> **Tokens.** I am not putting live tokens in the repository or this email. My
> tokens are below for reproduction — please treat them as revocable:
>
> * APIFY_TOKEN: `PASTE_APIFY_TOKEN_HERE`
> * EXA_API_KEY: `PASTE_EXA_API_KEY_HERE`
>
> **Costs.** Total Apify spend for the project was ≈$0.15 (free plan), well under
> the $4 budget; every run is logged with its USD charge in
> `docs/APIFY_COSTS.md`.
>
> One transparency note: part-way through the final re-runs the account hit its
> monthly free-usage ceiling (from earlier usage, not this project), so scraping
> was blocked. The committed dataset is the real scrape from before that limit,
> and the whole pipeline re-runs from it without spending credits.
>
> **What I'd highlight in a conversation**
>
> 1. The no-look-ahead guarantee is enforced by an assertion *and* a test that
>    corrupts all future prices and checks earlier features are unchanged.
> 2. Sentiment is aggregated per hourly bar with log-scaled, capped engagement
>    weights — a viral post cannot set a ticker's tone.
> 3. Every learned model is trained twice (with and without sentiment) so the
>    "does sentiment add value?" question is actually answered.
> 4. Support/resistance combines swing highs/lows, floor-trader pivots and range
>    extremes, and the model only sees *distance* to the nearest level.
> 5. A rigorous negative result, with the reasons and the fix list.
>
> Happy to walk through any part of the code.
>
> Best regards,
> Amaan
