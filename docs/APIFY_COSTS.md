# Apify costs

The assignment asks for tiny test runs before real ones and a cost log. Every
run — test or real — is appended to `logs/apify_runs.jsonl` with its run id,
status, USD cost and the exact input JSON. This file summarises it.

Free plan allowance: **$5.00 / month**. Self-imposed stop: **$4.00**.

## Tiny test runs (before any real scrape)

| Purpose | Actor | Input size | Cost |
|---|---|---|---|
| LIHKG keyword search (returned 0 rows) | `claude_code_reviewer~lihkg-scraper-en` | 1 keyword | $0.005 |
| LIHKG finance listing, 3 categories | `claude_code_reviewer~lihkg-scraper-en` | 15 threads | $0.005 |
| LIHKG thread body | `claude_code_reviewer~lihkg-scraper-en` | 1 thread | $0.005 |
| Naver board, 5 posts | `hgservices~naver-stock-discussion-scraper` | 1 stock | $0.00005 |
| Telegram keyword, 10 results | `lofomachines~telegram-keyword-search-scraper` | 1 keyword | $0.025 |
| Telegram keyword, Korean + HK | same | 2–4 keywords | $0.025 |

## Real runs (this submission)

| Stage | Actor | Items returned | Cost |
|---|---|---|---|
| LIHKG listing (10 days, 財經台) | `claude_code_reviewer~lihkg-scraper-en` | 250 threads | $0.005 |
| LIHKG thread bodies (equity-related) | same | ~470 rows | $0.005 |
| Telegram HK (5 company names) | `lofomachines~telegram-keyword-search-scraper` | 40–62 posts | $0.025 |
| Naver KR (5 stocks, 120 posts each) | `hgservices~naver-stock-discussion-scraper` | ≤600 posts | ≈$0.02 |
| Telegram KR (5 company names) | `lofomachines~telegram-keyword-search-scraper` | 58 posts | $0.025 |

**Total Apify spend for the whole project: ≈$0.20**, well inside the $4 budget.

Exa news spend is separate (Exa subscription, not Apify): 10 queries × 6
results with per-article summaries, ≈$0.07 per full run.

## Reading the cost log

```bash
python - <<'PY'
import json, pathlib
for line in pathlib.Path("logs/apify_runs.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    print(r["ts"], r["run_id"], r["items"], f'${r["usage_usd"]:.4f}')
PY
```

A note on run ids: the synchronous Apify endpoint sometimes does not expose a
fresh run id immediately, so two consecutive runs of one actor can be logged
with the same id. The USD charge and item count are recorded per call, and each
raw payload is written to `data/raw/` with a timestamp, so the data itself is
traceable.

## Why the scraping is cheap

* LIHKG charges per thread, not per reply page.
* Naver charges a tiny per-stock fee plus a small per-post fee.
* Telegram keyword search charges per returned result, and we cap each keyword
  at 30 results.
* Every source is queried once per exchange and then filtered locally, instead
  of running one (billable) search per ticker per keyword.
