# Reproducing the scrape

Everything is reproducible with **your own** Apify and Exa tokens. No token is
stored in this repository; the pipeline reads `APIFY_TOKEN` and `EXA_API_KEY`
from `.env`.

```bash
cp .env.example .env        # then paste your own tokens
python run_pipeline.py --exchange all --stages ingest
```

## Final actor IDs

| Exchange | Source | Actor ID | What it returns | Cost observed |
|---|---|---|---|---|
| HKEX | LIHKG (財經台) | `claude_code_reviewer~lihkg-scraper-en` | thread title, body (`own_text`), author, likes, reply count, created_at (UTC) | $0.005 per run + $0.002/thread |
| HKEX | Telegram | `lofomachines~telegram-keyword-search-scraper` | message text, date (UTC), view count, channel subscribers, channel name | $0.0025 per result |
| KRX | Naver 종목토론실 | `hgservices~naver-stock-discussion-scraper` | post title/body, author, likes, dislikes, views, writtenAt (KST) | ~$0.00004 per post |
| KRX | Telegram | `lofomachines~telegram-keyword-search-scraper` | as above | $0.0025 per result |

Fallbacks that were considered and why they were not used:

* **Futu / Moomoo Community** — no Apify actor exists in the store.
* **Daum Finance forum** — only search/news actors exist, not the stock board.
* **AAStocks / ETNet** — the only actor (`bovi~aastocks-scraper`) returns news
  articles, not user posts, so it cannot serve as a social source.

## Exact input JSON

**LIHKG — listing step**

```json
{
  "mode": "thread-list",
  "catIds": ["15"],
  "maxItems": 250,
  "dateFrom": "10d"
}
```

**LIHKG — thread bodies for equity-related threads (max 50)**

```json
{
  "mode": "thread",
  "threadIds": ["<thread ids selected from the listing>"],
  "maxReplies": 20
}
```

**Naver discussion boards**

One run per stock (a single run for all five starved the slower boards):

```json
{
  "stocks": ["005930"],
  "dateFrom": "2026-11-22",
  "maxResults": 120
}
```

Stocks used: `005930`, `000660`, `035420`, `035720`, `005380`.

**Telegram (Hong Kong)**

```json
{
  "mode": "keyword",
  "keywords": ["騰訊控股", "阿里巴巴", "滙豐控股", "美團", "友邦保險"],
  "maxResultsPerKeyword": 30,
  "countryCode": "hk",
  "languageCode": "zh",
  "afterDate": "10 days"
}
```

**Telegram (Korea)**

```json
{
  "mode": "keyword",
  "keywords": ["삼성전자", "SK하이닉스", "네이버", "카카오", "현대차"],
  "maxResultsPerKeyword": 30,
  "countryCode": "kr",
  "languageCode": "ko",
  "afterDate": "10 days"
}
```

## Exa news query

```json
{
  "query": "Tencent Holdings stock news 騰訊控股",
  "numResults": 6,
  "type": "auto",
  "category": "news",
  "startPublishedDate": "<10 days ago, ISO-8601 Z>",
  "contents": {
    "text": {"maxCharacters": 1200},
    "summary": {"query": "What is the key development for Tencent Holdings and is it positive or negative for the share price? One sentence."}
  }
}
```

## Apify run IDs from this submission

The pipeline writes every run to `logs/apify_runs.jsonl` (run id, status, USD
cost, item count and the exact input). The run IDs recorded while producing the
committed data are listed in `docs/APIFY_COSTS.md`.

Note: the synchronous Apify endpoint does not always return a fresh run id, so
the cost log may show the same id for two consecutive runs of one actor; the USD
figure and item count for each individual run are still correct, and each raw
payload is saved separately in `data/raw/`.

## Determinism

* Prices come from yfinance and change daily — re-running later will produce a
  different window and slightly different metrics.
* Sentiment scoring is cached in `data/processed/sentiment_cache.jsonl`, so
  re-running sentiment on the same text is free and identical.
* Random seeds are fixed (`random_state=42`) for the models; the naive and ridge
  models are deterministic anyway.
