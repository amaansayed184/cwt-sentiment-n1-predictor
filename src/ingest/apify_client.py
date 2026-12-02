"""Small wrapper around the Apify API.

Responsibilities:
* run an actor synchronously and return its dataset items,
* retry transient failures a couple of times,
* record every run's id and USD cost in ``logs/apify_runs.jsonl`` so we can
  prove the total spend stayed inside the free-plan budget,
* refuse to start a run that would push us past ``MAX_BUDGET_USD``.

No secrets are logged: only the token's presence is checked.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from src.config import LOGS_DIR
from src.logutil import get_logger

log = get_logger("apify")

API = "https://api.apify.com/v2"
COST_LOG = Path(LOGS_DIR) / "apify_runs.jsonl"
# The free plan gives $5/month of usage; the brief asks us to stop near $4.
MAX_BUDGET_USD = 4.0


class BudgetExceeded(RuntimeError):
    """Raised when the next run could break the agreed scraping budget."""


def total_spent_usd() -> float:
    """Sum of every USD charge recorded in this project's cost log."""
    if not COST_LOG.exists():
        return 0.0
    spent = 0.0
    for line in COST_LOG.read_text(encoding="utf-8").splitlines():
        try:
            spent += float(json.loads(line).get("usage_usd") or 0)
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    return round(spent, 4)


class ApifyClient:
    def __init__(self, token: str | None = None, budget_usd: float = MAX_BUDGET_USD,
                 dump_raw: bool = False):
        self.token = token or os.getenv("APIFY_TOKEN", "")
        if not self.token:
            raise RuntimeError("APIFY_TOKEN is missing. Add it to .env (see .env.example).")
        self.budget_usd = budget_usd
        self.dump_raw = dump_raw
        self.session = requests.Session()

    # -- helpers ---------------------------------------------------------
    def _check_budget(self, estimated_usd: float, actor_id: str) -> None:
        spent = total_spent_usd()
        if spent + estimated_usd > self.budget_usd:
            raise BudgetExceeded(
                f"Skipping {actor_id}: spent ${spent:.2f} + estimated ${estimated_usd:.2f} "
                f"would exceed the ${self.budget_usd:.2f} budget."
            )

    def last_run(self, actor_id: str) -> dict[str, Any]:
        """Metadata (id, status, cost) of the newest run of an actor.

        We look at a few runs and take the one with the latest ``startedAt``
        instead of trusting the list order, which can lag behind a synchronous
        run that has just finished.
        """
        try:
            r = self.session.get(f"{API}/acts/{actor_id}/runs",
                                 params={"token": self.token, "limit": 10}, timeout=30)
            r.raise_for_status()
            items = r.json().get("data", {}).get("items", [])
            if not items:
                return {}
            return max(items, key=lambda d: d.get("startedAt") or "")
        except Exception as exc:                      # pragma: no cover - network
            log.warning("Could not read last run for %s: %s", actor_id, exc)
            return {}

    def _record(self, actor_id: str, run_input: dict, run_meta: dict, n_items: int) -> None:
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "actor_id": actor_id,
            "run_id": run_meta.get("id"),
            "status": run_meta.get("status"),
            "usage_usd": float(run_meta.get("usageTotalUsd") or 0.0),
            "items": n_items,
            "input": run_input,
        }
        with open(COST_LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    # -- main entry point -------------------------------------------------
    def run_actor(self, actor_id: str, run_input: dict, *, estimate_usd: float = 0.05,
                  timeout: int = 240, retries: int = 2) -> list[dict]:
        """Run an actor and return its dataset items (empty list on failure)."""
        self._check_budget(estimate_usd, actor_id)
        url = f"{API}/acts/{actor_id}/run-sync-get-dataset-items"
        last_err: Exception | None = None

        for attempt in range(1, retries + 1):
            try:
                log.info("Apify run %s (attempt %d/%d)", actor_id, attempt, retries)
                r = self.session.post(
                    url,
                    params={"token": self.token, "timeout": timeout, "format": "json"},
                    json=run_input,
                    timeout=timeout + 60,
                )
                if r.status_code >= 500:                 # transient server error
                    raise requests.HTTPError(f"{r.status_code}: {r.text[:200]}")
                if r.status_code >= 400:                 # bad input: do not retry
                    log.error("Apify rejected input for %s: %s", actor_id, r.text[:400])
                    return []
                items = r.json() or []
                meta = self.last_run(actor_id)
                self._record(actor_id, run_input, meta, len(items))
                if self.dump_raw and items:
                    # Keep the untouched actor payload for reproducibility.
                    from src.config import DATA_RAW

                    safe = actor_id.replace("~", "_").replace("/", "_")
                    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
                    out = Path(DATA_RAW) / f"raw_{safe}_{stamp}_{meta.get('id', 'run')}.json"
                    out.write_text(json.dumps(items, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
                log.info("  -> %d items, cost $%.4f", len(items), float(meta.get("usageTotalUsd") or 0))
                return items
            except (requests.RequestException, ValueError) as exc:
                last_err = exc
                log.warning("  attempt %d failed: %s", attempt, exc)
                if attempt < retries:
                    time.sleep(3 * attempt)

        log.error("Apify actor %s failed after %d attempts: %s", actor_id, retries, last_err)
        return []
