"""HTTP layer: rotating user agents, bounded retries, per-host politeness.

Every public market-data endpoint used here rate limits aggressively. A single
blocked IP must never take the pipeline down, so all fetching goes through this
module and every source is independently fallible.
"""
from __future__ import annotations

import random
import threading
import time
from typing import Any

import requests

UA_POOL = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:125.0) Gecko/20100101 Firefox/125.0",
]

_LAST_CALL: dict[str, float] = {}
_LOCK = threading.Lock()
MIN_GAP = {"default": 0.35}


def _throttle(host: str) -> None:
    with _LOCK:
        gap = MIN_GAP.get(host, MIN_GAP["default"])
        elapsed = time.monotonic() - _LAST_CALL.get(host, 0.0)
        if elapsed < gap:
            time.sleep(gap - elapsed)
        _LAST_CALL[host] = time.monotonic()


def get(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 25,
    retries: int = 3,
    expect_json: bool = True,
) -> Any:
    """GET with retry/backoff. Returns parsed JSON or raw text. Raises on final failure."""
    host = url.split("/")[2]
    last_err: Exception | None = None

    for attempt in range(retries):
        _throttle(host)
        hdrs = {
            "User-Agent": random.choice(UA_POOL),
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9",
            "Connection": "keep-alive",
        }
        if headers:
            hdrs.update(headers)
        try:
            resp = requests.get(url, params=params, headers=hdrs, timeout=timeout)
            if resp.status_code == 429 or resp.status_code >= 500:
                raise requests.HTTPError(f"HTTP {resp.status_code}")
            resp.raise_for_status()
            body = resp.text
            if not expect_json:
                return body
            # Some endpoints (notably Yahoo) return HTML interstitials with 200.
            stripped = body.lstrip()
            if stripped.startswith("<"):
                raise ValueError("non-JSON payload (bot challenge)")
            return resp.json()
        except Exception as exc:  # noqa: BLE001 - we genuinely want all of them
            last_err = exc
            sleep_for = (2 ** attempt) * 1.5 + random.uniform(0, 0.8)
            if attempt < retries - 1:
                time.sleep(sleep_for)

    raise RuntimeError(f"GET failed after {retries} attempts: {url} ({last_err})")
