"""Filesystem layout. Single source of truth for every path in the project."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("STOCKLAB_DATA_DIR", ROOT / "StockData"))
CONFIG_DIR = ROOT / "config"
REPORT_DIR = DATA_DIR / "_reports"
CACHE_DIR = DATA_DIR / "_cache"

DAILY_DIR = DATA_DIR / "daily"
INTRADAY_DIR = DATA_DIR / "intraday"
QUOTE_DIR = DATA_DIR / "quotes"
SIGNAL_DIR = DATA_DIR / "signals"
# Volatility-agent decisions. Kept out of SIGNAL_DIR because evolution globs
# SIGNAL_DIR/*.json expecting stance payloads.
VOL_DIR = DATA_DIR / "vol"
# (trading day, session) idempotency markers live in a *subdirectory* on
# purpose: evolution._load_signal_logs() globs SIGNAL_DIR/*.json and must never
# mistake a marker for a published signal payload.
RUN_DIR = SIGNAL_DIR / "_runs"
# Upstream data-mirror checkpoints. Committed so the next scheduled run knows
# which upstream snapshot it already backfilled from.
SYNC_DIR = DATA_DIR / "_sync"
SYNC_STATE = SYNC_DIR / "state.json"

MANIFEST = DATA_DIR / "manifest.json"
REGISTRY = CONFIG_DIR / "strategy_registry.json"


def ensure_dirs() -> None:
    for d in (DATA_DIR, DAILY_DIR, INTRADAY_DIR, QUOTE_DIR, SIGNAL_DIR, RUN_DIR, SYNC_DIR,
              VOL_DIR, REPORT_DIR, CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)


def daily_parquet(symbol: str) -> Path:
    return DAILY_DIR / f"{symbol}.parquet"


def daily_csv(symbol: str) -> Path:
    return DAILY_DIR / f"{symbol}.csv"


def intraday_path(symbol: str, day: str) -> Path:
    return INTRADAY_DIR / f"{symbol}_{day}.parquet"


def quote_path(symbol: str) -> Path:
    return QUOTE_DIR / f"{symbol}.json"


def vol_archive(day: str) -> Path:
    return VOL_DIR / f"{day}.json"
