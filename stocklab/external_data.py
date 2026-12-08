"""Mirror daily OHLCV from an upstream GitHub repository.

The Ingest Agent (a multi-endpoint historical scraper with reconciliation) was
retired. Price history is now owned by a public upstream repo and pulled here
through the GitHub REST API at a *pinned commit SHA*, so every file consumed in
one run belongs to the same upstream revision. Reading via ``api.github.com``
rather than raw.githubusercontent.com matters: the latter is blocked on some
corporate proxies, while the API host is reachable both locally and in CI.

Upstream layout (water80email/stock-data-usa):

  snapshot/daily_prices.zip     one CSV per ticker, history through the snapshot
                                date. Columns: date, open, high, low, close,
                                adjusted_close. NO volume, and adjusted_close
                                may be blank ("where available").
  data/daily/YYYY-MM-DD.csv     incremental bars by US exchange session date.
                                Columns: ticker, date, open, high, low, close,
                                adjusted_close, volume.
  data/status.json              latest_closed_session, complete_sessions and
                                per-session missing tickers.

Local contract (unchanged): StockData/daily/<SYM>.{parquet,csv} with columns
date, open, high, low, close, volume, adj_close.

Two rules keep the switch non-destructive:

  * Existing local bars are never overwritten by the snapshot. The snapshot is
    used only to backfill dates *after* the local last bar, so the historical
    adjustment basis behind the already-registered strategies stays intact.
  * Incremental bars DO win on a same-date upsert: they carry volume and are the
    upstream's own correction of a partial session.
"""
from __future__ import annotations

import datetime as dt
import io
import json
import os
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from . import paths, store, timeguard, universe

REPO = "water80email/stock-data-usa"
API = f"https://api.github.com/repos/{REPO}"
SNAPSHOT_PATH = "snapshot/daily_prices.zip"
STATUS_PATH = "data/status.json"
DAILY_DIR = "data/daily"

JSON_ACCEPT = "application/vnd.github+json"
RAW_ACCEPT = "application/vnd.github.raw"

STD_COLS = ["date", "open", "high", "low", "close", "volume", "adj_close"]
SESSION_RE = re.compile(r"\d{4}-\d{2}-\d{2}\.csv\Z")

# Re-read the last few sessions every run. Upstream fills partial sessions with
# overnight retries, so an "already done" marker would silently lose those late
# bars. Upsert makes the repeat cheap and keeps the request count bounded.
DEFAULT_LOOKBACK = 5


def _headers(raw: bool) -> dict[str, str]:
    h = {"Accept": RAW_ACCEPT if raw else JSON_ACCEPT}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def _get(path: str, ref: str, raw: bool, timeout: int) -> requests.Response:
    r = requests.get(
        f"{API}/contents/{path}",
        params={"ref": ref},
        headers=_headers(raw),
        timeout=timeout,
    )
    r.raise_for_status()
    return r


def resolve_sha() -> str:
    """Pin the whole run to one upstream commit."""
    r = requests.get(f"{API}/commits/main", headers=_headers(False), timeout=30)
    r.raise_for_status()
    return r.json()["sha"]


def read_status(sha: str) -> dict[str, Any]:
    return json.loads(_get(STATUS_PATH, sha, True, 30).text)


def list_sessions(sha: str) -> list[str]:
    r = requests.get(
        f"{API}/contents/{DAILY_DIR}",
        params={"ref": sha},
        headers=_headers(False),
        timeout=30,
    )
    r.raise_for_status()
    return sorted(
        item["name"][:-4]
        for item in r.json()
        if SESSION_RE.fullmatch(item.get("name", ""))
    )


def snapshot_blob_sha(sha: str) -> str | None:
    """Cheap metadata read: tells us when the historical archive was rebuilt."""
    return _get(SNAPSHOT_PATH, sha, False, 60).json().get("sha")


def read_session(sha: str, day: str) -> pd.DataFrame:
    text = _get(f"{DAILY_DIR}/{day}.csv", sha, True, 30).text
    return pd.read_csv(io.StringIO(text))


def read_snapshot(sha: str, symbols: list[str]) -> dict[str, pd.DataFrame]:
    """Only the requested tickers are parsed; the 26 MB zip is downloaded once."""
    z = zipfile.ZipFile(io.BytesIO(_get(SNAPSHOT_PATH, sha, True, 240).content))
    by_sym = {
        Path(name).stem.upper(): name
        for name in z.namelist()
        if name.lower().endswith(".csv")
    }
    out: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        name = by_sym.get(sym)
        if not name:
            continue
        try:
            out[sym] = normalize(pd.read_csv(io.BytesIO(z.read(name))), with_volume=False)
        except Exception:  # noqa: BLE001 - one corrupt member must not kill the run
            continue
    return out


def normalize(df: pd.DataFrame, with_volume: bool) -> pd.DataFrame:
    """Upstream columns -> the local storage contract.

    ``adjusted_close`` is the provider-adjusted series. When it is blank (the
    snapshot explicitly preserves missing fields) fall back to raw close, which
    is also what the incremental feed reports before any later corporate action.
    """
    src = df.copy()
    src.columns = [str(c).strip().lower() for c in src.columns]
    out = pd.DataFrame(index=src.index)
    out["date"] = pd.to_datetime(src["date"], errors="coerce").dt.normalize()
    for col in ("open", "high", "low", "close"):
        out[col] = pd.to_numeric(src[col], errors="coerce") if col in src else np.nan
    adj = (
        pd.to_numeric(src["adjusted_close"], errors="coerce")
        if "adjusted_close" in src
        else pd.Series(np.nan, index=src.index)
    )
    out["adj_close"] = adj.fillna(out["close"])
    out["volume"] = (
        pd.to_numeric(src["volume"], errors="coerce")
        if with_volume and "volume" in src
        else np.nan
    )
    out = out[out["date"].notna() & out["close"].notna() & (out["close"] > 0)]
    out = out[STD_COLS].drop_duplicates(subset="date", keep="last")
    return out.sort_values("date").reset_index(drop=True)


def target_symbols() -> list[str]:
    """Already-stored frames plus every symbol the live system needs.

    In CI only the gitignore whitelist is present, so the monitored set would be
    the whole answer - except that the volatility agent scores a pool of ~550
    candidates and a pooled model calibrated on 43 low-volatility names is not
    the model that was measured. Those frames are fetched but deliberately NOT
    whitelisted in .gitignore: they are inputs, not artifacts, and re-deriving
    them from the upstream snapshot is cheaper than storing 46 MB of CSV in git.
    """
    local = {p.stem for p in paths.DAILY_DIR.glob("*.parquet")}
    wanted = set(local) | set(universe.tracked_symbols())
    try:
        from . import volagent

        cfg = volagent.config()
        if str(cfg.get("universe")) == "batch":
            from . import batch

            wanted |= set(batch.load_candidates())
    except Exception:  # noqa: BLE001 - a vol-agent misconfig must not stop pricing
        pass
    return sorted(wanted)


def _read_state() -> dict[str, Any]:
    if paths.SYNC_STATE.exists():
        try:
            return json.loads(paths.SYNC_STATE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return {}


def _write_state(state: dict[str, Any]) -> None:
    paths.SYNC_DIR.mkdir(parents=True, exist_ok=True)
    paths.SYNC_STATE.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")


def due_guard(status: dict[str, Any], now: dt.datetime | None = None) -> tuple[bool, str]:
    """Lower bound: eight hours after the 16:00 ET close of the latest session.

    Deliberately has no upper bound. GitHub scheduled runs are routinely delayed
    by hours, and a catch-up sync is still useful; correctness comes from the
    pinned SHA + upsert, not from a tight clock window. This is the same
    "schedule decides when, state decides whether" rule the signal guard uses.
    """
    if timeguard.bypassed():
        return True, "guard bypassed by STOCKLAB_SKIP_GUARD"
    now = now or dt.datetime.now(dt.timezone.utc)
    latest = status.get("latest_closed_session")
    if not latest:
        return True, "upstream published no closed session yet"
    try:
        day = dt.date.fromisoformat(latest)
    except ValueError:
        return True, f"unparseable latest_closed_session={latest!r}"
    close_et = dt.datetime.combine(day, dt.time(16, 0), tzinfo=timeguard.ET)
    due = (close_et + dt.timedelta(hours=8)).astimezone(dt.timezone.utc)
    if now < due:
        return False, (
            f"too early for session {day}: due {due:%Y-%m-%d %H:%M} UTC "
            f"(8h after 16:00 ET close), now {now:%Y-%m-%d %H:%M} UTC"
        )
    return True, f"session {day} due {due:%Y-%m-%d %H:%M} UTC, now {now:%Y-%m-%d %H:%M} UTC"


def sync(
    sha: str | None = None,
    lookback: int = DEFAULT_LOOKBACK,
    force: bool = False,
    dry_run: bool = False,
    now: dt.datetime | None = None,
) -> dict[str, Any]:
    """Bring local daily frames up to the pinned upstream revision."""
    paths.ensure_dirs()
    sha = sha or resolve_sha()
    status = read_status(sha)
    sessions = list_sessions(sha)
    recent = sessions[-lookback:] if lookback and lookback > 0 else sessions

    ok, reason = due_guard(status, now)
    if not ok and not force:
        return {"skipped": True, "reason": reason, "source_sha": sha, "sessions": recent}

    state = _read_state()
    blob = snapshot_blob_sha(sha)
    symbols = target_symbols()
    missing_frames = [s for s in symbols if not paths.daily_parquet(s).exists()]
    need_bootstrap = force or state.get("snapshot_blob_sha") != blob or bool(missing_frames)
    snapshot = read_snapshot(sha, symbols) if need_bootstrap else {}

    # Incremental bars, grouped by ticker. Later files win on duplicate dates.
    incremental: dict[str, list[pd.DataFrame]] = {}
    for day in recent:
        try:
            frame = read_session(sha, day)
        except Exception as exc:  # noqa: BLE001 - one bad session must not kill the run
            store.log_line(f"sync-data {day}: FAILED {type(exc).__name__}: {exc}")
            continue
        if "ticker" not in frame.columns:
            continue
        for sym, group in frame.groupby(frame["ticker"].astype(str).str.upper()):
            incremental.setdefault(str(sym), []).append(normalize(group, with_volume=True))

    updated: list[str] = []
    metas: dict[str, dict[str, Any]] = {}
    bars_added = 0
    failed: dict[str, str] = {}
    for idx, sym in enumerate(symbols, 1):
        if idx % 50 == 0:
            store.log_line(f"sync-data progress {idx}/{len(symbols)} updated={len(updated)}")
        try:
            local = store.read_daily(sym)
            last = local["date"].max() if len(local) else None
            additions: list[pd.DataFrame] = []
            if sym in snapshot:
                backfill = snapshot[sym]
                if last is not None:
                    backfill = backfill[backfill["date"] > last]
                if len(backfill):
                    additions.append(backfill)
            additions.extend(incremental.get(sym, []))
            if not additions:
                continue
            incoming = pd.concat(additions, ignore_index=True)
            combined = pd.concat([local, incoming], ignore_index=True)
            combined["date"] = pd.to_datetime(combined["date"], errors="coerce").dt.normalize()
            for col in ("open", "high", "low", "close", "volume", "adj_close"):
                combined[col] = pd.to_numeric(combined[col], errors="coerce")
            before = len(local)
            combined = (
                combined.drop_duplicates(subset="date", keep="last")
                .sort_values("date")
                .reset_index(drop=True)
            )
            if len(combined) == before and combined.equals(local.reset_index(drop=True)):
                continue
            if not dry_run:
                # Skip the per-symbol manifest round-trip; provenance is
                # flushed once at the end. With ~550 symbols that removes
                # hundreds of full JSON rewrites (minutes on Windows runners).
                store.write_daily(sym, combined)
                metas[sym] = {
                    "source": "external_sync",
                    "repo": REPO,
                    "source_sha": sha[:12],
                    "snapshot_backfill": sym in snapshot,
                    "rows": len(combined),
                    "last": combined["date"].iloc[-1].date().isoformat(),
                }
            bars_added += max(0, len(combined) - before)
            updated.append(sym)
        except Exception as exc:  # noqa: BLE001
            failed[sym] = f"{type(exc).__name__}: {exc}"

    if not dry_run and metas:
        store.update_manifest_many(metas)

    result = {
        "skipped": False,
        "reason": reason,
        "source_repo": REPO,
        "source_sha": sha,
        "snapshot_blob_sha": blob,
        "bootstrap": need_bootstrap,
        "latest_closed_session": status.get("latest_closed_session"),
        "sessions_read": recent,
        "symbols_targeted": len(symbols),
        "symbols_updated": len(updated),
        "bars_added": bars_added,
        "updated": updated[:20],
        "failed": failed,
        "dry_run": dry_run,
        "synced_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    if not dry_run:
        result["sessions_done"] = recent
        result["bars_added_total"] = state.get("bars_added_total", 0) + bars_added
        _write_state({**state, **result})
    store.log_line(
        f"sync-data sha={sha[:8]} sessions={recent[-1] if recent else 'none'} "
        f"bootstrap={need_bootstrap} updated={len(updated)} bars={bars_added} failed={len(failed)}"
    )
    return result
