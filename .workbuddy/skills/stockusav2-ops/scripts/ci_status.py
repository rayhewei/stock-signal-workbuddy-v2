#!/usr/bin/env python3
"""Quick CI health check for the StockUsaV2 signal workflows.

Run from the repo root (or anywhere; the repo root is derived from this file):

    python .workbuddy/skills/stockusav2-ops/scripts/ci_status.py
    python .workbuddy/skills/stockusav2-ops/scripts/ci_status.py --limit 40
    python .workbuddy/skills/stockusav2-ops/scripts/ci_status.py --logs 44450809162

A green scheduled run whose "Generate and send" step takes 0-2 seconds is the
signature of the guard silently skipping work (see references/incidents.md).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO = "rayhewei/stock-signal-workbuddy-v2"
API = f"https://api.github.com/repos/{REPO}"
ROOT = Path(__file__).resolve().parents[4]
PAT_FILE = ROOT / ".gh_pat.tmp"
SIGNAL_DIR = ROOT / "StockData" / "signals"
# The replay workflow names its step differently from the two scheduled runs.
STEP_PREFIX = ("Generate and", "Replay skipped")
LOG_KEYS = (
    "guard[", "session=", "slack=", "Traceback", "Error", "outside window",
    "No signal changes", "files changed", "create mode", "skipped",
    "too early", "replayed", "backfilled", "catch_up", "days_checked",
)


def headers() -> dict[str, str]:
    if not PAT_FILE.exists():
        raise SystemExit(f"PAT not found: {PAT_FILE}")
    pat = PAT_FILE.read_text(encoding="utf-8").strip()
    return {
        "Authorization": f"Bearer {pat}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "stocklab-check",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def get(path: str):
    req = urllib.request.Request(API + path, headers=headers())
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def job_log(job_id: int) -> str:
    """Fetch a job log, following the Azure SAS redirect WITHOUT auth headers."""
    opener = urllib.request.build_opener(NoRedirect)
    req = urllib.request.Request(f"{API}/actions/jobs/{job_id}/logs", headers=headers())
    try:
        with opener.open(req, timeout=60) as r:
            url = r.headers.get("Location")
    except urllib.error.HTTPError as e:
        url = e.headers.get("Location")
    if not url:
        return "(no redirect / log unavailable)"
    try:
        with urllib.request.urlopen(
            urllib.request.Request(url, headers={"User-Agent": "stocklab-check"}),
            timeout=90,
        ) as r:
            return r.read().decode("utf-8", "replace")
    except Exception as e:  # noqa: BLE001 - diagnostic tool
        return f"(log fetch failed: {type(e).__name__}: {e})"


def local_artifacts() -> None:
    print("=== local signal artifacts ===")
    if not SIGNAL_DIR.exists():
        print("  (StockData/signals/ missing)")
        return
    days = sorted(
        p.stem for p in SIGNAL_DIR.glob("*.json")
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", p.stem)
    )
    markers = sorted(p.name for p in (SIGNAL_DIR / "_runs").glob("*.json")) \
        if (SIGNAL_DIR / "_runs").exists() else []
    print(f"  count={len(days)}  latest={days[-1] if days else '(none)'}")
    print(f"  run markers={len(markers)}  latest={markers[-1] if markers else '(none)'}")


def workflows() -> None:
    print("\n=== workflows ===")
    for w in get("/actions/workflows")["workflows"]:
        print(f"  {w['name']:22s} state={w['state']:10s} id={w['id']}  {w['path']}")


def runs(limit: int) -> None:
    print(f"\n=== recent signal runs (last {limit} runs scanned) ===")
    data = get(f"/actions/runs?per_page={limit}")["workflow_runs"]
    rows = []
    for r in data:
        if not r["name"].startswith("signal"):
            continue
        secs = None
        for j in get(f"/actions/runs/{r['id']}/jobs")["jobs"]:
            s = next((x for x in j["steps"] if x["name"].startswith(STEP_PREFIX)), None)
            if not s or not s.get("completed_at") or not s.get("started_at"):
                continue
            a = dt.datetime.fromisoformat(s["started_at"].replace("Z", "+00:00"))
            b = dt.datetime.fromisoformat(s["completed_at"].replace("Z", "+00:00"))
            secs = (b - a).total_seconds()
        flag = "  <-- NO-OP?" if secs is not None and secs <= 5 and r["conclusion"] == "success" else ""
        dur = "n/a" if secs is None else f"{secs:5.1f}s"
        rows.append((r["created_at"], r["name"], r["event"], dur,
                     str(r["conclusion"]), r["id"], flag))
    for x in sorted(rows, reverse=True):
        print(f"  {x[0]}  {x[1]:18s} {x[2]:17s} step={x[3]}  {x[4]:10s} id={x[5]}{x[6]}")
    print(f"  total signal runs: {len(rows)}")
    noop = sum(1 for x in rows if x[6])
    if noop:
        print(f"  *** {noop} run(s) look like silent guard skips; check with --logs <id>")


def logs(run_id: int) -> None:
    print(f"\n=== run {run_id} ===")
    for j in get(f"/actions/runs/{run_id}/jobs")["jobs"]:
        print(f"  job: {j['name']}  {j['status']} / {j['conclusion']}")
        for s in j["steps"]:
            print(f"    {s['number']}. {s['name'][:48]:48s} {s['conclusion']}")
        log = job_log(j["id"])
        print("    --- key lines ---")
        found = 0
        for line in log.splitlines():
            if any(k in line for k in LOG_KEYS):
                print("    ", re.sub(r"^\S+\s+", "", line)[:240])
                found += 1
                if found >= 60:
                    break
        if not found:
            print("     (none)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=30, help="runs to scan (max 100)")
    ap.add_argument("--logs", type=int, metavar="RUN_ID", help="dump filtered logs for one run")
    ap.add_argument("--local-only", action="store_true", help="skip all API calls")
    args = ap.parse_args()

    local_artifacts()
    if args.local_only:
        return
    try:
        if args.logs:
            logs(args.logs)
        else:
            workflows()
            runs(min(max(args.limit, 1), 100))
    except urllib.error.HTTPError as e:
        print(f"\nGitHub API error: HTTP {e.code} {e.reason}", file=sys.stderr)
        print(e.read().decode("utf-8", "replace")[:400], file=sys.stderr)
        raise SystemExit(1)
    except Exception as e:  # noqa: BLE001 - diagnostic tool
        print(f"\nRequest failed: {type(e).__name__}: {e}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
