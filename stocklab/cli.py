"""Command line interface. Every GitHub Actions workflow calls this."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import numpy as np
import pandas as pd

from . import evolution, external_data, paths, research, signals, store, universe


def cmd_sync_data(args: argparse.Namespace) -> dict[str, Any]:
    """Mirror the upstream price repository into StockData/daily.

    Replaces the retired Ingest Agent. The earnings-calendar refresh that used
    to ride along with the ingest job is now a separate step in the same
    workflow - it is a report-date calendar, not price history.
    """
    return external_data.sync(
        sha=args.sha,
        lookback=args.lookback,
        force=args.force,
        dry_run=args.dry_run,
    )


def cmd_calendar(args: argparse.Namespace) -> dict[str, Any]:
    """Standalone refresh of the earnings blackout calendar."""
    from . import earnings

    syms = args.symbols or universe.tracked_symbols()
    out = earnings.refresh_calendar(syms)
    store.log_line(f"calendar: {out.get('status')} days={out.get('days_scanned')} symbols={len(out.get('symbols') or [])}")
    return out


def cmd_calendar_history(args: argparse.Namespace) -> dict[str, Any]:
    """Backfill historical report dates so research can mirror the live gate."""
    from . import batch, earnings

    if args.symbols:
        syms = args.symbols
    else:
        syms = sorted(set(batch.load_candidates()) | set(universe.tracked_symbols()))
    out = earnings.refresh_history(syms, start=args.start, end=args.end, workers=args.workers)
    store.log_line(
        f"calendar-history: days_new={out.get('days_new')} total={out.get('total_days_scanned')} "
        f"failed={len(out.get('days_failed') or [])} symbols={len(out.get('symbols') or [])}"
    )
    return out


def cmd_verify(args: argparse.Namespace) -> dict[str, Any]:
    """Data integrity gate. A bad bar silently poisons every downstream decision."""
    syms = args.symbols or store.available_symbols()
    report: dict[str, Any] = {}
    for s in syms:
        df = store.read_daily(s)
        if df.empty:
            report[s] = {"status": "missing"}
            continue
        ret = df["adj_close"].pct_change()
        gaps = df["date"].diff().dt.days
        issues = []
        if df["date"].duplicated().any():
            issues.append("duplicate_dates")
        if (ret.abs() > 0.6).any():
            issues.append(f"extreme_bar:{ret.abs().max():.2f}")
        if (df[["open", "high", "low", "close"]] <= 0).any().any():
            issues.append("non_positive_price")
        if ((df["high"] < df["low"])).sum() > 0:
            issues.append("high_below_low")
        if gaps.max() > 10:
            issues.append(f"gap_days:{int(gaps.max())}")
        report[s] = {
            "status": "ok" if not issues else "warn",
            "rows": int(len(df)),
            "first": df["date"].iloc[0].date().isoformat(),
            "last": df["date"].iloc[-1].date().isoformat(),
            "max_abs_daily_return": round(float(ret.abs().max()), 4),
            "issues": issues,
        }
    bad = {k: v for k, v in report.items() if v.get("status") != "ok"}
    store.log_line(f"verify: {len(report) - len(bad)}/{len(report)} clean")
    for k, v in bad.items():
        store.log_line(f"  {k}: {v.get('issues')}")
    return report


def cmd_research(args: argparse.Namespace) -> dict[str, Any]:
    settings = research.load_settings()
    syms = args.symbols or universe.active_symbols()
    results = research.research_all(syms, settings)
    reg = research.build_registry(results)
    store.write_registry(reg)
    paths.ensure_dirs()
    out = paths.REPORT_DIR / "research_latest.json"
    out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    qualified = [s for s, r in results.items() if r.get("qualified")]
    store.log_line(f"research: {len(qualified)}/{len(results)} qualified -> {sorted(qualified)}")
    return {"qualified": qualified, "results": results}


def cmd_signal(args: argparse.Namespace) -> dict[str, Any]:
    settings = research.load_settings()
    guarded = getattr(args, "guard", False)
    day = None
    if guarded:
        from . import timeguard

        now = timeguard.now_et()
        ok, reason = timeguard.guard(args.session, now=now)
        store.log_line(f"guard[{args.session}]: {reason}")
        if not ok:
            return {"skipped": True, "reason": reason, "session": args.session}
        day = timeguard.trading_day_for_run(now)
        # Both DST cron entries fire every day and the clock guard no longer
        # filters one out, so the marker is what prevents a duplicate DM.
        # Manual dispatch bypasses this check (and rewrites the marker below).
        if not timeguard.bypassed() and store.has_session_run(day.isoformat(), args.session):
            reason = f"already ran {args.session} for trading day {day}"
            store.log_line(f"guard[{args.session}]: {reason}")
            return {
                "skipped": True,
                "reason": reason,
                "session": args.session,
                "trading_day_et": day.isoformat(),
            }
    result = signals.run(
        args.session, settings,
        refresh=not args.no_refresh, dry_run=args.dry_run, day=day,
    )
    if guarded and not args.dry_run and not result.get("reason"):
        # `reason` is only set on the empty-registry early return; do not mark a
        # run that never produced signals, so it can be retried.
        store.mark_session_run(day.isoformat(), args.session, result)
    return result


def cmd_catchup(args: argparse.Namespace) -> dict[str, Any]:
    """Replay post-close sessions the scheduler skipped before their lower bound."""
    from . import catchup

    return catchup.run(days=args.days, dry_run=args.dry_run)


def cmd_vol_signal(args: argparse.Namespace) -> dict[str, Any]:
    """Volatility agent: who is about to move >= 15%, how soon, how big.

    Runs on the morning after the close, once ``sync-data`` has landed the
    settled bar. With ``--guard`` the run is attributed to the last CLOSED
    trading day, and that day is passed to the agent as a *data-readiness
    contract*: if the wide candidate pool or the newest bar has not landed, the
    agent refuses to score and takes no idempotency slot, so the real bar can
    still be scored on a later run. Idempotency itself lives in
    ``volagent.run`` (marker OR committed archive, both keyed on the data's
    own ``as_of``), because only the agent knows which bars it actually saw.
    """
    from . import volagent

    settings = research.load_settings()
    day = None
    if args.guard:
        from . import timeguard

        now = timeguard.now_et()
        day = timeguard.last_closed_trading_day(now)
        store.log_line(f"guard[vol]: attributed to trading day {day} "
                       f"(now {now:%Y-%m-%d %H:%M} ET)")
    result = volagent.run(
        dry_run=args.dry_run, settings=settings, day=day,
        send=not getattr(args, "no_send", False),
        expect_day=day, guard=args.guard,
    )
    if args.guard and not args.dry_run and not result.get("skipped"):
        # Bind the marker to the DATA day - the same key the archive is filed
        # under. The calendar-attributed day used to disagree with ``as_of``:
        # a stale run then consumed the slot for a bar that had not arrived.
        as_of = str(result.get("as_of") or "")[:10]
        if as_of:
            store.mark_session_run(as_of, "vol",
                                   {"alerts": len(result.get("alerts") or [])})
    return result


def cmd_vol_backtest(args: argparse.Namespace) -> dict[str, Any]:
    """Re-measure the shipped rule out of sample (no tuning, no live calls)."""
    from . import volagent

    settings = research.load_settings()
    cfg = volagent.config(settings)
    syms = args.symbols or volagent.universe_symbols(cfg)
    panel = volagent.build_panel(syms, cfg)
    oos = volagent.walk_forward(panel, cfg)
    ev = volagent.rolling_evaluation(oos, cfg)
    paths.ensure_dirs()
    (paths.REPORT_DIR / "vol_agent_backtest.json").write_text(
        json.dumps(ev, indent=2, default=str), encoding="utf-8")
    t = ev.get("tiers") or {}
    store.log_line(
        f"vol-backtest: symbols={len(syms)} rows={t.get('eval_rows')} calls={t.get('n_called')} "
        f"precision={t.get('precision')} lb={t.get('wilson_lb')} target_met={t.get('target_met')}"
    )
    return ev


def cmd_evolve(args: argparse.Namespace) -> dict[str, Any]:
    settings = research.load_settings()
    out = evolution.run(settings)
    paths.ensure_dirs()
    (paths.REPORT_DIR / "evolution_latest.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    return out


def cmd_screen(args: argparse.Namespace) -> dict[str, Any]:
    from . import batch

    return batch.screen()


def cmd_batch_research(args: argparse.Namespace) -> dict[str, Any]:
    from . import batch

    return batch.research_batch(limit=args.limit, promote=not args.no_promote)


def cmd_discover(args: argparse.Namespace) -> dict[str, Any]:
    from . import discovery

    return discovery.discover(
        symbols=args.symbols,
        seed=args.seed if args.seed is not None else discovery.DEFAULT_SEED,
        n_two_way=args.two_way,
        n_three_way=args.three_way,
        q=args.q if args.q is not None else discovery.FDR_Q,
        register=not args.no_register,
    )


def cmd_sync_ignore(args: argparse.Namespace) -> dict[str, Any]:
    """Regenerate the StockData/daily whitelist in .gitignore from the registry."""
    from . import store

    gi = paths.ROOT / ".gitignore"
    text = gi.read_text(encoding="utf-8")
    start = text.index("StockData/daily/*")
    head = text[:start]
    reg = store.read_registry()
    monitored = set(
        s for s, e in (reg.get("symbols") or {}).items() if e.get("status") in {"active", "watch"}
    )
    # Shadow rules die without bars, so their symbols need tracked data even
    # though they are not part of the live universe yet.
    monitored.update(universe.shadow_symbols())
    # Benchmark frames (SPY) power the cross-sectional features of every
    # tracked name, so they are tracked data too - just never signalled.
    monitored.update(universe.BENCHMARK_SYMBOLS)
    monitored = sorted(monitored)
    lines = ["StockData/daily/*\n"]
    for s in monitored:
        lines.append(f"!StockData/daily/{s}.parquet\n")
        lines.append(f"!StockData/daily/{s}.csv\n")
    gi.write_text(head + "".join(lines), encoding="utf-8")
    return {"monitored": monitored, "gitignore_updated": True}


def cmd_status(args: argparse.Namespace) -> dict[str, Any]:
    reg = store.read_registry()
    man = store.read_manifest()
    rows = []
    for sym, e in (reg.get("symbols") or {}).items():
        oos = e.get("oos") or {}
        rows.append(
            {
                "symbol": sym,
                "status": e.get("status"),
                "strategy": e.get("strategy"),
                "oos_precision": oos.get("precision"),
                "n": oos.get("n"),
                "wilson_lb": oos.get("wilson_lb"),
                "lift": e.get("lift"),
                "verdict": e.get("verdict"),
            }
        )
    df = pd.DataFrame(rows).sort_values("symbol") if rows else pd.DataFrame()
    if not df.empty:
        print(df.to_string(index=False))
    print(f"\ndataset freshness: {len(man.get('symbols', {}))} symbols in manifest")
    return {"symbols": rows}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="stocklab", description="US equity signal research and monitoring")
    sub = p.add_subparsers(dest="cmd", required=True)

    psd = sub.add_parser("sync-data", help="mirror daily OHLCV from the upstream GitHub price repository")
    psd.add_argument("--sha", default=None, help="pin to an upstream commit SHA (default: main HEAD)")
    psd.add_argument("--lookback", type=int, default=external_data.DEFAULT_LOOKBACK,
                     help="recent upstream sessions to re-read (partial sessions fill overnight)")
    psd.add_argument("--force", action="store_true",
                     help="ignore the 8h-after-close lower bound and force a snapshot backfill")
    psd.add_argument("--dry-run", action="store_true", help="compute changes without writing")
    psd.set_defaults(func=cmd_sync_data)

    pc = sub.add_parser("calendar", help="refresh the earnings blackout calendar (tracked symbols)")
    pc.add_argument("--symbols", nargs="*")
    pc.set_defaults(func=cmd_calendar)

    pch = sub.add_parser("calendar-history", help="backfill report dates since 2021 (research mirror)")
    pch.add_argument("--symbols", nargs="*")
    pch.add_argument("--start", default="2021-01-04")
    pch.add_argument("--end", default=None)
    pch.add_argument("--workers", type=int, default=3)
    pch.set_defaults(func=cmd_calendar_history)

    pv = sub.add_parser("verify", help="data integrity checks")
    pv.add_argument("--symbols", nargs="*")
    pv.set_defaults(func=cmd_verify)

    pr = sub.add_parser("research", help="run walk-forward strategy research")
    pr.add_argument("--symbols", nargs="*")
    pr.set_defaults(func=cmd_research)

    ps = sub.add_parser("signal", help="generate and send signals")
    ps.add_argument("--session", choices=["preclose", "postclose"], required=True)
    ps.add_argument("--dry-run", action="store_true")
    ps.add_argument("--no-refresh", action="store_true")
    ps.add_argument("--guard", action="store_true", help="attribute the run to a trading day and skip duplicate (day, session) runs")
    ps.set_defaults(func=cmd_signal)

    pcu = sub.add_parser("catch-up", help="replay post-close sessions a too-early scheduled run skipped")
    pcu.add_argument("--days", type=int, default=1, help="recent closed trading days to check (1-4)")
    pcu.add_argument("--dry-run", action="store_true", help="report the plan without writing markers or sending Slack")
    pcu.set_defaults(func=cmd_catchup)

    pvs = sub.add_parser("vol-signal", help="volatility agent: who moves >=15% next, how soon, how big")
    pvs.add_argument("--dry-run", action="store_true", help="score and print without writing or DMs")
    pvs.add_argument("--no-send", action="store_true",
                     help="write the artifacts but skip the Slack DM (local verification)")
    pvs.add_argument("--guard", action="store_true",
                     help="attribute the run to a trading day and skip a duplicate (day, vol) run")
    pvs.set_defaults(func=cmd_vol_signal)

    pvb = sub.add_parser("vol-backtest", help="re-measure the volatility rule out of sample")
    pvb.add_argument("--symbols", nargs="*")
    pvb.set_defaults(func=cmd_vol_backtest)

    pe = sub.add_parser("evolve", help="audit live performance and scout new symbols")
    pe.set_defaults(func=cmd_evolve)

    psc = sub.add_parser("screen", help="feasibility screen of batch candidates (local data)")
    psc.set_defaults(func=cmd_screen)

    pbr = sub.add_parser("batch-research", help="full research over screened candidates (checkpointed)")
    pbr.add_argument("--limit", type=int, default=None)
    pbr.add_argument("--no-promote", action="store_true")
    pbr.set_defaults(func=cmd_batch_research)

    psi = sub.add_parser("sync-ignore", help="regenerate the daily-data gitignore whitelist from the registry")
    psi.set_defaults(func=cmd_sync_ignore)

    pd_ = sub.add_parser("discover", help="autonomous strategy discovery over the composition space")
    pd_.add_argument("--symbols", nargs="*")
    pd_.add_argument("--seed", type=int, default=None)
    pd_.add_argument("--two-way", type=int, default=216, dest="two_way")
    pd_.add_argument("--three-way", type=int, default=864, dest="three_way")
    pd_.add_argument("--q", type=float, default=None, help="Benjamini-Hochberg FDR level")
    pd_.add_argument("--no-register", action="store_true", help="report only, do not register shadows")
    pd_.set_defaults(func=cmd_discover)

    pst = sub.add_parser("status", help="show registry")
    pst.set_defaults(func=cmd_status)

    args = p.parse_args(argv)
    result = args.func(args)
    if args.cmd in {"sync-data", "verify", "simulate", "calendar", "calendar-history", "catch-up"}:
        print(json.dumps(result, indent=2, default=str)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
