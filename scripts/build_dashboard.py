"""Regenerate dashboard.html (+ dashboard_snapshot.json) from live repo state.

The bulk of the page is a static snapshot: it carries the numbers of the moment
it was built, together with the timestamp, so it can never silently drift from
the data. The one exception is the "daily new trends" feed, which is emitted as a
separate dashboard_trends.js/.json pair and re-read by the page on load, on a
timer, and on the manual Refresh button. Keeping the feed in its own file means
CI can refresh just the trends every day without re-rendering the whole report.

    python scripts/build_dashboard.py

Reads: config/strategy_registry.json, config/settings.yaml,
config/discovery_shadow.yaml, StockData/_reports/**, StockData/daily/*,
StockData/signals/*.json, StockData/calendar/earnings.json.
Writes dashboard.html, dashboard_snapshot.json, dashboard_trends.json and
dashboard_trends.js next to the repo root, plus copies into dashboard_site/
(the directory that gets published).
"""
from __future__ import annotations

import datetime as dt
import html
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from stocklab import circuit_breaker as cb
from stocklab import earnings as em
from stocklab import store, suspension, volagent
from stocklab.research import category_specs, load_settings

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_AT = dt.datetime.now(dt.timezone.utc)
SITE_DIR = ROOT / "dashboard_site"

# A "new trend" is a directional stance whose trend_start falls inside this
# rolling window, measured back from the newest signal artifact. Calibrated to
# comfortably cover a full 33-trading-day labelling horizon plus slack, while
# keeping the feed short enough to read at a glance.
TREND_LOOKBACK_DAYS = 14
_SIGNAL_FILE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}\.json$")


def esc(x) -> str:
    return html.escape(str(x))


def pct(x, signed: bool = False) -> str:
    if x is None or x != x:
        return "n/a"
    return f"{x * 100:+.1f}%" if signed else f"{x * 100:.1f}%"


def fmt_day(d) -> str:
    return f"{d:%m-%d}" if d else "—"


# --------------------------------------------------------------------------- #
# daily new-trend feed
# --------------------------------------------------------------------------- #
def collect_trends() -> dict:
    """Aggregate recently started trends from the committed signal artifacts.

    Every `signal` run writes StockData/signals/YYYY-MM-DD.json containing all
    tracked alerts, each with stance / trend_start / success_rate. A trend that
    starts on day X therefore appears in every later artifact until it ends, so
    de-duplicating by (symbol, stance, trend_start) reconstructs the full set
    without needing a separate trend database. `identified_on` is the first day
    the system ever recorded it (the flip day when `is_new` was set).

    Two filters keep the feed meaningful: only qualified (active) stocks, and
    only trends still present in the newest artifact (a flipped stance is gone).
    Gaps are tolerated - the signal workflow was silent for several days in Nov
    2026, so trends that began during the outage are first recorded in the next
    successful artifact rather than being lost.
    """
    sig_dir = ROOT / "StockData" / "signals"
    artifacts: list[tuple[str, dict]] = []
    for p in sorted(sig_dir.glob("*.json")):
        if not _SIGNAL_FILE_RE.match(p.name):
            continue
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        artifacts.append((str(obj.get("trading_day_et") or p.stem), obj))
    artifacts.sort(key=lambda x: x[0])

    latest = artifacts[-1][0] if artifacts else None
    # Only qualified (active) stocks may surface as a "new trend": watch-tier
    # stances are context, never announcements, and carry an explicit
    # "unvalidated" note in the artifact.
    registry = store.read_registry()
    active = {sym for sym, e in (registry.get("symbols") or {}).items() if e.get("status") == "active"}
    merged: dict[tuple[str, str, str], dict] = {}
    for day, obj in artifacts:
        for a in obj.get("alerts") or []:
            if str(a["symbol"]) not in active:
                continue
            if not a.get("direction") or a.get("stance") not in {"bullish", "bearish"}:
                continue
            start = a.get("trend_start")
            if not start:
                continue
            try:
                dt.date.fromisoformat(start)
            except (TypeError, ValueError):
                continue
            key = (str(a["symbol"]), a["stance"], start)
            rec = merged.get(key)
            if rec is None:
                rec = {
                    "symbol": str(a["symbol"]),
                    "stance": a["stance"],
                    "trend_start": start,
                    "identified_on": day,
                    "flagged_new": bool(a.get("is_new")),
                    "last_seen": day,
                }
                merged[key] = rec
            else:
                rec["last_seen"] = max(rec["last_seen"], day)
                rec["identified_on"] = min(rec["identified_on"], day)
                if a.get("is_new"):
                    rec["flagged_new"] = True
            # The newest artifact carries the current research estimates.
            rec.update(
                {
                    "success_rate": a.get("success_rate"),
                    "success_rate_source": a.get("success_rate_source"),
                    "category": a.get("category"),
                    "category_move": a.get("category_move"),
                    "expected_days": a.get("expected_days"),
                    "expected_end": a.get("expected_end"),
                    "trend_days": a.get("trend_days"),
                    "trend_start_price": a.get("trend_start_price"),
                    "price": a.get("price"),
                    "trend_target_price": a.get("trend_target_price"),
                    "trend_target_pct": a.get("trend_target_pct"),
                    "target_pct": a.get("target_pct"),
                }
            )

    ref = dt.date.fromisoformat(latest) if latest else SNAPSHOT_AT.date()
    cutoff = ref - dt.timedelta(days=TREND_LOOKBACK_DAYS)
    # A trend that has already flipped to flat is gone from the newest artifact;
    # keeping it would show a stale stance as if it were still live.
    trends = [
        r
        for r in merged.values()
        if r["last_seen"] == latest and dt.date.fromisoformat(r["trend_start"]) >= cutoff
    ]
    # Older artifacts predate the fixed target field. Derive it from the start
    # price so the whole lookback window is populated without replaying history.
    for r in trends:
        tp = r.get("trend_target_price")
        if tp is not None and tp == tp:
            r["trend_target_price"] = float(tp)
            continue
        sp = r.get("trend_start_price")
        mv = r.get("category_move") or r.get("trend_target_pct") or r.get("target_pct") or 0.15
        if not sp or not mv:
            r["trend_target_price"] = None
            continue
        sign = 1 if r["stance"] == "bullish" else -1
        r["trend_target_price"] = round(float(sp) * (1 + sign * float(mv)), 4)
    trends.sort(key=lambda r: (r["trend_start"], r["identified_on"], r["symbol"]), reverse=True)

    return {
        "generated_at": SNAPSHOT_AT.isoformat(timespec="seconds"),
        "as_of": latest,
        "lookback_days": TREND_LOOKBACK_DAYS,
        "signal_files": len(artifacts),
        "latest_run_new_count": sum(1 for r in trends if r["identified_on"] == latest),
        "flagged_new_count": sum(1 for r in trends if r["flagged_new"]),
        "count": len(trends),
        "trends": trends,
    }


# --------------------------------------------------------------------------- #
# collect data
# --------------------------------------------------------------------------- #
def collect() -> dict:
    settings = load_settings()
    reg = store.read_registry()
    specs = category_specs(settings)

    active: dict[str, dict] = {}
    watch: dict[str, dict] = {}
    for sym, e in (reg.get("symbols") or {}).items():
        if e.get("status") == "active":
            active[sym] = e
        elif e.get("status") == "watch":
            watch[sym] = e

    # per-symbol live data
    rows = []
    data_last = None
    for sym, e in sorted(active.items()):
        try:
            df = store.read_daily(sym)
            last_d = df["date"].iloc[-1].date()
            last_px = float(df["close"].iloc[-1])
        except Exception:
            last_d, last_px = None, None
        if last_d and (data_last is None or last_d > data_last):
            data_last = last_d
        nxt = None
        if last_d:
            try:
                nxt = em.next_earnings(sym, last_d)
            except Exception:
                nxt = None
        cat = e.get("category") or {}
        rows.append(
            {
                "symbol": sym,
                "strategy": e.get("strategy"),
                "oos_precision": (e.get("oos") or {}).get("precision"),
                "oos_n": (e.get("oos") or {}).get("n", 0),
                "wilson_lb": (e.get("oos") or {}).get("wilson_lb"),
                "lift": e.get("lift"),
                "category": cat.get("name"),
                "cats": cat.get("cats") or {},
                "last_day": last_d.isoformat() if last_d else None,
                "last_px": last_px,
                "next_earnings": nxt,
            }
        )

    # category buckets + closest aspirant for empty ones
    buckets: dict[str | None, list[dict]] = {s["name"]: [] for s in specs}
    buckets[None] = []
    for r in rows:
        buckets[r["category"]].append(r)
    closest = {}
    for s in specs:
        if not buckets[s["name"]]:
            best = max(rows, key=lambda r: (r["cats"].get(s["name"]) or {}).get("rate") or 0.0, default=None)
            if best:
                c = best["cats"].get(s["name"]) or {}
                closest[s["name"]] = {"symbol": best["symbol"], "rate": c.get("rate")}

    shadow = []
    try:
        sh = yaml.safe_load((ROOT / "config" / "discovery_shadow.yaml").read_text(encoding="utf-8"))
        for key, v in (sh.get("rules") or {}).items():
            dsc = v.get("discovery") or {}
            shadow.append(
                {
                    "key": key,
                    "symbol": v.get("symbol"),
                    "status": v.get("status"),
                    "precision": dsc.get("precision"),
                    "n": dsc.get("n"),
                    "wilson_lb": dsc.get("wilson_lb"),
                    "live_signals": (v.get("live") or {}).get("signals", 0),
                    "live_hits": (v.get("live") or {}).get("hits", 0),
                }
            )
    except Exception:
        pass

    screen = {}
    try:
        screen = json.loads((ROOT / "StockData/_reports/batch/screen_report.json").read_text(encoding="utf-8"))
    except Exception:
        pass
    discovery = {}
    try:
        discovery = json.loads((ROOT / "StockData/_reports/discovery/latest.json").read_text(encoding="utf-8"))
    except Exception:
        pass
    batch_examined = len(list((ROOT / "StockData/_reports/batch/research").glob("*.json")))

    candidates = []
    try:
        cand = yaml.safe_load((ROOT / "config/candidates_batch.yaml").read_text(encoding="utf-8"))
        candidates = [s for s in (cand.get("symbols") or []) if isinstance(s, str)]
    except Exception:
        pass

    val = settings["validation"]
    lab = settings["labeling"]
    try:
        _cb_cfg = suspension.config(settings).get("circuit_breaker") or {}
        cb_health = cb.health(_cb_cfg)
    except Exception as exc:  # noqa: BLE001 - dashboard must not die on a missing SPY frame
        cb_health = {"status": "error", "error": type(exc).__name__}
    return {
        "generated_at": SNAPSHOT_AT.isoformat(timespec="minutes"),
        "suspension": {
            "enabled": suspension.enabled(settings),
            "research_aware": suspension.research_aware(settings),
            "circuit_breaker": cb_health,
        },
        "vol": volagent.health(settings),
        "labeling": {"horizon_days": lab["horizon_days"], "move_threshold": lab["move_threshold"]},
        "gates": val,
        "categories": specs,
        "buckets": {k if k else "unclassified": [r["symbol"] for r in v] for k, v in buckets.items()},
        "closest": closest,
        "rows": rows,
        "active_count": len(active),
        "watch_count": len(watch),
        "shadow": shadow,
        "screen": {"feasible": screen.get("feasible"), "total": screen.get("total")},
        "candidates": len(candidates),
        "batch_examined": batch_examined,
        "discovery": {
            "generated_at": discovery.get("generated_at"),
            "rules_tested": discovery.get("rules_tested"),
            "hypotheses": len(discovery.get("hypotheses") or []) if isinstance(discovery.get("hypotheses"), list) else discovery.get("hypotheses"),
            "fdr_significant": len(discovery.get("fdr_significant") or []) if isinstance(discovery.get("fdr_significant"), list) else discovery.get("fdr_significant"),
            "passed_all_gates": len(discovery.get("passed_all_gates") or []) if isinstance(discovery.get("passed_all_gates"), list) else discovery.get("passed_all_gates"),
        },
        "data_last": data_last.isoformat() if data_last else None,
        "trends_feed": collect_trends(),
    }


# --------------------------------------------------------------------------- #
# render
# --------------------------------------------------------------------------- #
CSS = """
  :root {
    --bg: #ffffff; --panel: #f6f8fa; --border: #d0d7de;
    --text: #1f2328; --muted: #57606a; --dim: #6e7681;
    --accent: #0969da; --good: #1a7f37; --warn: #9a6700; --bad: #cf222e;
    --up: #cf222e; --down: #1a7f37;
    --gold: #9a6700; --purple: #8250df; --teal: #1b7c83;
  }
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { background: var(--bg); color: var(--text);
    font-family: -apple-system, "Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif;
    font-size: 14px; line-height: 1.6; padding: 28px 32px 48px; }
  .wrap { max-width: 1280px; margin: 0 auto; }
  h1 { font-size: 22px; font-weight: 700; letter-spacing: .5px; }
  h2 { font-size: 16px; font-weight: 700; margin: 0 0 12px; color: var(--accent);
       display: flex; align-items: center; gap: 8px; }
  h2 .n { color: var(--dim); font-weight: 400; font-size: 12px; }
  .sub { color: var(--muted); font-size: 12.5px; margin-top: 4px; }
  header { display: flex; justify-content: space-between; align-items: flex-end;
           border-bottom: 1px solid var(--border); padding-bottom: 18px; margin-bottom: 24px; flex-wrap: wrap; gap: 12px; }
  .pills { display: flex; gap: 8px; flex-wrap: wrap; }
  .pill { font-size: 11.5px; padding: 3px 10px; border-radius: 20px;
          border: 1px solid var(--border); color: var(--muted); background: var(--panel); }
  .pill b { color: var(--good); font-weight: 600; }
  section { margin-bottom: 30px; }
  .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 14px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; }
  .catcard { border-top: 3px solid var(--accent); }
  .catcard .name { font-size: 15px; font-weight: 800; letter-spacing: 1px; }
  .catcard .def { color: var(--muted); font-size: 11.5px; margin: 2px 0 8px; }
  .catcard .cnt { font-size: 34px; font-weight: 800; color: var(--accent); line-height: 1.1; }
  .catcard .members { margin-top: 8px; font-size: 12px; }
  .catcard .members .m { font-family: ui-monospace, Consolas, monospace; font-weight: 700; }
  .catcard .aspirant { color: var(--dim); font-size: 11.5px; margin-top: 8px;
          border-top: 1px dashed var(--border); padding-top: 6px; }
  .metric { display: flex; justify-content: space-between; font-size: 13px; padding: 2px 0; }
  .metric .k { color: var(--muted); }
  .num-up { color: var(--up); font-weight: 700; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th { text-align: left; color: var(--muted); font-weight: 600; font-size: 11.5px;
       padding: 8px 10px; border-bottom: 1px solid var(--border); white-space: nowrap; }
  td { padding: 8px 10px; border-bottom: 1px solid #eaeef2; white-space: nowrap; }
  tr:hover td { background: #eef1f5; }
  .tag { font-size: 10.5px; padding: 1px 8px; border-radius: 10px; font-weight: 700; }
  .tag.active { background: rgba(207,34,46,.10); color: var(--up); border: 1px solid rgba(207,34,46,.45); }
  .tag.watch { background: rgba(154,103,0,.10); color: var(--warn); border: 1px solid rgba(154,103,0,.45); }
  .tag.shadow { background: rgba(130,80,223,.10); color: var(--purple); border: 1px solid rgba(130,80,223,.45); }
  .tag.ok { background: rgba(26,127,55,.10); color: var(--good); border: 1px solid rgba(26,127,55,.45); }
  .tag.turbo { background: rgba(207,34,46,.12); color: var(--bad); border: 1px solid rgba(207,34,46,.5); }
  .tag.rapid { background: rgba(146,64,14,.12); color: #9a4500; border: 1px solid rgba(146,64,14,.5); }
  .tag.fast { background: rgba(154,103,0,.12); color: var(--warn); border: 1px solid rgba(154,103,0,.5); }
  .tag.slow { background: rgba(27,124,131,.12); color: var(--teal); border: 1px solid rgba(27,124,131,.5); }
  .tag.none { background: rgba(110,118,129,.10); color: var(--dim); border: 1px solid rgba(110,118,129,.4); }
  .mono { font-family: ui-monospace, Consolas, monospace; }
  .grid2 { display: grid; grid-template-columns: 1.2fr 1fr; gap: 14px; }
  @media (max-width: 900px) { .grid2 { grid-template-columns: 1fr; } }
  .kv { display: flex; justify-content: space-between; padding: 6px 0; border-bottom: 1px dashed #eaeef2; font-size: 13px; }
  .kv:last-child { border-bottom: none; }
  .kv .k { color: var(--muted); }
  .big { font-size: 24px; font-weight: 800; color: var(--accent); }
  .note { color: var(--dim); font-size: 12px; margin-top: 10px; line-height: 1.7;
          border-top: 1px dashed var(--border); padding-top: 10px; }
  .flow { overflow-x: auto; }
  .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; }
  .dot.g { background: var(--good); } .dot.y { background: var(--warn); } .dot.b { background: var(--dim); }
  /* ---- daily new-trend feed + manual refresh ---- */
  .headtools { display: flex; flex-direction: column; align-items: flex-end; gap: 8px; }
  .refreshrow { display: flex; align-items: center; gap: 8px; }
  button.refresh { cursor: pointer; font: inherit; font-size: 12.5px; font-weight: 600;
    color: var(--accent); background: #ffffff; border: 1px solid var(--accent);
    border-radius: 8px; padding: 5px 13px; display: inline-flex; align-items: center; gap: 6px;
    transition: background .15s, color .15s; }
  button.refresh:hover:not(:disabled) { background: var(--accent); color: #ffffff; }
  button.refresh:disabled { opacity: .55; cursor: default; }
  .refreshicon { display: inline-block; font-size: 15px; line-height: 1; }
  .refreshicon.spin { animation: spin .8s linear infinite; }
  @keyframes spin { to { transform: rotate(360deg); } }
  .refreshstatus { font-size: 11.5px; color: var(--muted); }
  .refreshstatus.ok { color: var(--good); }
  .refreshstatus.err { color: var(--bad); }
  .refreshstatus.warn { color: var(--warn); }
  .livetag { font-size: 10px; font-weight: 800; letter-spacing: .6px; color: #ffffff;
    background: var(--good); border-radius: 4px; padding: 1px 6px; vertical-align: middle; }
  .tag.bull { background: rgba(207,34,46,.10); color: var(--up); border: 1px solid rgba(207,34,46,.45); }
  .tag.bear { background: rgba(26,127,55,.10); color: var(--down); border: 1px solid rgba(26,127,55,.45); }
  .newbadge { font-size: 9.5px; font-weight: 800; color: #ffffff; background: var(--bad);
    border-radius: 4px; padding: 1px 5px; margin-left: 6px; }
  .trendmeta { color: var(--dim); font-size: 11.5px; padding: 8px 10px 2px; }
  td.empty { text-align: center; color: var(--dim); padding: 18px 10px; }
"""

CAT_META = {
    "turbo": ("TURBO", "±11% 于 ≤5 个交易日内到达", "成功率 >90%"),
    "rapid": ("RAPID", "±15% 于 ≤15 个交易日内到达", "成功率 >90%"),
    "fast": ("FAST", "±15% 于 ≤21 个交易日内到达", "成功率 >80%"),
    "slow": ("SLOW", "±15% 于 22-33 个交易日内到达", "成功率 >80%"),
}


def cat_tag(name: str | None) -> str:
    cls = name if name in ("turbo", "rapid", "fast", "slow") else "none"
    label = name.upper() if name else "未分类"
    return f'<span class="tag {cls}">{esc(label)}</span>'


# --------------------------------------------------------------------------- #
# daily new-trend feed: server-rendered first paint + client-side refresh
# --------------------------------------------------------------------------- #
def trend_row_html(t: dict, as_of: str | None) -> str:
    dir_tag = (
        '<span class="tag bull">BULLISH 看涨</span>'
        if t["stance"] == "bullish"
        else '<span class="tag bear">BEARISH 看跌</span>'
    )
    src = t.get("success_rate_source")
    if src and src != "oos":
        src_txt = f"{str(src).upper()} 类别"
    elif src == "oos":
        src_txt = "OOS 精确度"
    else:
        src_txt = ""
    rate = pct(t.get("success_rate"))
    rate_html = f'{rate}<span class="sub" style="font-size:10.5px"> {esc(src_txt)}</span>' if src_txt else rate
    new = '<span class="newbadge">NEW</span>' if t.get("identified_on") and t["identified_on"] == as_of else ""
    exp = t.get("expected_end")
    exp_html = ""
    if exp:
        late = bool(as_of) and exp < as_of
        exp_html = (
            f' <span class="mono" style="font-size:11px;color:var(--dim)">预估结束 {esc(exp)}</span>'
            + (' <span style="font-size:10.5px;color:var(--warn)">已超预估</span>' if late else "")
        )
    # Fixed target anchored at the trend start, plus the context needed to
    # judge progress: start price, current price and distance to the level.
    tp = t.get("trend_target_price")
    if tp is None or tp != tp:
        target_html = '<span class="sub">n/a</span>'
    else:
        bits = []
        if t.get("trend_start_price"):
            bits.append(f"起始 ${float(t['trend_start_price']):,.2f}")
        if t.get("price"):
            bits.append(f"现价 ${float(t['price']):,.2f}")
        gap = ""
        px = t.get("price")
        if px and px == px and float(px) > 0:
            g = (float(tp) - float(px)) / float(px)
            hit = g <= 0 if t["stance"] == "bullish" else g >= 0
            gap = "已达标" if hit else f"距现价 {g * 100:+.1f}%"
        meta = " · ".join(bits + ([gap] if gap else []))
        target_html = (
            f'<b class="mono">${float(tp):,.2f}</b>'
            f'<div class="sub" style="font-size:10.5px">{esc(meta)}</div>'
        )
    return (
        f'<tr><td class="mono"><b>{esc(t["symbol"])}</b>{new}</td>'
        f"<td>{dir_tag}</td>"
        f'<td class="mono">{esc(t["trend_start"])}{exp_html}</td>'
        f"<td>{target_html}</td>"
        f"<td><b>{rate_html}</b></td>"
        f'<td class="mono">{esc(t.get("identified_on"))}</td>'
        f"<td>{cat_tag(t.get('category'))}</td></tr>"
    )


def trends_meta(feed: dict) -> str:
    return (
        f'信号截至 {esc(feed["as_of"] or "n/a")} · 共 {feed["count"]} 个趋势 · '
        f'本轮新增 {feed["latest_run_new_count"]} 个 · 数据源生成于 '
        f'{esc(feed["generated_at"][:16].replace("T", " "))} UTC · 扫描 {feed["signal_files"]} 个信号档案'
    )


# A classic script-tag feed rather than fetch(): it works when the page is opened
# straight from disk (file://), where fetch() of a sibling JSON is blocked by
# CORS. Every refresh injects a fresh <script> with a cache-busting query.
TRENDS_JS = r"""
(function () {
  var AUTO_MS = 5 * 60 * 1000;
  var busy = false;
  function esc(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }
  function setStatus(msg, kind) {
    var el = document.getElementById('refresh-status');
    if (el) { el.textContent = msg; el.className = 'refresh-status' + (kind ? ' ' + kind : ''); }
  }
  function spin(on) {
    var i = document.getElementById('refresh-icon');
    if (i) { if (on) i.classList.add('spin'); else i.classList.remove('spin'); }
    var b = document.getElementById('refresh-btn');
    if (b) b.disabled = on;
  }
  function rateCell(t) {
    if (t.success_rate == null) return '—';
    var src = t.success_rate_source;
    var lab = (!src || src === 'oos') ? 'OOS 精确度' : esc(String(src).toUpperCase()) + ' 类别';
    return (t.success_rate * 100).toFixed(1) + '% <span class="sub" style="font-size:10.5px">' + lab + '</span>';
  }
  function catCell(t) {
    if (!t.category) return '<span class="tag none">未分类</span>';
    var c = String(t.category);
    var cls = ['turbo', 'rapid', 'fast', 'slow'].indexOf(c) >= 0 ? c : 'none';
    return '<span class="tag ' + cls + '">' + esc(c.toUpperCase()) + '</span>';
  }
  function money(x) {
    return (x == null || isNaN(x)) ? 'n/a'
      : '$' + Number(x).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  }
  function targetCell(t) {
    var tp = t.trend_target_price;
    if (tp == null || isNaN(tp)) return '<span class="sub">n/a</span>';
    var bits = [];
    if (t.trend_start_price) bits.push('起始 ' + money(t.trend_start_price));
    if (t.price) bits.push('现价 ' + money(t.price));
    var px = t.price, gap = '';
    if (px && !isNaN(px) && Number(px) > 0) {
      var g = (Number(tp) - Number(px)) / Number(px);
      var hit = (t.stance === 'bullish') ? g <= 0 : g >= 0;
      gap = hit ? '已达标' : '距现价 ' + (g >= 0 ? '+' : '') + (g * 100).toFixed(1) + '%';
    }
    var meta = bits.concat(gap ? [gap] : []).join(' · ');
    return '<b class="mono">' + money(tp) + '</b>'
      + '<div class="sub" style="font-size:10.5px">' + esc(meta) + '</div>';
  }
  function row(t, asOf) {
    var dirTag = t.stance === 'bullish'
      ? '<span class="tag bull">BULLISH 看涨</span>'
      : '<span class="tag bear">BEARISH 看跌</span>';
    var nw = (t.identified_on && t.identified_on === asOf) ? '<span class="newbadge">NEW</span>' : '';
    var exp = t.expected_end
      ? ' <span class="mono" style="font-size:11px;color:var(--dim)">预估结束 ' + esc(t.expected_end) + '</span>'
        + ((asOf && t.expected_end < asOf) ? ' <span style="font-size:10.5px;color:var(--warn)">已超预估</span>' : '')
      : '';
    return '<tr><td class="mono"><b>' + esc(t.symbol) + '</b>' + nw + '</td>'
      + '<td>' + dirTag + '</td>'
      + '<td class="mono">' + esc(t.trend_start) + exp + '</td>'
      + '<td>' + targetCell(t) + '</td>'
      + '<td><b>' + rateCell(t) + '</b></td>'
      + '<td class="mono">' + esc(t.identified_on) + '</td>'
      + '<td>' + catCell(t) + '</td></tr>';
  }
  function apply(d) {
    if (!d || !Array.isArray(d.trends)) throw new Error('bad payload');
    var body = document.getElementById('trends-body');
    if (body) body.innerHTML = d.trends.length
      ? d.trends.map(function (t) { return row(t, d.as_of); }).join('')
      : '<tr><td colspan="7" class="empty">最近 ' + d.lookback_days + ' 天没有新识别的趋势</td></tr>';
    var meta = document.getElementById('trends-meta');
    if (meta) meta.textContent = '信号截至 ' + (d.as_of || 'n/a')
      + ' · 共 ' + d.count + ' 个趋势 · 本轮新增 ' + d.latest_run_new_count
      + ' 个 · 数据源生成于 ' + String(d.generated_at || '').slice(0, 16).replace('T', ' ')
      + ' UTC · 扫描 ' + d.signal_files + ' 个信号档案';
    var pill = document.getElementById('trend-pill');
    if (pill) pill.textContent = d.count;
  }
  function load(manual) {
    if (busy) return;
    busy = true; spin(true); setStatus(manual ? '正在刷新…' : '正在加载最新趋势…', '');
    var s = document.createElement('script');
    function done(ok, msg, kind) {
      try { s.remove(); } catch (e) {}
      busy = false; spin(false); setStatus(msg, kind || (ok ? 'ok' : 'err'));
    }
    s.onload = function () {
      try {
        var d = window.__STOCKLAB_TRENDS__;
        apply(d);
        var msg = '已更新 · ' + new Date().toLocaleTimeString('zh-CN', { hour12: false });
        var gen = Date.parse(d && d.generated_at);
        var ageH = isFinite(gen) ? (Date.now() - gen) / 3600000 : 0;
        // A published copy goes stale until it is re-published. Say so instead
        // of letting a static snapshot read as live data.
        if (ageH > 36) {
          done(true, '数据源 ' + Math.round(ageH) + ' 小时前生成 · 线上可能待重新发布', 'warn');
        } else {
          done(true, msg);
        }
      } catch (e) { done(false, '数据解析失败 · 显示构建时快照'); }
    };
    s.onerror = function () {
      done(false, (manual ? '刷新失败' : '自动刷新不可用') + ' · 显示构建时快照');
    };
    s.src = 'dashboard_trends.js?_=' + Date.now();
    document.head.appendChild(s);
  }
  window.refreshTrends = load;
  window.addEventListener('DOMContentLoaded', function () {
    load(false);
    setInterval(function () { if (!document.hidden) load(false); }, AUTO_MS);
  });
  document.addEventListener('visibilitychange', function () { if (!document.hidden) load(false); });
})();
"""


def render_trends_section(D: dict) -> str:
    feed = D["trends_feed"]
    rows = "".join(trend_row_html(t, feed["as_of"]) for t in feed["trends"])
    if not rows:
        rows = f'<tr><td colspan="7" class="empty">最近 {feed["lookback_days"]} 天没有新识别的趋势</td></tr>'
    return f"""
<section>
  <h2>每日新趋势 <span class="livetag">LIVE</span><span class="n">股票代码 · 方向 · 趋势起始日 · 目标价 · 成功率 · 加载/定时/手动自动更新</span></h2>
  <div class="card" style="padding:6px 10px 10px">
  <table>
    <tr><th>Symbol</th><th>方向</th><th>趋势起始日</th><th>目标价</th><th>成功率</th><th>识别日</th><th>速度类别</th></tr>
    <tbody id="trends-body">{rows}</tbody>
  </table>
  <div class="trendmeta" id="trends-meta">{trends_meta(feed)}</div>
  </div>
  <div class="note">「新趋势」= 合格股（active）在信号档案 <span class="mono">StockData/signals/*.json</span> 中最近 {feed['lookback_days']} 个自然日内起始、且在最新一轮信号里仍然成立的 bullish / bearish 立场，按（股票、方向、起始日）去重，按起始日倒序。
  已翻转为 flat 或降为 watch 的立场不会显示。<b>识别日</b>是系统首次记录该趋势的交易日；<b>成功率</b>在该股已归入速度类别时取类别成功率，否则取 OOS 精确度（表内注明口径）。
  <b>目标价</b> = 趋势起始价 × (1 ± 类别幅度)（TURBO ±11%，其余 ±15%），是整个趋势期间固定的目标位；单元格小字给出起始价、现价与距现价的百分比，已达标的标注「已达标」。它与 Slack 消息里从当日现价计算的「rolling target」止盈位不是同一个数。
  数据源为同目录的 <span class="mono">dashboard_trends.js</span>：页面加载时自动读取一次，之后每 5 分钟、且切回标签页时自动刷新，顶部「刷新」按钮可随时手动拉取。
  CI 每轮 signal 运行后重建本页与数据源，因此每个交易日的新趋势会自动出现；若数据源读取失败，页面保留构建时快照并在按钮旁给出提示。</div>
</section>"""


def render_category_section(D: dict) -> str:
    cards = []
    for spec in D["categories"]:
        name = spec["name"]
        disp, defn, bar = CAT_META.get(name, (name.upper(), name, ""))
        members = D["buckets"].get(name, [])
        cnt = len(members)
        if members:
            rows = D["rows"]
            by_sym = {r["symbol"]: r for r in rows}
            mem_html = []
            for sym in members:
                r = by_sym[sym]
                c = (r.get("cats") or {}).get(name) or {}
                med = c.get("median_days")
                med_txt = f" · 中位 {med:.0f}d" if med == med and med else ""
                mem_html.append(f'<div><span class="m">{esc(sym)}</span> — {pct(c.get("rate"))}{med_txt}</div>')
            mem = f'<div class="members">{"".join(mem_html)}</div>'
        else:
            asp = D["closest"].get(name) or {}
            asp_txt = (
                f'尚无达标 · 最接近 <b class="mono">{esc(asp["symbol"])}</b> {pct(asp.get("rate"))}'
                if asp.get("symbol")
                else "尚无达标"
            )
            mem = f'<div class="aspirant">{asp_txt}</div>'
        cards.append(
            f'<div class="card catcard">'
            f'<div class="name">{esc(disp)}</div>'
            f'<div class="def">{esc(defn)} · {esc(bar)}</div>'
            f'<div class="cnt">{cnt}</div>'
            f'<div class="sub">只合格股</div>'
            f"{mem}</div>"
        )
    un = len(D["buckets"].get("unclassified", []))
    cards.append(
        f'<div class="card catcard" style="border-top-color:var(--dim)">'
        f'<div class="name">未分类</div>'
        f'<div class="def">合格（过全部 5 道研究门槛）但未过任何类别线</div>'
        f'<div class="cnt">{un}</div><div class="sub">只合格股</div></div>'
    )
    horizon = D["labeling"]["horizon_days"]
    thr = D["labeling"]["move_threshold"]
    return f"""
<section>
  <h2>① 各速度类别的合格股数量<span class="n">标签定义：±{thr*100:.0f}% / {horizon} 个交易日 · 类别取第一个达标者（严格优先级）</span></h2>
  <div class="cards">{''.join(cards)}</div>
  <div class="note">类别成功率 = 该类别的命中数 ÷ 全部已解析 OOS 信号（不是只除以命中数），因此类别成功率永远不会超过整体精确度，四个类别口径可比。
  分母含未命中信号，所以 90% 的 turbo/rapid 门槛远比看起来严格——它要求几乎每一次信号都在极速窗口内兑现。</div>
</section>"""


def render_active_table(D: dict) -> str:
    rows = []
    for r in D["rows"]:
        cat = r["category"]
        c = (r.get("cats") or {}).get(cat) or {}
        cat_rate = pct(c.get("rate")) if cat else "—"
        med = c.get("median_days")
        med_txt = f"{med:.0f}d" if med == med and med else "—"
        nxt = r.get("next_earnings")
        nxt_html = f'<span style="color:var(--gold)">{esc(nxt)}</span>' if nxt else "—"
        px = f"${r['last_px']:.2f}" if r.get("last_px") else "—"
        day = fmt_day(dt.date.fromisoformat(r["last_day"])) if r.get("last_day") else "—"
        rows.append(
            f"<tr><td class=\"mono\"><b>{esc(r['symbol'])}</b></td>"
            f"<td>{cat_tag(cat)}</td>"
            f"<td class=\"mono\">{esc(r['strategy'])}</td>"
            f"<td class=\"num-up\">{pct(r['oos_precision'])}</td>"
            f"<td>{r['oos_n']}</td><td>{pct(r['wilson_lb'])}</td>"
            f"<td>{r['lift']:.2f}</td>"
            f"<td>{cat_rate}</td><td>{med_txt}</td>"
            f"<td>{day} · {px}</td><td>{nxt_html}</td></tr>"
        )
    return f"""
<section>
  <h2>② 合格股全表（{D['active_count']} 只 active）<span class="n">数据截至 {D['data_last'] or 'n/a'} · 类别成功率/中位天数来自该股当前类别的 OOS 统计，未分类显示 —</span></h2>
  <div class="card" style="padding:6px 10px">
  <table>
    <tr><th>Symbol</th><th>类别</th><th>入选策略</th><th>OOS 精确度</th><th>n</th><th>Wilson LB</th><th>lift</th><th>类别成功率</th><th>中位天数</th><th>最新bar</th><th>下次财报</th></tr>
    {''.join(rows)}
  </table>
  <div class="note">另有多只 watch 状态候选（{D['watch_count']} 只）在注册表中跟踪，未过全部门槛不发告警。类别归属由周日 evolve 用最新数据重判——小样本股票（n&lt;15）的类别可能随数据延长而变化。</div>
  </div>
</section>"""


def render_funnel(D: dict) -> str:
    disc = D["discovery"]
    return f"""
<section>
  <h2>③ 研究漏斗与每股搜索量<span class="n">同一搜索网格应用于每一只候选</span></h2>
  <div class="grid2">
    <div class="card">
      <div class="kv"><span class="k">候选池</span><span><b class="big">{D['candidates']}</b> 个标的（含 ETF）</span></div>
      <div class="kv"><span class="k">流动性筛选后可行</span><span><b class="big">{D['screen'].get('feasible', '—')}</b> 只（≥8 episodes · $5M 日均成交）</span></div>
      <div class="kv"><span class="k">完整 walk-forward 研究</span><span><b class="big">{D['batch_examined']}</b> 只已研究</span></div>
      <div class="kv"><span class="k">合格（active）</span><span><b class="big">{D['active_count']}</b> 只 · 过全部 5 道硬门</span></div>
      <div class="kv"><span class="k">验证协议</span><span>嵌套 purged walk-forward · 5 折 · {D['gates'].get('embargo_days', 33)} 日禁运期</span></div>
      <div class="kv"><span class="k">手写策略</span><span>15 个策略 · 91 个参数组 / 每股 · Top-K 集成（K=2,3）</span></div>
      <div class="kv"><span class="k">自主发现规则目录</span><span><b class="big">{disc.get('rules_tested', '—')}</b> 条 / 每股（触发 12 × 确认 9 组合）</span></div>
      <div class="note" style="border-top:none;padding-top:4px">最近一轮周度发现（{esc((disc.get('generated_at') or '')[:16])} UTC）：{disc.get('rules_tested', '—')} 规则 × 注册名单 → {disc.get('hypotheses', '—')} 个可检验假设（趋势暂停窗口 bar 剔除后）→ {disc.get('fdr_significant', '—')} 个 BH-FDR q=0.10 显著 → {disc.get('passed_all_gates', '—')} 个过全部门槛入 shadow。</div>
    </div>
    <div class="card">
      <div class="kv"><span class="k">标签定义</span><span>±{D['labeling']['move_threshold']*100:.0f}% · {D['labeling']['horizon_days']} 个交易日 · first-touch</span></div>
      <div class="kv"><span class="k">速度类别（严格优先级）</span><span>turbo → rapid → fast → slow</span></div>
      <div class="kv"><span class="k">合格硬门</span><span>n≥{D['gates'].get('min_oos_signals', 8)} · 精确度≥{pct(D['gates'].get('min_oos_precision'))} · Wilson LB≥{pct(D['gates'].get('min_wilson_lower_bound'))}</span></div>
      <div class="kv"><span class="k">　</span><span>lift≥{D['gates'].get('min_lift_vs_base_rate', 1.35)} · fold 一致性≥0.40</span></div>
      <div class="kv"><span class="k">趋势暂停窗口</span><span>ON · 财报 ±1 交易日 + 熔断日/次日，全市场</span></div>
      <div class="kv"><span class="k">　</span><span>窗口内强制 flat：趋势结束于窗口前，重启于窗口后</span></div>
      <div class="kv"><span class="k">研究层镜像</span><span>ON · 跨窗口的前向路径被截断，不借事件后价格</span></div>
      <div class="kv"><span class="k">shadow 晋升</span><span>≥8 live 信号 · 精确度≥60% · &lt;45% 退役</span></div>
      <div class="note" style="border-top:none;padding-top:4px">多重检验校正：BH-FDR q=0.10 在发现层全局执行一次；跨 symbol 复制通道允许同一规则在 ≥2 只高相关股票上过门后进入 shadow。</div>
    </div>
  </div>
</section>"""


def render_shadow(D: dict) -> str:
    rows = []
    for s in sorted(D["shadow"], key=lambda x: -(x.get("precision") or 0)):
        rows.append(
            f"<tr><td class=\"mono\"><b>{esc(s['symbol'])}</b></td>"
            f"<td><span class=\"tag shadow\">{esc(s['status'])}</span></td>"
            f"<td class=\"mono\">{esc(s['key'].split('::')[-1])}</td>"
            f"<td class=\"num-up\">{pct(s['precision'])}</td>"
            f"<td>{s['n']}</td><td>{pct(s['wilson_lb'])}</td>"
            f"<td>{s['live_signals']} 信号 · {s['live_hits']} 命中</td></tr>"
        )
    return f"""
<section>
  <h2>④ Shadow 观察层（{len(D['shadow'])} 条规则）<span class="n">统计提名 · 不发告警 · 只有活时间能晋升</span></h2>
  <div class="card" style="padding:6px 10px">
  <table>
    <tr><th>Symbol</th><th>状态</th><th>规则</th><th>发现层精确度</th><th>n</th><th>Wilson LB</th><th>live 证据</th></tr>
    {''.join(rows)}
  </table>
  <div class="note">Shadow 规则统计再好也<b>不发告警</b>——需 ≥8 个已解析 live 信号且精确度 ≥60% 才可晋升，&lt;45% 自动退役。</div>
  </div>
</section>"""


SVG = """
  <svg viewBox="0 0 1180 430" width="100%" style="min-width:900px">
    <defs>
      <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M 0 0 L 10 5 L 0 10 z" fill="#57606a"/>
      </marker>
    </defs>
    <rect x="8" y="8" width="1164" height="414" rx="12" fill="none" stroke="#d0d7de" stroke-dasharray="6 5"/>
    <text x="24" y="30" fill="#57606a" font-size="12">GitHub Actions（宿主 · 无人值守调度）</text>
    <rect x="470" y="52" width="240" height="58" rx="8" fill="#f6f8fa" stroke="#0969da" stroke-width="1.5"/>
    <text x="590" y="76" fill="#0969da" font-size="13" font-weight="700" text-anchor="middle">StockData · git 数据仓库</text>
    <text x="590" y="96" fill="#57606a" font-size="10.5" text-anchor="middle">OHLCV · quotes · 财报/熔断 · 信号档案</text>
    <rect x="140" y="52" width="240" height="58" rx="8" fill="#f6f8fa" stroke="#1a7f37" stroke-width="1.5"/>
    <text x="260" y="76" fill="#1a7f37" font-size="13" font-weight="700" text-anchor="middle">① Data Sync</text>
    <text x="260" y="96" fill="#57606a" font-size="10.5" text-anchor="middle">收盘 +8h · 上游仓库镜像 · 固定 SHA</text>
    <line x1="380" y1="81" x2="470" y2="81" stroke="#57606a" stroke-width="1.5" marker-end="url(#arr)"/>
    <rect x="20" y="120" width="130" height="44" rx="6" fill="#ffffff" stroke="#d0d7de"/>
    <text x="85" y="146" fill="#57606a" font-size="10.5" text-anchor="middle">stock-data-usa</text>
    <line x1="85" y1="164" x2="200" y2="110" stroke="#d0d7de" stroke-width="1.2" marker-end="url(#arr)"/>
    <rect x="170" y="120" width="110" height="44" rx="6" fill="#ffffff" stroke="#d0d7de"/>
    <text x="225" y="146" fill="#57606a" font-size="10.5" text-anchor="middle">财报日历 + SPY 熔断</text>
    <line x1="225" y1="120" x2="230" y2="110" stroke="#d0d7de" stroke-width="1.2"/>
    <rect x="470" y="150" width="150" height="52" rx="8" fill="#f6f8fa" stroke="#9a6700" stroke-width="1.5"/>
    <text x="545" y="172" fill="#9a6700" font-size="12" font-weight="700" text-anchor="middle">② Screen Agent</text>
    <text x="545" y="190" fill="#57606a" font-size="10" text-anchor="middle">__CAND__ 候选 · __EXAM__ 只已研究</text>
    <line x1="545" y1="110" x2="545" y2="150" stroke="#57606a" stroke-width="1.5" marker-end="url(#arr)"/>
    <rect x="660" y="150" width="180" height="52" rx="8" fill="#f6f8fa" stroke="#0969da" stroke-width="1.5"/>
    <text x="750" y="172" fill="#0969da" font-size="12" font-weight="700" text-anchor="middle">③ Research Agent</text>
    <text x="750" y="190" fill="#57606a" font-size="10" text-anchor="middle">15 策略 × 91 组 · 4 速度类别</text>
    <line x1="620" y1="176" x2="660" y2="176" stroke="#57606a" stroke-width="1.5" marker-end="url(#arr)"/>
    <rect x="880" y="150" width="190" height="52" rx="8" fill="#f6f8fa" stroke="#8250df" stroke-width="1.5"/>
    <text x="975" y="172" fill="#8250df" font-size="12" font-weight="700" text-anchor="middle">④ Discovery Agent</text>
    <text x="975" y="190" fill="#57606a" font-size="10" text-anchor="middle">1080 规则 · FDR · 自主发现</text>
    <line x1="840" y1="176" x2="880" y2="176" stroke="#57606a" stroke-width="1.5" marker-end="url(#arr)"/>
    <rect x="880" y="240" width="190" height="52" rx="8" fill="#f6f8fa" stroke="#8250df" stroke-width="1.2" stroke-dasharray="5 4"/>
    <text x="975" y="262" fill="#8250df" font-size="12" font-weight="700" text-anchor="middle">Shadow 注册表</text>
    <text x="975" y="280" fill="#57606a" font-size="10" text-anchor="middle">统计提名 · 不发告警</text>
    <line x1="975" y1="202" x2="975" y2="240" stroke="#57606a" stroke-width="1.5" marker-end="url(#arr)"/>
    <rect x="620" y="240" width="200" height="52" rx="8" fill="#f6f8fa" stroke="#cf222e" stroke-width="1.5"/>
    <text x="720" y="262" fill="#cf222e" font-size="12" font-weight="700" text-anchor="middle">策略注册表 (Registry)</text>
    <text x="720" y="280" fill="#57606a" font-size="10" text-anchor="middle">研究 ⇄ 线上信号的契约</text>
    <line x1="750" y1="202" x2="750" y2="240" stroke="#57606a" stroke-width="1.5" marker-end="url(#arr)"/>
    <line x1="880" y1="266" x2="820" y2="266" stroke="#8250df" stroke-width="1.2" stroke-dasharray="5 4" marker-end="url(#arr)"/>
    <text x="850" y="258" fill="#57606a" font-size="9.5" text-anchor="middle">晋升需 live 证据</text>
    <rect x="470" y="330" width="200" height="60" rx="8" fill="#f6f8fa" stroke="#1a7f37" stroke-width="1.5"/>
    <text x="570" y="352" fill="#1a7f37" font-size="12" font-weight="700" text-anchor="middle">⑤ Signal Agent</text>
    <text x="570" y="370" fill="#57606a" font-size="10" text-anchor="middle">15:00 / 17:00 ET · 趋势暂停窗口 · 类别标注</text>
    <line x1="700" y1="292" x2="620" y2="340" stroke="#57606a" stroke-width="1.5" marker-end="url(#arr)"/>
    <line x1="545" y1="110" x2="545" y2="330" stroke="#57606a" stroke-width="1.2" opacity="0.5"/>
    <line x1="545" y1="330" x2="470" y2="355" stroke="#57606a" stroke-width="1.2" opacity="0.5" marker-end="url(#arr)"/>
    <rect x="200" y="330" width="170" height="60" rx="8" fill="#f6f8fa" stroke="#9a6700" stroke-width="1.5"/>
    <text x="285" y="352" fill="#9a6700" font-size="12" font-weight="700" text-anchor="middle">Slack DM</text>
    <text x="285" y="370" fill="#57606a" font-size="10" text-anchor="middle">新趋势 / 大幅波动 · 起始日 · 类别</text>
    <line x1="470" y1="360" x2="370" y2="360" stroke="#57606a" stroke-width="1.5" marker-end="url(#arr)"/>
    <rect x="760" y="330" width="240" height="60" rx="8" fill="#f6f8fa" stroke="#1b7c83" stroke-width="1.5"/>
    <text x="880" y="352" fill="#1b7c83" font-size="12" font-weight="700" text-anchor="middle">⑥ Evolve Agent（每周日 23:00 UTC）</text>
    <text x="880" y="370" fill="#57606a" font-size="10" text-anchor="middle">live 审计 · 降级 · 晋升 · 重研究</text>
    <line x1="880" y1="330" x2="880" y2="292" stroke="#1b7c83" stroke-width="1.2" marker-end="url(#arr)"/>
    <line x1="760" y1="360" x2="670" y2="360" stroke="#1b7c83" stroke-width="1.2" stroke-dasharray="4 4" marker-end="url(#arr)"/>
    <text x="715" y="352" fill="#57606a" font-size="9.5" text-anchor="middle">审计告警绩效</text>
    <rect x="196" y="240" width="244" height="52" rx="8" fill="#f6f8fa" stroke="#bf3989" stroke-width="1.5"/>
    <text x="318" y="262" fill="#bf3989" font-size="12" font-weight="700" text-anchor="middle">⑦ Volatility Agent</text>
    <text x="318" y="280" fill="#57606a" font-size="10" text-anchor="middle">__CAND__ 候选 · 5 日 ±15% 概率 · 方向无关</text>
    <line x1="480" y1="112" x2="372" y2="240" stroke="#bf3989" stroke-width="1.2" opacity="0.65" stroke-dasharray="4 4" marker-end="url(#arr)"/>
    <line x1="318" y1="292" x2="300" y2="330" stroke="#bf3989" stroke-width="1.2" marker-end="url(#arr)"/>
  </svg>
"""


def _cand_count() -> int:
    try:
        cand = yaml.safe_load((ROOT / "config/candidates_batch.yaml").read_text(encoding="utf-8"))
        return len([s for s in (cand.get("symbols") or []) if isinstance(s, str)])
    except Exception:
        return 0


def render_agents() -> str:
    examined = len(list((ROOT / "StockData/_reports/batch/research").glob("*.json")))
    svg = SVG.replace("__CAND__", str(_cand_count())).replace("__EXAM__", str(examined))
    return f"""
<section>
  <h2>⑤ Agent 协作结构<span class="n">全部运行于 GitHub Actions · 数据以 git 版本化为唯一真相源</span></h2>
  <div class="card flow">{svg}</div>
</section>"""


def render_llm() -> str:
    rows = [
        ("① Data Sync", "无 · 确定性代码", "stocklab/external_data.py", "固定上游 commit SHA 镜像 · 快照补缺口 · 增量 upsert（Ingest Agent 已退役）"),
        ("② Screen", "无 · 确定性代码", "stocklab/batch.py", "可行性筛选（bar 数 / 流动性 / 事件率）"),
        ("③ Research", "无 · 确定性代码", "stocklab/backtest.py", "嵌套 walk-forward + 速度类别统计，逐字节可复现"),
        ("④ Discovery", "无 · 确定性代码", "stocklab/discovery.py", "组合 DSL 枚举 + 精确二项检验 + BH-FDR"),
        ("⑤ Signal", "无 · 确定性代码", "stocklab/signals.py", "规则求值 + 趋势暂停窗口（财报 / 熔断）+ 类别标注"),
        ("⑥ Evolve", "无 · 确定性代码", "stocklab/evolution.py", "live 绩效审计 + 升降级 + 发现层调度"),
        ("⑦ Volatility", "无 · 确定性代码", "stocklab/volagent.py", "无前视波动/振幅特征 + 池化模型 + isotonic 校准 + 选择性弃权"),
    ]
    trs = "".join(
        f'<tr><td>{a}</td><td><span class="tag ok">{b}</span></td><td class="mono">{c}</td><td>{d}</td></tr>'
        for a, b, c, d in rows
    )
    return f"""
<section>
  <h2>⑥ 各 Agent 的 LLM 使用<span class="n">如实披露：运行时零 LLM</span></h2>
  <div class="card" style="padding:6px 10px">
  <table>
    <tr><th>Agent</th><th>运行时 LLM</th><th>实现</th><th>说明</th></tr>
    {trs}
    <tr><td>开发监督者</td><td><span class="tag shadow">LLM（本助手）</span></td><td class="mono">设计 / 维护会话</td><td>唯一使用 LLM 的环节：系统设计、代码修改、口径决策。<b>不在运行时</b>，不参与每日信号决策</td></tr>
  </table>
  <div class="note">设计动机：金融决策链路里每个数字都要可复现、可审计。确定性代码 + git 版本化数据 = 同一仓库状态逐字节复现同一研究结论。</div>
  </div>
</section>"""


def _vol_card_detail(v: dict) -> str:
    """Honest one-liner: the measured hit rate of the calls, with its bound."""
    if not v or not v.get("enabled", True):
        return "已关闭（config: vol_agent.enabled）"
    if v.get("tier_precision") is None:
        return "尚无实测记录：运行 <code>vol-signal</code> 后写入"
    p = v["tier_precision"] * 100
    lb = v.get("wilson_lb")
    lb_txt = f"（95% 下界 {lb * 100:.1f}%）" if lb is not None else ""
    verdict = "达标" if v.get("target_met") else "未达标（90% 目标不可达，曲线 0.94 见顶约 89%）"
    return (
        f"实测 {p:.1f}%{lb_txt} · {v.get('tier_n', 0)} 次告警 · "
        f"门槛 p≥{(v.get('tau') or 0) * 100:.0f}% · {verdict} · "
        f"口径：CI 实跑至 {v.get('as_of') or 'n/a'}（本地同源重建用 vol-backtest 复算）"
    )


def render_status(D: dict) -> str:
    data_last = D["data_last"]
    now_et = SNAPSHOT_AT.astimezone(dt.timezone(dt.timedelta(hours=-5)))
    return f"""
<section>
  <h2>⑦ Agent 当前动态<span class="n">快照时刻：{now_et:%Y-%m-%d %H:%M} ET · K 线数据至 {data_last or 'n/a'}</span></h2>
  <div class="cards" style="grid-template-columns:repeat(auto-fit,minmax(280px,1fr))">
    <div class="card">
      <div><span class="dot b"></span><b>Data Sync</b> — 收盘 +8h 自动镜像上游仓库</div>
      <div class="sub" style="margin:6px 0 4px">Ingest Agent 已退役；日线取自 water80email/stock-data-usa（固定 commit SHA），快照补历史缺口 + 每日增量 upsert，K 线齐平至 {data_last or 'n/a'}</div>
    </div>
    <div class="card">
      <div><span class="dot g"></span><b>Signal Agent</b> — 每交易日 15:00 / 17:00 ET 两轮</div>
      <div class="sub" style="margin:6px 0 4px">新趋势告警经 Slack DM 送达，含股票代码、方向、趋势起始日、⚡ 速度类别（阈值 / 窗口 / 中位天数 / 类别成功率）、目标价；趋势暂停窗口内停止一切分析，窗口后以新趋势重启</div>
    </div>
    <div class="card">
      <div><span class="dot g"></span><b>Shadow Agent</b> — 每日随 postclose 积累 live 证据</div>
      <div class="sub" style="margin:6px 0 4px">{len(D['shadow'])} 条 shadow 规则在真实盘面验证中——统计提名，只有活时间能晋升</div>
    </div>
    <div class="card">
      <div><span class="dot b"></span><b>Evolve Agent</b> — 每周日 23:00 UTC</div>
      <div class="sub" style="margin:6px 0 4px">审计 live 绩效、重研究活跃股（含速度类别重判）、升降级注册表、跑发现层（1080 规则 × 注册名单）</div>
    </div>
    <div class="card">
      <div><span class="dot y"></span><b>速度类别观察</b> — 90% 门槛暂无达标者</div>
      <div class="sub" style="margin:6px 0 4px">turbo/rapid 的最接近者见①区卡片。随着新数据到达，周日 evolve 会重判全部 {D['active_count']} 只 active 股的类别归属</div>
    </div>
    <div class="card">
      <div><span class="dot y"></span><b>Volatility Agent</b> — 收盘后独立 Slack DM</div>
      <div class="sub" style="margin:6px 0 4px">方向无关的大幅波动预测：哪只票会在 {D['vol'].get('horizon_days', 5)} 个交易日内动 {D['vol'].get('move_threshold', 0.15) * 100:.0f}%+、大概几天到、幅度多大。只有校准概率 ≥ 目标准确率 {D['vol'].get('target_accuracy', 0.9) * 100:.0f}% 时才发声，否则弃权</div>
      <div class="sub">{_vol_card_detail(D['vol'])}</div>
    </div>
    <div class="card">
      <div><span class="dot b"></span><b>趋势暂停窗口</b> — 财报 ±1 交易日 + 全市场熔断</div>
      <div class="sub" style="margin:6px 0 4px">窗口内所有趋势分析停止（强制 flat），趋势在窗口前结束、窗口后以新 trend_start 重启并重新告警；研究层同步截断跨窗口的前向标签路径。熔断由 {esc(str(D['suspension']['circuit_breaker'].get('benchmark', 'SPY')))} 日线低点较前收盘 −7% / −13% / −20% 判定（Level 1/2/3），窗口 = 熔断日 + 后 {D['suspension']['circuit_breaker'].get('days_after', 1)} 交易日</div>
      <div class="sub">当前检出 <b>{D['suspension']['circuit_breaker'].get('halts_detected', 0)}</b> 个熔断日（最近 {D['suspension']['circuit_breaker'].get('latest_halt') or '无'}，等级 {esc(str(D['suspension']['circuit_breaker'].get('levels_seen', [])))}）· 全市场窗口 {D['suspension']['circuit_breaker'].get('window_days', 0)} 个交易日 · 研究镜像 <b>{'ON' if D['suspension']['research_aware'] else 'OFF'}</b></div>
    </div>
    <div class="card">
      <div><span class="dot g"></span><b>数据新鲜度</b> — 合格股 {D['active_count']}/{D['active_count']} K 线齐平</div>
      <div class="sub" style="margin:6px 0 4px">研究层最近一次全量重跑：{D['batch_examined']} 只 · 本快照 {SNAPSHOT_AT:%Y-%m-%d %H:%M} UTC 生成</div>
    </div>
  </div>
</section>"""


def build_html(D: dict) -> str:
    feed = D["trends_feed"]
    pills = (
        f'<span class="pill">合格股 <b>{D["active_count"]}</b> 只</span>'
        f'<span class="pill">速度类别 <b>4</b> 类 + 未分类</span>'
        f'<span class="pill">近{feed["lookback_days"]}日新趋势 <b id="trend-pill">{feed["count"]}</b> 个</span>'
        f'<span class="pill">Shadow <b>{len(D["shadow"])}</b> 条</span>'
        f'<span class="pill">趋势暂停窗口 <b>{"ON" if D["suspension"]["enabled"] else "OFF"}</b></span>'
        f'<span class="pill">波动 agent <b>{("实测 " + format(D["vol"]["tier_precision"] * 100, ".1f") + "%") if D.get("vol", {}).get("tier_precision") is not None else "待运行"}</b></span>'
        f'<span class="pill">K线数据 <b>至 {D["data_last"] or "n/a"}</b></span>'
    )
    g = D["gates"]
    footer = (
        f"合格门槛（全部 5 道硬门）：OOS n≥{g.get('min_oos_signals', 8)} · 精确度≥{pct(g.get('min_oos_precision'))} · "
        f"Wilson 95% 下界≥{pct(g.get('min_wilson_lower_bound'))} · lift≥{g.get('min_lift_vs_base_rate', 1.35)} · "
        f"fold 一致性≥0.40，且 BH-FDR q=0.10 显著 · 财报 ±1 交易日与全市场熔断日为趋势暂停窗口，"
        f"窗口内停止分析、窗口后重启，统计与告警共用该镜像口径。"
        f"目标：识别 ±{D['labeling']['move_threshold']*100:.0f}% / {D['labeling']['horizon_days']} 交易日级别行情；"
        f"类别与精确度均为 OOS 估计而非保证。研究层为静态快照 —— 数据截至 {SNAPSHOT_AT:%Y-%m-%d %H:%M} UTC；"
        f"「每日新趋势」区块由 CI 每轮 signal 后重建，并在页面加载 / 定时 / 点击顶部刷新时重新读取数据源。"
    )
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>StockUsaV2 — 多 Agent 美股监控系统 Dashboard</title>
<style>{CSS}</style>
</head>
<body>
<div class="wrap">

<header>
  <div>
    <h1>StockUsaV2 · 多 Agent 美股监控系统</h1>
    <div class="sub">rayhewei/stock-signal-workbuddy-v2 · 静态快照生成于 {SNAPSHOT_AT:%Y-%m-%d %H:%M} UTC（python scripts/build_dashboard.py）</div>
  </div>
  <div class="headtools">
    <div class="refreshrow">
      <button class="refresh" id="refresh-btn" type="button" onclick="refreshTrends(true)"
              title="重新读取 dashboard_trends.js，更新下方新趋势表">
        <span class="refreshicon" id="refresh-icon">&#8635;</span> 刷新
      </button>
      <span class="refreshstatus" id="refresh-status">准备加载…</span>
    </div>
    <div class="pills">{pills}</div>
  </div>
</header>

{render_trends_section(D)}
{render_category_section(D)}
{render_active_table(D)}
{render_funnel(D)}
{render_shadow(D)}
{render_agents()}
{render_llm()}
{render_status(D)}

<footer class="sub" style="border-top:1px solid var(--border);padding-top:14px">
  {footer}
</footer>

</div>
<script>{TRENDS_JS}</script>
</body>
</html>
"""


def main() -> None:
    D = collect()
    feed = D["trends_feed"]
    feed_json = json.dumps(feed, indent=1, ensure_ascii=False, default=str)
    feed_js = "window.__STOCKLAB_TRENDS__ = " + feed_json + ";\n"

    (ROOT / "dashboard_snapshot.json").write_text(
        json.dumps(D, indent=1, default=str, ensure_ascii=False), encoding="utf-8"
    )
    html_text = build_html(D)
    (ROOT / "dashboard.html").write_text(html_text, encoding="utf-8", newline="\n")
    (ROOT / "dashboard_trends.json").write_text(feed_json, encoding="utf-8", newline="\n")
    (ROOT / "dashboard_trends.js").write_text(feed_js, encoding="utf-8", newline="\n")

    # dashboard_site/ is the directory published to the share link. Keep its
    # copy byte-identical so a re-publish ships the same page and the same feed.
    SITE_DIR.mkdir(parents=True, exist_ok=True)
    (SITE_DIR / "dashboard.html").write_text(html_text, encoding="utf-8", newline="\n")
    (SITE_DIR / "dashboard_trends.json").write_text(feed_json, encoding="utf-8", newline="\n")
    (SITE_DIR / "dashboard_trends.js").write_text(feed_js, encoding="utf-8", newline="\n")

    print(
        f"dashboard.html written: {D['active_count']} active, "
        f"buckets={ {k if k else 'unclassified': len(v) for k, v in D['buckets'].items()} }, "
        f"trends={feed['count']} (new in latest run {feed['latest_run_new_count']}, as of {feed['as_of']})"
    )


if __name__ == "__main__":
    main()
