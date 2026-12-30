"""Slack delivery via the Web API (chat.postMessage + Block Kit).

Tokens come from the environment - never from a committed file:
  SLACK_BOT_TOKEN   xoxb-...
  SLACK_DM_USER_ID  U...   (the human receiving DM alerts)

Default delivery is a *direct message*: chat.postMessage accepts a raw user ID
as the channel and Slack opens the DM automatically - no channel membership,
no invite, no scopes beyond chat:write. Channel delivery remains available via
SLACK_CHANNEL_ID / SLACK_CHANNEL_NAME for operators who opt in.
"""
from __future__ import annotations

import datetime as dt
import os
import time
from typing import Any

import requests

API = "https://slack.com/api"


def _token() -> str:
    tok = os.environ.get("SLACK_BOT_TOKEN", "").strip()
    if not tok:
        raise RuntimeError("SLACK_BOT_TOKEN is not set")
    return tok


def enabled(settings: dict[str, Any] | None = None) -> bool:
    """Delivery kill switch: ``slack.enabled: false`` in settings stops DMs.

    Defaults to True so nothing changes unless explicitly switched off. Every
    caller still archives its decision with ``slack.skipped`` set - the point
    is to stop delivery, not to stop the audit trail.
    """
    if not isinstance(settings, dict):
        return True
    block = settings.get("slack")
    if not isinstance(block, dict):
        return True
    return bool(block.get("enabled", True))


def _call(method: str, payload: dict[str, Any], *, retries: int = 3) -> dict[str, Any]:
    last: dict[str, Any] = {}
    for attempt in range(retries):
        resp = requests.post(
            f"{API}/{method}",
            headers={"Authorization": f"Bearer {_token()}", "Content-Type": "application/json; charset=utf-8"},
            json=payload,
            timeout=25,
        )
        try:
            data = resp.json()
        except ValueError:
            data = {"ok": False, "error": f"non_json_{resp.status_code}"}
        if data.get("ok"):
            return data
        last = data
        if data.get("error") in {"ratelimited", "internal_error", "fatal_error"}:
            time.sleep(2 ** attempt + 1)
            continue
        break
    return last


def auth_test() -> dict[str, Any]:
    return _call("auth.test", {})


def list_channels(limit: int = 200) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    cursor = ""
    for _ in range(5):
        payload = {"limit": limit, "exclude_archived": True, "types": "public_channel,private_channel"}
        if cursor:
            payload["cursor"] = cursor
        data = _call("conversations.list", payload)
        if not data.get("ok"):
            break
        out.extend(data.get("channels", []))
        cursor = (data.get("response_metadata") or {}).get("next_cursor", "")
        if not cursor:
            break
    return out


def ensure_channel(preferred_name: str = "stock-signals") -> str:
    """Legacy channel-based destination. Kept for opt-in channel delivery.

    A DM destination (ensure_dm) is preferred for this system: it needs no
    channel membership and no extra scopes.
    """
    env_id = os.environ.get("SLACK_CHANNEL_ID", "").strip()
    if env_id:
        return env_id

    env_name = os.environ.get("SLACK_CHANNEL_NAME", "").strip()
    if env_name:
        return env_name if env_name.startswith("#") else f"#{env_name}"

    channels = list_channels()
    for ch in channels:
        if ch.get("name") == preferred_name:
            cid = ch["id"]
            if not ch.get("is_member"):
                _call("conversations.join", {"channel": cid})
            return cid

    # Name-based addressing: no scope needed, Slack resolves it.
    return f"#{preferred_name}"


def ensure_dm(settings: dict[str, Any] | None = None) -> str:
    """Resolve the DM destination - a Slack *user* ID, not a channel ID.

    chat.postMessage accepts a raw user ID as `channel` and Slack opens (or
    reuses) the DM automatically, so no im:write scope and no channel invite
    are required. Resolution order:

      1. SLACK_DM_USER_ID   - explicit, authoritative
      2. settings["slack"]["dm_user_id"] - committed config
      3. SLACK_CHANNEL_ID / SLACK_CHANNEL_NAME - an operator who set these
         wants channel delivery, honour it
      4. fail loudly with the pairing instructions
    """
    env_dm = os.environ.get("SLACK_DM_USER_ID", "").strip()
    if env_dm:
        return env_dm

    cfg = ((settings or {}).get("slack") or {})
    cfg_dm = str(cfg.get("dm_user_id") or "").strip()
    if cfg_dm:
        return cfg_dm

    env_id = os.environ.get("SLACK_CHANNEL_ID", "").strip()
    if env_id:
        return env_id
    env_name = os.environ.get("SLACK_CHANNEL_NAME", "").strip()
    if env_name:
        return env_name if env_name.startswith("#") else f"#{env_name}"

    raise RuntimeError(
        "No DM destination configured. Either set the SLACK_DM_USER_ID secret to your "
        "Slack member ID (U...), or send any DM to the bot and run "
        "`python scripts/slack_pair.py` to capture it automatically."
    )


def post_message(channel: str, text: str, blocks: list[dict] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {"channel": channel, "text": text, "unfurl_links": False, "unfurl_media": False}
    if blocks:
        payload["blocks"] = blocks
    resp = _call("chat.postMessage", payload)
    if not resp.get("ok"):
        err = resp.get("error")
        if err in {"not_in_channel", "channel_not_found"}:
            raise RuntimeError(
                f"Slack cannot post to '{channel}' ({err}). Invite the bot to the channel: "
                f"/invite @<your-bot-name> in that channel, or set the SLACK_CHANNEL_ID secret."
            )
        if err in {"user_not_found", "could_not_dm"}:
            raise RuntimeError(
                f"Slack cannot DM '{channel}' ({err}). The DM user ID is wrong or the "
                f"account does not allow bot DMs. Re-run scripts/slack_pair.py or fix "
                f"the SLACK_DM_USER_ID secret."
            )
    return resp


# --------------------------------------------------------------------------- #
# message construction
# --------------------------------------------------------------------------- #
def _dir_icon(direction: int) -> str:
    # Explicit arrows + words so the signal never depends on colour convention.
    return "\U0001F7E5 \u25B2 BULLISH" if direction > 0 else "\U0001F7E9 \u25BC BEARISH" if direction < 0 else "\u25AC NEUTRAL"


def _fmt_pct(x: float | None) -> str:
    if x is None or x != x:
        return "n/a"
    return f"{x * 100:+.1f}%"


def _fmt_pct_u(x: float | None) -> str:
    """Unsigned percent - for stats (precision, LB) where a sign is meaningless."""
    if x is None or x != x:
        return "n/a"
    return f"{x * 100:.1f}%"


def _money(x: float | None) -> str:
    if x is None or x != x:
        return "n/a"
    return f"${float(x):,.2f}"


def _trend_target(a: dict) -> float | None:
    """Fixed target anchored at the trend start.

    Older artifacts (and unit-test fixtures) may not carry the precomputed
    level; derive it from the start price and the applicable move threshold.
    """
    tp = a.get("trend_target_price")
    if tp is not None and tp == tp:
        return float(tp)
    sp = a.get("trend_start_price")
    mv = a.get("category_move") or a.get("trend_target_pct") or a.get("target_pct")
    if not sp or not mv or not a.get("direction"):
        return None
    sign = 1 if a["direction"] > 0 else -1
    return float(sp) * (1 + sign * float(mv))


def _trend_line(a: dict) -> str | None:
    """The facts a trader needs before acting, on one line.

    symbol + direction are line 1; this line carries the rest: trend start
    date, expected end date, expected duration in trading days (with elapsed
    progress), the success rate with its sample size, and the fixed target
    price anchored at the trend's start bar.
    """
    if not a.get("direction"):
        return None
    parts: list[str] = []
    if a.get("trend_start"):
        parts.append(f"start *{a['trend_start']}*")
    if a.get("expected_end"):
        mark = " (passed)" if a.get("expected_end_passed") else ""
        parts.append(f"est. end *{a['expected_end']}*{mark}")
    days = a.get("expected_days")
    if days:
        elapsed = a.get("trend_days")
        if elapsed == 0:
            prog = "started today"
        elif elapsed is None:
            prog = None
        elif elapsed > days:
            prog = f"day {elapsed}, {elapsed - days}d past estimate"
        else:
            prog = f"day {elapsed} of {days}"
        parts.append(f"*{days} trading days*" + (f" ({prog})" if prog else ""))
    rate = a.get("success_rate")
    if rate is not None and rate == rate:
        src = a.get("success_rate_source")
        if src and src != "oos":
            parts.append(f"success *{_fmt_pct_u(rate)}* ({str(src).upper()} category)")
        else:
            parts.append(
                f"success *{_fmt_pct_u(rate)}* "
                f"({a.get('oos_hits', 0)}/{a.get('oos_n', 0)} OOS)"
            )
    tp = _trend_target(a)
    if tp is not None:
        mv = a.get("category_move") or a.get("trend_target_pct") or a.get("target_pct") or 0.15
        sign = "+" if a["direction"] > 0 else "\u2212"
        parts.append(f"target *{_money(tp)}* ({sign}{float(mv) * 100:.0f}% from start)")
    return "  \u00b7  ".join(parts) if parts else None


def build_signal_message(alerts: list[dict], session: str, meta: dict[str, Any]) -> tuple[str, list[dict]]:
    """Operator-grade digest. Numbers first, prose last."""
    now_et = dt.datetime.now(dt.timezone.utc).astimezone(dt.timezone(dt.timedelta(hours=-5)))
    title = {
        "preclose": "1h before close - new trend signals",
        "postclose": "1h after close - extended-hours trend signals",
    }.get(session, "signal update")

    new_count = sum(1 for a in alerts if a.get("is_new"))
    head = f"*{title}*  |  {now_et:%Y-%m-%d %H:%M} ET  |  {new_count} new / {len(alerts)} tracked"

    blocks: list[dict] = [
        {"type": "header", "text": {"type": "plain_text", "text": f"StockLab - {title}", "emoji": True}},
        {"type": "context", "elements": [{"type": "mrkdwn", "text": head}]},
        {"type": "divider"},
    ]

    if not alerts:
        blocks.append(
            {"type": "section", "text": {"type": "mrkdwn", "text": "_No stance changes today. Nothing to action._"}}
        )

    for a in alerts[:12]:
        flag = "\U0001F195 " if a.get("is_new") else ""
        # Suppressed new signals keep their context line but lose the NEW tag:
        # the operator sees WHAT was withheld and WHY, instead of wondering.
        if not a.get("is_new") and a.get("blackout"):
            flag = "\u23F8 "
        lines = [f"{flag}*{a['symbol']}*  {_dir_icon(a['direction'])}"]
        trend = _trend_line(a)
        if trend:
            lines.append(trend)
        lines.append(
            f"`{a['strategy']}`  |  price {a['price']:.2f}  |  day {_fmt_pct(a.get('change_pct'))}"
        )
        if a.get("trend_start_price"):
            lines.append(
                f"trend start {a['trend_start_price']:.2f} \u2192 now {a['price']:.2f} "
                f"({_fmt_pct(a.get('trend_move_pct'))} since start)"
            )
        # The trend line already states the rate this stock is judged by. When
        # that rate IS the OOS precision, repeat only the sample and error
        # bounds here instead of printing the same percentage twice.
        p = a.get("oos_precision") or 0.0
        shown = a.get("success_rate")
        if shown is not None and shown == shown and abs(p - shown) < 1e-9:
            oos_head = f"OOS hits {a.get('oos_hits', 0)}/{a.get('oos_n', 0)}"
        else:
            oos_head = f"OOS precision {_fmt_pct_u(p)} (n={a.get('oos_n', 0)})"
        # The trend line above carries the FIXED target from the start bar.
        # This line is the rolling take-profit/stop pair off TODAY's price;
        # label it so the two levels are never confused with each other.
        dir_sign = 1 if a.get("direction", 0) > 0 else -1
        rolling_pct = (a.get("target_pct") or 0.15) * dir_sign
        lines.extend(
            [
                f"rolling target {_fmt_pct(rolling_pct)} \u2192 {_money(a.get('target_price'))} (from now)  "
                f"|  stop {_money(a.get('stop_price'))}  |  ATR {a.get('atr_pct', 0) * 100:.1f}%",
                f"{oos_head}  "
                f"(LB {_fmt_pct_u(a.get('wilson_lb'))}, lift {a.get('lift', 0):.2f}x)  "
                f"|  21d {_fmt_pct(a.get('roc21'))}",
            ]
        )
        # Category: its own target/window plus the date the claim expires. The
        # rate itself is already on the trend line, so it is not repeated here.
        if a.get("category"):
            med = a.get("category_median_days")
            med_txt = f"typically ~{med:.0f} trading days" if med == med and med else "timing varies"
            mv = a.get("category_move") or 0.15
            line = (
                f":zap: *{a['category'].upper()}* \u2014 \u00b1{mv * 100:.0f}% in "
                f"{a.get('category_window', '?')}  |  {med_txt}"
            )
            if a.get("deadline_end"):
                line += f"  |  window closes {a['deadline_end']}"
            lines.append(line)
        if a.get("note"):
            lines.append(f"_{a['note']}_")
        # Upcoming report date: the one event most likely to end or gap this
        # trend. "in Nd" trading-day distance is not needed - the date alone.
        if a.get("next_earnings") and not a.get("blackout"):
            lines.append(f":calendar: next earnings *{a['next_earnings']}*")
        blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": "\n".join(lines)}})

    blocks.append({"type": "divider"})
    blocks.append(
        {
            "type": "context",
            "elements": [
                {
                    "type": "mrkdwn",
                    "text": (
                        f"Data: {meta.get('data_status', 'unknown')}  |  "
                        f"session: {meta.get('market_status', 'n/a')}  |  "
                        f"registry v{meta.get('registry_version', 1)}  |  "
                        "Precision is measured out-of-sample, not guaranteed. Not investment advice."
                    ),
                }
            ],
        }
    )
    return head, blocks


# --------------------------------------------------------------------------- #
# volatility agent digest
# --------------------------------------------------------------------------- #
def _vol_line(a: dict) -> str:
    """One call, in the operator's own words: ticker, when, how big."""
    thr = float(a.get("threshold") or 0.15)
    H = int(a.get("horizon_days") or 5)
    parts = [
        f"*{a['symbol']}*  \u2014  {thr * 100:.0f}%+ move within *{H} sessions*",
        f"window *{a.get('window_start')}* \u2192 *{a.get('window_end')}*",
    ]
    days = a.get("expected_days")
    if days:
        p75 = a.get("expected_days_p75")
        txt = f"typically ~*{days}* session{'s' if days != 1 else ''}"
        if p75 and p75 != days:
            txt += f" (75% by {p75})"
        parts.append(txt)
    mv = a.get("move_estimate")
    if mv is not None and mv == mv:
        lo, hi = a.get("move_p25"), a.get("move_p75")
        rng = f" (IQR {lo * 100:.1f}\u2013{hi * 100:.1f}%)" if lo and hi else ""
        parts.append(f"est. move *\u00b1{mv * 100:.1f}%*{rng}")
    p = a.get("probability")
    if p is not None and p == p:
        parts.append(f"p=*{p * 100:.1f}%*")
    return "  \u00b7  ".join(parts)


def _vol_why(a: dict) -> str:
    bits = []
    hf = a.get("hist_freq")
    if hf is not None:
        bits.append(f"5d big-move rate {hf * 100:.1f}%")
    if a.get("atr"):
        bits.append(f"ATR {a['atr'] * 100:.1f}%")
    if a.get("amp20"):
        bits.append(f"20d range {a['amp20'] * 100:.1f}%")
    if a.get("vol_ratio"):
        bits.append(f"vol {a['vol_ratio']:.1f}\u00d7 normal")
    if a.get("last5") is not None:
        bits.append(f"last 5d {a['last5'] * 100:+.1f}%")
    return "  \u00b7  ".join(bits)


def build_vol_message(payload: dict) -> tuple[str, list[dict]]:
    """Digest for the volatility agent.

    Every claim in this message is falsifiable and the falsification is printed
    underneath it: the accuracy line is the measured out-of-sample precision of
    exactly this rule, not of the model in the abstract.
    """
    alerts = payload.get("alerts") or []
    tiers = payload.get("tiers") or {}
    policy = payload.get("policy") or {}
    as_of = payload.get("as_of") or "n/a"
    H = (payload.get("config") or {}).get("horizon_days") or 5

    prec = tiers.get("precision")
    n = tiers.get("n_called")
    lb = tiers.get("wilson_lb")
    target = tiers.get("target_accuracy") or policy.get("target_accuracy")
    base = tiers.get("base_rate")
    met = tiers.get("target_met")

    head = (f"*Volatility agent*  |  close {as_of}  |  {len(alerts)} call"
            f"{'s' if len(alerts) != 1 else ''}  |  looking {H} sessions ahead")

    blocks: list[dict] = [
        {"type": "header", "text": {"type": "plain_text",
                                    "text": "StockLab - large-move watch", "emoji": True}},
        {"type": "context", "elements": [{"type": "mrkdwn", "text": head}]},
    ]

    focus = payload.get("focus") or []
    if focus:
        shown = ", ".join(focus)
        blocks.append({"type": "context", "elements": [
            {"type": "mrkdwn",
             "text": (f"scope: {len(focus)} names only \u2014 {shown}. "
                      f"The model is still trained on the whole pool; the scope only limits "
                      f"which names may be called.")}]})
    blocks.append({"type": "divider"})

    for a in alerts:
        lines = [_vol_line(a)]
        why = _vol_why(a)
        if why:
            lines.append(f"_{why}_")
        lines.append("size for a two-way move; this is a volatility call, not a direction call")
        blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": "\n".join(lines)}})

    watch = payload.get("watch") or []
    if watch:
        w = "  \u00b7  ".join(f"{x['symbol']} {x['probability'] * 100:.0f}%" for x in watch)
        blocks.append({"type": "context", "elements": [
            {"type": "mrkdwn", "text": f"next in line (below the {policy.get('tau', 0) * 100:.0f}% bar): {w}"}]})

    sup = payload.get("suppressed") or []
    if sup:
        s = "  \u00b7  ".join(
            f"{x['symbol']} (\u03c1{x['corr']:+.2f} vs {x['correlated_with']})" for x in sup)
        blocks.append({"type": "context", "elements": [
            {"type": "mrkdwn", "text": f"same bet, not a second one - suppressed: {s}"}]})

    blocks.append({"type": "divider"})

    if prec is not None:
        verdict = "target met" if met else "TARGET MISSED"
        acc = (f"Measured on this exact rule, out of sample: *{prec * 100:.1f}%* "
               f"({int(round(prec * n))}/{n} calls reached \u00b115% within {H} sessions)")
        acc += f"  |  95% lower bound {lb * 100:.1f}%  |  target {target * 100:.0f}% \u2192 {verdict}"
        if base is not None:
            acc += f"\nUnconditional base rate over the same bars: {base * 100:.1f}% (lift {tiers.get('lift_vs_base')}\u00d7)"
        blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": acc}})

    folds = payload.get("per_fold") or []
    ft = payload.get("focus_tiers") or {}
    if ft:
        fn = int(ft.get("n_called") or 0)
        fp = ft.get("precision")
        if ft.get("reliable") and fp is not None:
            flb = ft.get("wilson_lb")
            txt = (f"Restricted to this scope: *{fp * 100:.1f}%* over {fn} calls"
                   + (f", 95% lower bound {flb * 100:.1f}%" if flb is not None else "")
                   + f"  |  base rate on these names {ft.get('base_rate', 0) * 100:.1f}%")
        elif fn:
            txt = (f"Restricted to this scope: only {fn} out-of-sample calls \u2014 below the "
                   f"{40}-call floor, so this subset's accuracy is *unmeasured*. The number "
                   f"above describes the rule, not these {len(payload.get('focus') or [])} names.")
        else:
            txt = ("Restricted to this scope: the rule has never fired on these names in "
                   "backtest \u2014 any rate quoted here would be invented.")
        blocks.append({"type": "context", "elements": [{"type": "mrkdwn", "text": txt}]})

    if folds:
        f = "  ".join(f"f{x['fold']}:{x['n_called']}@{x['precision'] * 100:.0f}%"
                      for x in folds if x.get("n_called"))
        blocks.append({"type": "context", "elements": [
            {"type": "mrkdwn", "text": f"per-fold (calls@precision): {f}"}]})

    blocks.append({"type": "context", "elements": [{
        "type": "mrkdwn",
        "text": ("Direction is deliberately not claimed: at this horizon the sign is close to a coin flip. "
                 "Past calibration does not guarantee future accuracy. Not investment advice."),
    }]})
    return head, blocks
