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
        # When did this stance begin? "since DATE (Nd)" - the single most useful
        # fact about a trend besides its direction, and new signals start today.
        since = ""
        if a.get("trend_start"):
            if a.get("trend_days") == 0:
                since = "  |  started *today*"
            else:
                since = f"  |  since *{a['trend_start']}* ({a.get('trend_days', '?')}d)"
        lines = [
            f"{flag}*{a['symbol']}*  {_dir_icon(a['direction'])}{since}",
            f"`{a['strategy']}`  |  price {a['price']:.2f}  |  day {_fmt_pct(a.get('change_pct'))}",
        ]
        if a.get("trend_start_price"):
            lines.append(
                f"trend start {a['trend_start_price']:.2f} \u2192 now {a['price']:.2f} "
                f"({_fmt_pct(a.get('trend_move_pct'))} since start)"
            )
        lines.extend(
            [
                f"target {_fmt_pct(a.get('target_pct', 0.15))} \u2192 {a['target_price']:.2f}  "
                f"|  stop {a['stop_price']:.2f}  |  ATR {a.get('atr_pct', 0) * 100:.1f}%",
                f"OOS precision {_fmt_pct_u(a.get('oos_precision'))} "
                f"(n={a.get('oos_n', 0)}, LB {_fmt_pct_u(a.get('wilson_lb'))}, lift {a.get('lift', 0):.2f}x)  "
                f"|  21d {_fmt_pct(a.get('roc21'))}",
            ]
        )
        # Speed category: symbol, direction and start date are already on the
        # first line; this adds the category's own target (e.g. +-11%), its
        # day window, the typical time-to-target in trading days and the
        # category's historical success rate.
        if a.get("category"):
            med = a.get("category_median_days")
            med_txt = f"typically ~{med:.0f} trading days" if med == med and med else "timing varies"
            mv = a.get("category_move") or 0.15
            lines.append(
                f":zap: *{a['category'].upper()}* \u2014 \u00b1{mv * 100:.0f}% in {a.get('category_window', '?')}  "
                f"|  {med_txt}  |  category success rate {_fmt_pct_u(a.get('category_success_rate'))}"
            )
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
