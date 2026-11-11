"""One-time Slack DM pairing.

The bot token has only `chat:write`, so it cannot look up your member ID.
But the app token (Socket Mode) receives an event the moment you DM the bot.
This script listens for that first DM, captures your user ID, and writes it
into config/settings.yaml (slack.dm_user_id). After pairing, every signal run
delivers to your DMs automatically - no channel invite, no extra scopes.

Usage:
  SLACK_APP_TOKEN=xapp-... python scripts/slack_pair.py

Then send any direct message to the bot in Slack. The script exits on its own.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import requests  # noqa: E402

BOT_TOKEN = os.environ.get("SLACK_BOT_TOKEN", "")
APP_TOKEN = os.environ.get("SLACK_APP_TOKEN", "")
SETTINGS = ROOT / "config" / "settings.yaml"


def get_ws_url() -> str:
    r = requests.post(
        "https://slack.com/api/apps.connections.open",
        headers={"Authorization": f"Bearer {APP_TOKEN}"},
        timeout=25,
    )
    data = r.json()
    if not data.get("ok"):
        raise RuntimeError(f"apps.connections.open failed: {data.get('error')}")
    return data["url"]


def bot_user_id() -> str | None:
    if not BOT_TOKEN:
        return None
    r = requests.post(
        "https://slack.com/api/auth.test",
        headers={"Authorization": f"Bearer {BOT_TOKEN}"},
        timeout=25,
    ).json()
    return r.get("user_id") if r.get("ok") else None


def save_dm_user(user_id: str, username: str | None) -> None:
    import yaml

    cfg = yaml.safe_load(SETTINGS.read_text(encoding="utf-8"))
    cfg.setdefault("slack", {})["dm_user_id"] = user_id
    SETTINGS.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"saved slack.dm_user_id = {user_id}" + (f" (@{username})" if username else ""))
    print("Signals will now be delivered to this user's DMs.")


def main() -> None:
    if not APP_TOKEN:
        print("Set SLACK_APP_TOKEN (xapp-...) first.")
        sys.exit(1)

    try:
        import websocket  # websocket-client
    except ImportError:
        print("pip install websocket-client")
        sys.exit(1)

    bot_id = bot_user_id()
    print("Waiting for your DM to the bot... (send any message; Ctrl-C to abort)")

    url = get_ws_url()
    ws = websocket.create_connection(url, timeout=420)
    print("socket connected, listening for events")

    try:
        while True:
            raw = ws.recv()
            if not raw:
                continue
            msg = json.loads(raw)

            if msg.get("type") == "hello":
                print("hello received; listening")
                continue
            if msg.get("type") == "disconnect":
                print("server asked to reconnect; reconnecting")
                time.sleep(2)
                ws = websocket.create_connection(get_ws_url(), timeout=420)
                continue

            # Socket Mode requires an ack for every envelope, promptly.
            env_id = msg.get("envelope_id")
            if env_id:
                ws.send(json.dumps({"envelope_id": env_id}))

            if msg.get("type") == "events_api":
                event = (msg.get("payload") or {}).get("event") or {}
                if event.get("type") == "message" and event.get("channel_type") == "im":
                    user = event.get("user")
                    if user and user != bot_id:
                        text = event.get("text", "")
                        print(f"DM event from user {user}: {text[:60]!r}")
                        save_dm_user(user, None)
                        ws.close()
                        return
    except KeyboardInterrupt:
        print("aborted")
    finally:
        try:
            ws.close()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()
