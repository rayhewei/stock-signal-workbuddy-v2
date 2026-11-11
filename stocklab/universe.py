"""Universe management with a clean separation of human and machine ownership.

config/universe.yaml       - human-curated core holdings + scout candidate pool.
                             Never machine-written, so hand comments survive.
config/universe_auto.yaml  - written only by the Scout agent. Symbols it promoted.
"""
from __future__ import annotations

from typing import Any

import yaml

from . import paths


def _read(path, default):
    if not path.exists():
        return default
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or default


def load() -> dict[str, Any]:
    human = _read(paths.CONFIG_DIR / "universe.yaml", {})
    auto = _read(paths.CONFIG_DIR / "universe_auto.yaml", {})
    merged = dict(human)
    merged["symbols"] = dict(human.get("symbols") or {})
    for sym, meta in (auto.get("symbols") or {}).items():
        if sym not in merged["symbols"]:
            merged["symbols"][sym] = {**meta, "tier": "promoted"}
    merged["start_date"] = human.get("start_date", "2021-01-01")
    return merged


def core_symbols() -> list[str]:
    u = load()
    return [s for s, m in u["symbols"].items() if (m or {}).get("tier") == "core"]


def active_symbols() -> list[str]:
    u = load()
    return [s for s, m in u["symbols"].items() if (m or {}).get("tier") in {"core", "promoted"}]


def candidate_pool() -> list[str]:
    u = load()
    return list(((u.get("scout") or {}).get("candidate_pool")) or [])


def add_promoted(symbol: str, meta: dict[str, Any]) -> None:
    path = paths.CONFIG_DIR / "universe_auto.yaml"
    auto = _read(path, {"symbols": {}})
    auto.setdefault("symbols", {})[symbol] = meta
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(auto, fh, sort_keys=True, allow_unicode=True)
