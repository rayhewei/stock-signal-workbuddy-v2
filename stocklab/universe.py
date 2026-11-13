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


def shadow_symbols() -> list[str]:
    """Symbols holding a silent discovery rule that is still awaiting live evidence.

    A shadow rule resolves only when its symbol keeps producing bars. Discovery can
    nominate a name that is not part of the live universe, so those names have to be
    ingested too - otherwise the shadow period never ends and the rule sits in limbo
    forever, looking like patience while actually being starvation.
    """
    doc = _read(paths.CONFIG_DIR / "discovery_shadow.yaml", {})
    out: list[str] = []
    for entry in (doc.get("rules") or {}).values():
        if (entry or {}).get("status") != "shadow":
            continue
        sym = (entry or {}).get("symbol")
        if sym and sym not in out:
            out.append(sym)
    return out


BENCHMARK_SYMBOLS = ["SPY"]
"""Always-ingested benchmark frames powering the cross-sectional features.

Not part of the signal universe: nothing registers strategies on a benchmark,
but every tracked symbol's feature frame aligns against it, so it needs a
fresh daily bar exactly like the names that do."""


def tracked_symbols() -> list[str]:
    """Everything that needs a daily bar: live signals plus open shadow rules,
    plus the benchmark frames the cross-sectional features align against."""
    seen: set[str] = set()
    out: list[str] = []
    for sym in active_symbols() + shadow_symbols() + BENCHMARK_SYMBOLS:
        if sym not in seen:
            seen.add(sym)
            out.append(sym)
    return out


def add_promoted(symbol: str, meta: dict[str, Any]) -> None:
    path = paths.CONFIG_DIR / "universe_auto.yaml"
    auto = _read(path, {"symbols": {}})
    auto.setdefault("symbols", {})[symbol] = meta
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(auto, fh, sort_keys=True, allow_unicode=True)
