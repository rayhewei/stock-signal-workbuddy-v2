"""A/B the earnings-blackout research mirror on the same symbols.

Runs `research_symbol` twice per symbol - once with the mirror on, once off -
and prints the deltas. This is how the size of the earnings effect gets
*measured* rather than asserted: same data, same folds, same seed, one switch.

Usage:
    python scripts/research_ab.py AA AAPL MARA ...
    python scripts/research_ab.py            # defaults to the live registry
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stocklab import research, store  # noqa: E402


def _run(symbol: str, settings: dict, aware: bool) -> dict:
    s = copy.deepcopy(settings)
    # `trend_suspension.research_aware` is the live switch now; the legacy
    # earnings_blackout key is kept in sync so older settings files still A/B
    # the same way. Turning it off disables BOTH window sources in the mirror.
    s.setdefault("trend_suspension", {})["research_aware"] = aware
    s.setdefault("earnings_blackout", {})["research_aware"] = aware
    return research.research_symbol(symbol, settings=s, verbose=False)


def _row(tag: str, r: dict) -> str:
    best = r.get("best") or {}
    oos = best.get("oos") or {}
    return (
        f"{tag:6s} qualified={str(r.get('qualified')):5s} "
        f"n={oos.get('n', 0):3d} prec={oos.get('precision', 0):.3f} "
        f"lb={oos.get('wilson_lb', 0):.3f} lift={best.get('lift', 0):.2f} "
        f"rule={best.get('strategy', '-')}"
    )


def main(argv: list[str]) -> int:
    settings = research.load_settings()
    symbols = argv or [
        s for s, e in (store.read_registry().get("symbols") or {}).items() if e.get("status") in {"active", "watch"}
    ]
    if not symbols:
        print("no symbols")
        return 1

    out = []
    for sym in symbols:
        try:
            on = _run(sym, settings, True)
            off = _run(sym, settings, False)
        except Exception as exc:  # noqa: BLE001
            print(f"{sym}: ERROR {type(exc).__name__}: {exc}")
            continue
        b_on, b_off = on.get("best") or {}, off.get("best") or {}
        o_on, o_off = b_on.get("oos") or {}, b_off.get("oos") or {}
        out.append(
            {
                "symbol": sym,
                "mirror_on": {
                    "qualified": on.get("qualified"),
                    "n": o_on.get("n", 0),
                    "precision": o_on.get("precision", 0.0),
                    "wilson_lb": o_on.get("wilson_lb", 0.0),
                    "lift": b_on.get("lift", 0.0),
                    "rule": b_on.get("strategy"),
                },
                "mirror_off": {
                    "qualified": off.get("qualified"),
                    "n": o_off.get("n", 0),
                    "precision": o_off.get("precision", 0.0),
                    "wilson_lb": o_off.get("wilson_lb", 0.0),
                    "lift": b_off.get("lift", 0.0),
                    "rule": b_off.get("strategy"),
                },
                "blackout": on.get("earnings_blackout"),
            }
        )
        print(f"\n== {sym}  (masked bars: {(on.get('earnings_blackout') or {}).get('bars_masked')})")
        print("  " + _row("ON", on))
        print("  " + _row("OFF", off))

    deltas = [o for o in out if o["mirror_on"]["n"] != o["mirror_off"]["n"]]
    print(f"\nsummary: {len(out)} symbols, {len(deltas)} with a changed OOS sample")
    Path("StockData/_reports/research_ab.json").parent.mkdir(parents=True, exist_ok=True)
    Path("StockData/_reports/research_ab.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("written: StockData/_reports/research_ab.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
