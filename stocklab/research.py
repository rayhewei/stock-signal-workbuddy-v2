"""Per-symbol strategy research and qualification.

Produces, for each symbol, a verdict backed by evidence:
  * the best strategy by out-of-sample lower-bound precision
  * the raw in-sample optimum, for comparison (the "100% accuracy" that isn't real)
  * lift over a direction-matched random baseline
  * a pass/fail against every configured gate, with the failing reason named
"""
from __future__ import annotations

import datetime as dt
import json
from typing import Any

import numpy as np
import pandas as pd
import yaml

from . import backtest, earnings as earnings_mod, indicators, labeling, paths, sources, store, strategies


def load_settings() -> dict[str, Any]:
    with open(paths.CONFIG_DIR / "settings.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _param_key(params: dict) -> str:
    return json.dumps(params, sort_keys=True, separators=(",", ":"))


def null_precision(bull_share: float, bull_rate: float, bear_rate: float) -> float:
    """Precision a direction-matched coin flip would score. The fair baseline."""
    return max(1e-9, bull_share * bull_rate + (1 - bull_share) * bear_rate)


def category_specs(settings: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalised speed-category specs, in config order (order = priority).

    Example (settings.yaml `labeling.categories`):
      turbo - +-11% within 5 trading days, success > 90%
      rapid - +-15% within 15 trading days, success > 90%
      fast  - +-15% within 21 trading days, success > 80%
      slow  - +-15% in 22-33 trading days, success > 80%
    """
    out: list[dict[str, Any]] = []
    for raw in (settings["labeling"].get("categories") or []):
        out.append(
            {
                "name": str(raw["name"]),
                "move_threshold": float(raw["move_threshold"]),
                "max_days": int(raw["max_days"]),
                "min_days": int(raw.get("min_days") or 1),
                "min_success": float(raw["min_success"]),
            }
        )
    return out


def assign_category(oos: dict[str, Any], specs: list[dict[str, Any]]) -> dict[str, Any]:
    """Assign the FIRST configured category whose success bar the stock clears.

    `oos["categories"]` carries per-category stats from score_events: hits,
    rate (hits / ALL resolved signals) and median trading days to target.
    A stock earns `name` when that category's rate strictly exceeds its
    min_success; spec order is the priority, so a turbo stock is never
    reported as merely fast. None = qualified but unclassified.

    Rates use ALL resolved signals as the denominator, so a category rate can
    never exceed overall precision and categories stay comparable.
    """
    cats = oos.get("categories") or {}
    n = int(oos.get("n", 0) or 0)
    name = None
    for spec in specs:
        c = cats.get(spec["name"])
        if c and n > 0 and float(c.get("rate", 0.0)) > spec["min_success"]:
            name = spec["name"]
            break
    return {"name": name, "cats": cats}


def research_symbol(
    symbol: str,
    df: pd.DataFrame | None = None,
    settings: dict[str, Any] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    settings = settings or load_settings()
    if df is None:
        df = store.read_daily(symbol)
    if df.empty or len(df) < 400:
        return {"symbol": symbol, "qualified": False, "reason": "insufficient_history", "bars": int(len(df))}

    features = indicators.build_features(df, store.read_benchmark())
    px = features["close"]
    lab_cfg = settings["labeling"]

    # Unified trend-suspension mirror (earnings + market-wide circuit breaker),
    # built BEFORE labeling so forward paths can be truncated at the first
    # window. Live force-closes a trend on the last bar before an event; research
    # must not let that trend borrow post-event prices to earn a hit.
    from . import suspension

    blocked = None
    suspension_meta: dict[str, Any] = {"enabled": False}
    if suspension.research_aware(settings):
        try:
            blocked = suspension.mask(df["date"], symbol, settings)
        except Exception as exc:  # noqa: BLE001 - research must not die on calendar issues
            blocked = None
            suspension_meta = {"enabled": True, "error": type(exc).__name__}
        if blocked is not None:
            suspension_meta = {
                "enabled": True,
                "bars_masked": int(np.sum(blocked)),
                "share_of_bars": round(float(np.mean(blocked)), 4),
                "circuit_breaker": suspension.config(settings).get("circuit_breaker", {}),
            }
    blackout_meta = suspension_meta  # keep the report key stable for A/B tooling

    labels_df = labeling.forward_labels(
        px,
        horizon=int(lab_cfg["horizon_days"]),
        threshold=float(lab_cfg["move_threshold"]),
        mode=str(lab_cfg["direction_rule"]),
        blocked=blocked,
    )
    labels = labels_df["label"].to_numpy(dtype=float)
    fwd_end = labels_df["fwd_end"].to_numpy(dtype=float)
    fwd_max = labels_df["fwd_max"].to_numpy(dtype=float)
    fwd_min = labels_df["fwd_min"].to_numpy(dtype=float)
    dtt = labels_df["days_to_target"].to_numpy(dtype=float)

    # Speed categories: per-spec, direction-aware days-to-threshold arrays.
    # Distinct thresholds (e.g. 0.11 and 0.15) are computed once each, then
    # stacked into cat_dtt[spec, bar, {up, dn}] for score_events.
    cat_specs = category_specs(settings)
    cat_dtt: np.ndarray | None = None
    if cat_specs:
        horizon = int(lab_cfg["horizon_days"])
        days_cache: dict[float, tuple[np.ndarray, np.ndarray]] = {}
        cat_dtt = np.full((len(cat_specs), len(labels), 2), np.nan)
        for ci, spec in enumerate(cat_specs):
            thr = spec["move_threshold"]
            if thr not in days_cache:
                days_cache[thr] = labeling.days_to_move(px, thr, horizon, blocked)
            cat_dtt[ci, :, 0], cat_dtt[ci, :, 1] = days_cache[thr]

    bundles: dict[str, dict[str, dict]] = {}
    for spec in strategies.SPECS:
        combos: dict[str, dict] = {}
        for params in spec.candidates():
            try:
                sig = strategies.signal_for(spec.name, params, features).to_numpy(dtype=float)
            except Exception:
                continue
            combos[_param_key(params)] = {"params": params, "signal": sig}
        if combos:
            bundles[spec.name] = combos

    val = settings["validation"]
    fast_days = 21  # legacy diagnostic split; classification uses cat_specs
    results = backtest.walk_forward_select(
        bundles,
        labels,
        fwd_end,
        fwd_max,
        fwd_min,
        dtt,
        n_folds=int(val["n_folds"]),
        embargo=int(val["embargo_days"]),
        min_train=int(val["min_train_bars"]),
        min_train_events=4,
        blocked=blocked,
        fast_days=fast_days,
        cat_specs=cat_specs or None,
        cat_dtt=cat_dtt,
    )
    # Strategy *combinations*: top-K from distinct families, required to agree.
    family_of = {s.name: s.family for s in strategies.SPECS}
    try:
        results.update(
            backtest.walk_forward_ensemble(
                bundles,
                family_of,
                labels,
                fwd_end,
                fwd_max,
                fwd_min,
                dtt,
                ks=(2, 3),
                n_folds=int(val["n_folds"]),
                embargo=int(val["embargo_days"]),
                min_train=int(val["min_train_bars"]),
                min_train_events=4,
                blocked=blocked,
                fast_days=fast_days,
                cat_specs=cat_specs or None,
                cat_dtt=cat_dtt,
            )
        )
    except Exception as exc:  # noqa: BLE001
        store.log_line(f"{symbol}: ensemble skipped ({type(exc).__name__}: {exc})")

    ranked = backtest.rank_strategies(results, min_n=int(val["min_oos_signals"]))
    summary = labeling.label_summary(labels_df)
    base = float(summary.get("base_rate_any", 0.0))
    bull_rate = float(summary.get("bull_rate", 0.0))
    bear_rate = float(summary.get("bear_rate", 0.0))

    qualified = False
    verdict = "no_strategy_cleared_minimum_sample"
    best_block: dict[str, Any] = {}

    if ranked:
        best = ranked[0]
        oos = best.oos
        nprec = null_precision(oos["bull_share"], bull_rate, bear_rate)
        lift = oos["precision"] / nprec
        gates = {
            "min_oos_signals": (oos["n"] >= int(val["min_oos_signals"]), oos["n"]),
            "min_oos_precision": (oos["precision"] >= float(val["min_oos_precision"]), round(oos["precision"], 4)),
            "min_wilson_lower_bound": (oos["wilson_lb"] >= float(val["min_wilson_lower_bound"]), round(oos["wilson_lb"], 4)),
            "min_lift_vs_base_rate": (lift >= float(val["min_lift_vs_base_rate"]), round(lift, 3)),
            "param_stability": (best.param_stability >= 0.4, round(best.param_stability, 3)),
        }
        failed = [k for k, (ok, _) in gates.items() if not ok]
        qualified = not failed
        verdict = "qualified" if qualified else f"failed:{','.join(failed)}"
        best_block = {
            "strategy": best.strategy,
            "params": best.params,
            "oos": oos,
            "null_precision": round(nprec, 4),
            "lift": round(lift, 3),
            "param_stability": round(best.param_stability, 3),
            "in_sample_best": best.in_sample_best,
            "gates": {k: {"pass": v[0], "value": v[1]} for k, v in gates.items()},
            "folds": best.folds,
            "category": assign_category(oos, cat_specs),
        }

    runner_up = []
    for r in ranked[1:4]:
        runner_up.append(
            {
                "strategy": r.strategy,
                "params": r.params,
                "precision": round(r.oos["precision"], 4),
                "n": r.oos["n"],
                "wilson_lb": round(r.oos["wilson_lb"], 4),
            }
        )

    result = {
        "symbol": symbol,
        "qualified": qualified,
        "verdict": verdict,
        "bars": int(len(df)),
        "period": [df["date"].iloc[0].date().isoformat(), df["date"].iloc[-1].date().isoformat()],
        "label_stats": summary,
        "strategies_tested": len(bundles),
        "param_sets_tested": int(sum(len(c) for c in bundles.values())),
        "strategies_with_enough_oos": len(ranked),
        "earnings_blackout": blackout_meta,
        "best": best_block,
        "runner_up": runner_up,
    }

    # The honesty exhibit: how good the best in-sample rule looks vs reality.
    is_candidates = [r.in_sample_best for r in results.values() if r.in_sample_best.get("n", 0) >= 4]
    if is_candidates:
        top_is = max(is_candidates, key=lambda d: d["precision"])
        result["overfit_gap"] = {
            "best_in_sample_precision": top_is["precision"],
            "in_sample_n": top_is["n"],
            "best_out_of_sample_precision": round(best_block.get("oos", {}).get("precision", 0.0), 4) if best_block else 0.0,
            "note": "In-sample maxima are what a '100% accuracy' claim would quote. They do not survive walk-forward.",
        }

    if verbose:
        oc = best_block.get("oos", {})
        store.log_line(
            f"{symbol:5s} qualified={qualified!s:5s} best={best_block.get('strategy','-'):18s} "
            f"OOS n={oc.get('n',0):3d} prec={oc.get('precision',0):.2%} "
            f"wilson_lb={oc.get('wilson_lb',0):.2%} lift={best_block.get('lift',0):.2f} "
            f"| in-sample max={result.get('overfit_gap',{}).get('best_in_sample_precision',0):.0%} "
            f"| base={base:.1%}"
        )
    return result


def research_all(symbols: list[str] | None = None, settings: dict[str, Any] | None = None) -> dict[str, Any]:
    settings = settings or load_settings()
    symbols = symbols or store.available_symbols()
    results = {}
    for sym in symbols:
        try:
            results[sym] = research_symbol(sym, settings=settings)
        except Exception as exc:  # noqa: BLE001
            results[sym] = {"symbol": sym, "qualified": False, "reason": f"error:{type(exc).__name__}:{exc}"}
            store.log_line(f"{sym}: research error {exc}")
    return results


def build_registry(results: dict[str, Any], existing: dict[str, Any] | None = None) -> dict[str, Any]:
    """Registry = the contract between research and live signal generation."""
    reg = existing or store.read_registry()
    reg.setdefault("symbols", {})
    for sym, r in results.items():
        if not r.get("best"):
            reg["symbols"][sym] = {
                "status": "unqualified",
                "reason": r.get("verdict") or r.get("reason"),
                "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            }
            continue
        b = r["best"]
        reg["symbols"][sym] = {
            "status": "active" if r["qualified"] else "watch",
            "strategy": b["strategy"],
            "params": b["params"],
            "oos": b["oos"],
            "lift": b["lift"],
            "param_stability": b["param_stability"],
            "category": b.get("category"),
            "verdict": r["verdict"],
            "period": r["period"],
            "label_stats": r["label_stats"],
            "research_run_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "live_audit": {"signals": 0, "hits": 0, "last_checked": None},
        }
    return reg
