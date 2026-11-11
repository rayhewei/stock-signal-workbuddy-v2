"""Parameterized strategy library.

Each strategy maps a feature frame to a *state* Series in {+1, -1, 0}:
  +1 = bullish stance, -1 = bearish stance, 0 = flat / no opinion.

Backtests convert states into *events* (transitions into a non-zero stance), so a
strategy that stays bullish for 40 days is scored once, not forty times. Counting
every bar would inflate the sample with one correlated observation repeated and
make precision look far more certain than it is.

The grids are deliberately coarse. Fine grids produce prettier backtests and
worse live results; coarse grids force a rule to work across a plateau of
parameters rather than at one lucky point.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd


@dataclass
class StrategySpec:
    name: str
    family: str
    rationale: str
    grid: dict[str, list]
    builder: Callable[[dict], Callable[[pd.DataFrame], pd.Series]]
    tags: list[str] = field(default_factory=list)

    def candidates(self) -> list[dict]:
        keys = list(self.grid)
        combos = []
        for values in itertools.product(*(self.grid[k] for k in keys)):
            p = dict(zip(keys, values))
            # structurally invalid pairs (fast >= slow) are pruned, not tested
            if "fast" in p and "slow" in p and p["fast"] >= p["slow"]:
                continue
            combos.append(p)
        return combos


def _state_from_levels(long_cond: pd.Series, short_cond: pd.Series) -> pd.Series:
    """Persist a stance until the opposite condition fires."""
    sig = np.zeros(len(long_cond))
    cur = 0
    lo = long_cond.fillna(False).to_numpy()
    sh = short_cond.fillna(False).to_numpy()
    for i in range(len(sig)):
        if lo[i]:
            cur = 1
        elif sh[i]:
            cur = -1
        sig[i] = cur
    return pd.Series(sig, index=long_cond.index)


# --------------------------------------------------------------------------- #
# builders
# --------------------------------------------------------------------------- #
def b_ema_cross(p: dict):
    def f(x: pd.DataFrame) -> pd.Series:
        fast = x["close"].ewm(span=p["fast"], adjust=False).mean()
        slow = x["close"].ewm(span=p["slow"], adjust=False).mean()
        s = np.sign(fast - slow)
        if p.get("trend_filter"):
            s = s.where(x["above200"] > 0, 0)
        return s.fillna(0)
    return f


def b_donchian(p: dict):
    def f(x: pd.DataFrame) -> pd.Series:
        n = p["n"]
        up = x["close"].rolling(n, min_periods=n).max().shift(1)
        dn = x["close"].rolling(n, min_periods=n).min().shift(1)
        s = _state_from_levels(x["close"] > up, x["close"] < dn)
        if p.get("trend_filter"):
            s = s.where(x["above200"] > 0, s.where(s < 0, 0))
        return s
    return f


def b_rsi_reversal(p: dict):
    def f(x: pd.DataFrame) -> pd.Series:
        r = x["rsi14"]
        long_c = r < p["lo"]
        short_c = r > p["hi"]
        if p.get("trend_filter"):
            long_c = long_c & (x["above200"] > 0)
            short_c = short_c & (x["above200"] < 1)
        exit_long = r > 50
        exit_short = r < 50
        sig = np.zeros(len(x))
        cur = 0
        lc, sc, xl, xs = long_c.fillna(False).to_numpy(), short_c.fillna(False).to_numpy(), exit_long.fillna(False).to_numpy(), exit_short.fillna(False).to_numpy()
        for i in range(len(x)):
            if cur == 0:
                if lc[i]:
                    cur = 1
                elif sc[i]:
                    cur = -1
            elif cur == 1 and xl[i]:
                cur = 0
            elif cur == -1 and xs[i]:
                cur = 0
            sig[i] = cur
        return pd.Series(sig, index=x.index)
    return f


def b_macd_trend(p: dict):
    def f(x: pd.DataFrame) -> pd.Series:
        line = x["close"].ewm(span=p["fast"], adjust=False).mean() - x["close"].ewm(span=p["slow"], adjust=False).mean()
        sig_line = line.ewm(span=p["signal"], adjust=False).mean()
        s = np.sign(line - sig_line)
        if p.get("adx_filter"):
            s = s.where(x["adx14"] > p["adx_filter"], 0)
        return s.fillna(0)
    return f


def b_squeeze_breakout(p: dict):
    def f(x: pd.DataFrame) -> pd.Series:
        width_rank = x["bb_width"].rolling(126, min_periods=60).apply(lambda w: (w[-1] > w[:-1]).mean(), raw=True)
        squeezed = width_rank < p["squeeze_pct"]
        recent_squeeze = squeezed.rolling(p["lookback"], min_periods=1).max() > 0
        long_c = recent_squeeze & (x["close"] > x["bb_upper"])
        short_c = recent_squeeze & (x["close"] < x["bb_lower"])
        return _state_from_levels(long_c, short_c)
    return f


def b_keltner_breakout(p: dict):
    def f(x: pd.DataFrame) -> pd.Series:
        return _state_from_levels(x["close"] > x["kc_upper"], x["close"] < x["kc_lower"])
    return f


def b_volume_thrust(p: dict):
    def f(x: pd.DataFrame) -> pd.Series:
        up = (x["ret1"] > p["move"]) & (x["vol_ratio"] > p["vol_mult"])
        dn = (x["ret1"] < -p["move"]) & (x["vol_ratio"] > p["vol_mult"])
        return pd.Series(np.where(up, 1.0, np.where(dn, -1.0, 0.0)), index=x.index)
    return f


def b_gap_momentum(p: dict):
    def f(x: pd.DataFrame) -> pd.Series:
        up = (x["gap"] > p["gap"]) & (x["ret1"] > 0)
        dn = (x["gap"] < -p["gap"]) & (x["ret1"] < 0)
        return pd.Series(np.where(up, 1.0, np.where(dn, -1.0, 0.0)), index=x.index)
    return f


def b_trend_pullback(p: dict):
    def f(x: pd.DataFrame) -> pd.Series:
        uptrend = (x["above200"] > 0) & (x["sma50_slope"] > 0)
        downtrend = (x["above200"] < 1) & (x["sma50_slope"] < 0)
        touch_up = (x["low"] <= x["ema20"] * (1 + p["tol"])) & (x["close"] > x["ema20"])
        touch_dn = (x["high"] >= x["ema20"] * (1 - p["tol"])) & (x["close"] < x["ema20"])
        return pd.Series(np.where(uptrend & touch_up, 1.0, np.where(downtrend & touch_dn, -1.0, 0.0)), index=x.index)
    return f


def b_vol_regime_momentum(p: dict):
    def f(x: pd.DataFrame) -> pd.Series:
        calm = x["rvol_rank"] < p["calm"]
        up = calm & (x["roc21"] > 0) & (x["close"] > x["sma50"])
        dn = calm & (x["roc21"] < 0) & (x["close"] < x["sma50"])
        return _state_from_levels(up, dn)
    return f


def b_high52_breakout(p: dict):
    def f(x: pd.DataFrame) -> pd.Series:
        up = x["dist_hi252"] > -p["near"]
        dn = x["dist_lo252"] < p["near"]
        return _state_from_levels(up, dn)
    return f


def b_supertrend(p: dict):
    def f(x: pd.DataFrame) -> pd.Series:
        return x["st_dir"].fillna(0)
    return f


def b_zscore_meanrev(p: dict):
    def f(x: pd.DataFrame) -> pd.Series:
        long_c = (x["close_z20"] < -p["z"]) & (x["above200"] > 0)
        short_c = (x["close_z20"] > p["z"]) & (x["above200"] < 1)
        return pd.Series(np.where(long_c, 1.0, np.where(short_c, -1.0, 0.0)), index=x.index)
    return f


def b_adx_trend(p: dict):
    def f(x: pd.DataFrame) -> pd.Series:
        strong = x["adx14"] > p["adx"]
        up = strong & (x["close"] > x["ema50"]) & (x["macd_hist"] > 0)
        dn = strong & (x["close"] < x["ema50"]) & (x["macd_hist"] < 0)
        return _state_from_levels(up, dn)
    return f


def b_range_expansion(p: dict):
    def f(x: pd.DataFrame) -> pd.Series:
        expanding = x["intraday_range"] > x["intraday_range"].rolling(20, min_periods=10).mean() * p["mult"]
        up = expanding & (x["ret1"] > p["move"])
        dn = expanding & (x["ret1"] < -p["move"])
        return pd.Series(np.where(up, 1.0, np.where(dn, -1.0, 0.0)), index=x.index)
    return f


# --------------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------------- #
SPECS: list[StrategySpec] = [
    StrategySpec(
        "ema_cross",
        "trend",
        "Fast/slow EMA regime. Catches sustained directional repricing; whipsaws in chop.",
        {"fast": [8, 12, 20], "slow": [34, 50, 100], "trend_filter": [0, 1]},
        b_ema_cross,
        ["trend", "core"],
    ),
    StrategySpec(
        "donchian_breakout",
        "breakout",
        "N-day closing high break. The classic turtle rule; performs on persistent trends.",
        {"n": [20, 55, 100], "trend_filter": [0, 1]},
        b_donchian,
        ["breakout", "core"],
    ),
    StrategySpec(
        "rsi_reversal",
        "meanrev",
        "Oversold bounce inside an uptrend. High hit rate on range-bound large caps.",
        {"lo": [20, 25, 30], "hi": [70, 75, 80], "trend_filter": [0, 1]},
        b_rsi_reversal,
        ["meanrev"],
    ),
    StrategySpec(
        "macd_trend",
        "trend",
        "MACD line/signal cross, optionally gated by ADX strength.",
        {"fast": [12, 20], "slow": [26, 50], "signal": [9], "adx_filter": [0, 20, 25]},
        b_macd_trend,
        ["trend"],
    ),
    StrategySpec(
        "squeeze_breakout",
        "volatility",
        "Bollinger squeeze then expansion. Volatility contraction precedes large moves.",
        {"squeeze_pct": [0.2, 0.3], "lookback": [5, 10]},
        b_squeeze_breakout,
        ["volatility"],
    ),
    StrategySpec(
        "keltner_breakout",
        "breakout",
        "Close beyond ATR-scaled channel. Fewer, cleaner breakouts than raw price channels.",
        {"n": [10, 20]},
        b_keltner_breakout,
        ["breakout"],
    ),
    StrategySpec(
        "volume_thrust",
        "volume",
        "Large single-day move on abnormal volume. Institutional footprint / news repricing.",
        {"move": [0.03, 0.05, 0.08], "vol_mult": [1.5, 2.0, 3.0]},
        b_volume_thrust,
        ["volume", "event"],
    ),
    StrategySpec(
        "gap_momentum",
        "volume",
        "Gap-and-go. Overnight information priced in at the open and continued.",
        {"gap": [0.02, 0.04, 0.06]},
        b_gap_momentum,
        ["event"],
    ),
    StrategySpec(
        "trend_pullback",
        "trend",
        "Buy the dip in a confirmed uptrend at the 20-EMA.",
        {"tol": [0.0, 0.01, 0.02]},
        b_trend_pullback,
        ["trend"],
    ),
    StrategySpec(
        "vol_regime_momentum",
        "volatility",
        "Momentum only while realized vol is in its calm regime.",
        {"calm": [0.4, 0.6]},
        b_vol_regime_momentum,
        ["volatility", "trend"],
    ),
    StrategySpec(
        "high52_breakout",
        "breakout",
        "New 52-week high proximity. Strongest documented momentum anomaly.",
        {"near": [0.01, 0.03, 0.05]},
        b_high52_breakout,
        ["breakout", "momentum"],
    ),
    StrategySpec(
        "supertrend",
        "trend",
        "ATR trailing stop direction. Robust trend follower with adaptive stops.",
        {"k": [3.0]},
        b_supertrend,
        ["trend"],
    ),
    StrategySpec(
        "zscore_meanrev",
        "meanrev",
        "Statistical stretch vs 20-day mean, filtered by long-term trend.",
        {"z": [1.5, 2.0, 2.5]},
        b_zscore_meanrev,
        ["meanrev"],
    ),
    StrategySpec(
        "adx_trend",
        "trend",
        "Directional trend only when ADX confirms strength.",
        {"adx": [20, 25, 30]},
        b_adx_trend,
        ["trend"],
    ),
    StrategySpec(
        "range_expansion",
        "volatility",
        "Intraday range expansion with directional close.",
        {"mult": [1.5, 2.0], "move": [0.02, 0.04]},
        b_range_expansion,
        ["volatility", "event"],
    ),
]

SPEC_BY_NAME = {s.name: s for s in SPECS}


def all_candidates() -> list[tuple[str, dict]]:
    out = []
    for spec in SPECS:
        for p in spec.candidates():
            out.append((spec.name, p))
    return out


def signal_for(name: str, params: dict, features: pd.DataFrame) -> pd.Series:
    # Discovered rules are addressed by a `disc_` id and carry their own
    # definition as `params`, so a promoted rule needs no code change to run live.
    if name.startswith("disc_"):
        from . import discovery

        return discovery.signal_from_params(params, features)
    spec = SPEC_BY_NAME[name]
    s = spec.builder(params)(features)
    return pd.Series(s, index=features.index).replace([np.inf, -np.inf], np.nan).fillna(0).clip(-1, 1)


def describe(name: str, params: dict) -> str:
    spec = SPEC_BY_NAME[name]
    ps = ",".join(f"{k}={v}" for k, v in params.items())
    return f"{spec.name}({ps})"
