"""Vectorized technical indicators. No TA-Lib dependency, no lookahead.

Every function returns a Series aligned to the input index. Rolling windows use
only past data. Nothing here is allowed to shift future information backwards.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=max(2, n // 2)).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=max(2, n // 2)).mean()


def rma(s: pd.Series, n: int) -> pd.Series:
    """Wilder's smoothing."""
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = rma(gain, n)
    avg_loss = rma(loss, n)
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    return out.fillna(50.0)


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    hl = df["high"] - df["low"]
    hc = (df["high"] - prev_close).abs()
    lc = (df["low"] - prev_close).abs()
    return pd.concat([hl, hc, lc], axis=1).max(axis=1)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return rma(true_range(df), n)


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0):
    mid = sma(close, n)
    sd = close.rolling(n, min_periods=max(2, n // 2)).std(ddof=0)
    return mid - k * sd, mid, mid + k * sd, sd


def keltner(df: pd.DataFrame, n: int = 20, k: float = 1.5):
    mid = ema(df["close"], n)
    a = atr(df, n)
    return mid - k * a, mid, mid + k * a


def donchian(df: pd.DataFrame, n: int = 20):
    """Channel of the *prior* n bars - shifted so today's own high can break it."""
    upper = df["high"].rolling(n, min_periods=n).max().shift(1)
    lower = df["low"].rolling(n, min_periods=n).min().shift(1)
    return lower, upper


def adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    up = df["high"].diff()
    dn = -df["low"].diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = rma(true_range(df), n)
    plus_di = 100 * rma(pd.Series(plus_dm, index=df.index), n) / tr.replace(0, np.nan)
    minus_di = 100 * rma(pd.Series(minus_dm, index=df.index), n) / tr.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return rma(dx, n)


def obv(df: pd.DataFrame) -> pd.Series:
    direction = np.sign(df["close"].diff().fillna(0.0))
    return (direction * df["volume"].fillna(0)).cumsum()


def roc(close: pd.Series, n: int) -> pd.Series:
    return close / close.shift(n) - 1.0


def zscore(s: pd.Series, n: int) -> pd.Series:
    m = s.rolling(n, min_periods=max(2, n // 2)).mean()
    sd = s.rolling(n, min_periods=max(2, n // 2)).std(ddof=0)
    return (s - m) / sd.replace(0, np.nan)


def realized_vol(close: pd.Series, n: int = 20) -> pd.Series:
    r = np.log(close).diff()
    return r.rolling(n, min_periods=max(2, n // 2)).std(ddof=0) * np.sqrt(252)


def pct_rank(s: pd.Series, n: int) -> pd.Series:
    """Percentile rank of the latest value within its own trailing window."""
    return s.rolling(n, min_periods=n).apply(lambda w: (w[-1] > w[:-1]).mean(), raw=True)


def supertrend_dir(df: pd.DataFrame, n: int = 10, k: float = 3.0) -> pd.Series:
    """+1 when price is above the ATR trailing stop, -1 below. Causal by design."""
    a = atr(df, n)
    hl2 = (df["high"] + df["low"]) / 2.0
    upper = hl2 + k * a
    lower = hl2 - k * a
    close = df["close"].to_numpy()
    up = upper.to_numpy()
    lo = lower.to_numpy()
    out = np.ones(len(df))
    final_up = up[0]
    final_lo = lo[0]
    for i in range(1, len(df)):
        if np.isnan(up[i]) or np.isnan(lo[i]):
            out[i] = 1.0
            continue
        final_up = min(up[i], final_up) if (close[i - 1] <= final_up or np.isnan(final_up)) else up[i]
        final_lo = max(lo[i], final_lo) if (close[i - 1] >= final_lo or np.isnan(final_lo)) else lo[i]
        if close[i] > final_up:
            out[i] = 1.0
        elif close[i] < final_lo:
            out[i] = -1.0
        else:
            out[i] = out[i - 1]
    return pd.Series(out, index=df.index)


def streak(sign: int, close: pd.Series, cap: int = 6) -> pd.Series:
    """Length of the current same-sign close-to-close streak, capped.

    sign=+1 counts consecutive up closes, sign=-1 consecutive down closes.
    Causal by construction: only completed day-over-day changes are counted.
    """
    s = np.sign(close.diff()).fillna(0.0).to_numpy()
    out = np.zeros(len(s))
    run = 0
    for i in range(len(s)):
        run = run + 1 if s[i] == sign else 0
        out[i] = min(run, cap)
    return pd.Series(out, index=close.index)


def build_features(
    df: pd.DataFrame,
    bench: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Feature frame used by every strategy. Pure function of past data.

    `bench` (optional) is the benchmark's daily frame (e.g. SPY) with `date`
    and `close` columns; when supplied, cross-sectional features (relative
    strength and market coupling) are computed against it, aligned by trading
    date. Without a benchmark those columns exist but stay NaN - the column
    set is stable so callers never branch.
    """
    f = pd.DataFrame(index=df.index)
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
    px = df["adj_close"].fillna(c) if "adj_close" in df else c

    f["close"] = px
    f["ret1"] = px.pct_change()
    f["atr"] = atr(df, 14)
    f["atr_pct"] = f["atr"] / px
    f["rsi14"] = rsi(px, 14)
    f["sma20"] = sma(px, 20)
    f["sma50"] = sma(px, 50)
    f["sma200"] = sma(px, 200)
    f["ema20"] = ema(px, 20)
    f["ema10"] = ema(px, 10)
    f["ema50"] = ema(px, 50)
    macd_line, macd_sig, macd_hist = macd(px)
    f["macd"] = macd_line
    f["macd_signal"] = macd_sig
    f["macd_hist"] = macd_hist
    f["bb_lower"], f["bb_mid"], f["bb_upper"], f["bb_sd"] = bollinger(px, 20, 2.0)
    f["bb_width"] = (f["bb_upper"] - f["bb_lower"]) / f["bb_mid"].replace(0, np.nan)
    f["bb_pos"] = (px - f["bb_lower"]) / (f["bb_upper"] - f["bb_lower"]).replace(0, np.nan)
    f["kc_lower"], f["kc_mid"], f["kc_upper"] = keltner(df, 20, 1.5)
    f["adx14"] = adx(df, 14)
    f["obv"] = obv(df)
    f["obv_slope"] = f["obv"].diff(10) / v.rolling(10).sum().replace(0, np.nan)
    f["vol_sma20"] = v.rolling(20, min_periods=10).mean()
    f["vol_ratio"] = v / f["vol_sma20"].replace(0, np.nan)
    f["rvol20"] = realized_vol(px, 20)
    f["rvol_rank"] = pct_rank(f["rvol20"], 252)
    f["roc5"] = roc(px, 5)
    f["roc10"] = roc(px, 10)
    f["roc21"] = roc(px, 21)
    f["roc63"] = roc(px, 63)
    f["roc126"] = roc(px, 126)
    f["hi252"] = h.rolling(252, min_periods=120).max()
    f["lo252"] = l.rolling(252, min_periods=120).min()
    f["dist_hi252"] = px / f["hi252"] - 1.0
    f["dist_lo252"] = px / f["lo252"] - 1.0
    f["gap"] = df["open"] / c.shift(1) - 1.0
    f["st_dir"] = supertrend_dir(df, 10, 3.0)
    f["close_z20"] = zscore(px, 20)
    f["close_z50"] = zscore(px, 50)
    f["above200"] = (px > f["sma200"]).astype(float)
    f["sma50_slope"] = f["sma50"] / f["sma50"].shift(10) - 1.0
    f["sma200_slope"] = f["sma200"] / f["sma200"].shift(21) - 1.0
    f["intraday_range"] = (h - l) / c.shift(1).replace(0, np.nan)

    # --- new dimensions (2026-11-13): risk-adjusted, streak, regime, cross-sectional ---
    # Risk-adjusted momentum: 5d move measured in ATR units, not percent -
    # a -6% week means different things at atr_pct 1% vs 5%.
    f["atr_norm_roc5"] = f["roc5"] / (f["atr_pct"].replace(0, np.nan) * np.sqrt(5.0))
    # Streaks: consecutive-direction persistence, capped at 6.
    f["down_streak"] = streak(-1, px)
    f["up_streak"] = streak(1, px)
    # Short-horizon volatility regime (63d percentile) vs the 252d rank above.
    f["rvol_pct63"] = pct_rank(f["rvol20"], 63)
    # Bollinger-width percentile: squeeze vs expansion regime.
    f["bb_width_rank252"] = pct_rank(f["bb_width"], 252)
    # 20d volume trend: is participation building or fading.
    f["vol_trend"] = f["vol_sma20"] / f["vol_sma20"].shift(20).replace(0, np.nan) - 1.0

    # Cross-sectional features vs the benchmark (aligned by trading date).
    if bench is not None and "close" in bench and "date" in bench and len(bench) > 0:
        b = bench.sort_values("date")
        bpx = pd.Series(b["close"].to_numpy(dtype=float), index=b["date"].to_numpy())
        bpx = bpx.reindex(df["date"].to_numpy()).ffill()
        broc21 = (bpx / bpx.shift(21) - 1.0).to_numpy(dtype=float)
        broc63 = (bpx / bpx.shift(63) - 1.0).to_numpy(dtype=float)
        bret1 = bpx.pct_change().to_numpy(dtype=float)
        f["rs_spy21"] = f["roc21"].to_numpy(dtype=float) - broc21
        f["rs_spy63"] = f["roc63"].to_numpy(dtype=float) - broc63
        # Rolling 63d correlation of daily returns with the benchmark.
        # Computed positionally (ndarray) so the result never re-aligns against
        # whatever index style the caller's frame carries.
        s_ret = pd.Series(f["ret1"].to_numpy(dtype=float))
        s_ben = pd.Series(bret1)
        aligned = pd.concat([s_ret, s_ben], axis=1)
        corr = aligned.iloc[:, 0].rolling(63, min_periods=32).corr(aligned.iloc[:, 1])
        f["corr_spy63"] = corr.to_numpy(dtype=float)
    else:
        f["rs_spy21"] = np.nan
        f["rs_spy63"] = np.nan
        f["corr_spy63"] = np.nan

    return f.replace([np.inf, -np.inf], np.nan)
