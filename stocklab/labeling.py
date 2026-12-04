"""Forward-outcome labeling: what actually happened over the next month.

Rule (configurable in settings.yaml):
  horizon H = 21 trading days, threshold T = 15%.
  A bar is labelled BULLISH if price first touches +T% before -T% within H bars,
  BEARISH if it first touches -T% first, NONE if neither is touched.

"First touch" is the honest definition of the user's goal ("identify a trend with
at least 15% change in one month"). An endpoint-return definition rewards luck at
a single date; first-touch rewards *catching the move*, which is what a trader
actually cares about.

Crucially, the last H bars of any series have no resolved outcome. They are
labelled NaN and excluded from all training and scoring. This is the single most
common place leakage creeps into backtests.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _next_suspended(blocked: "np.ndarray | None", n: int) -> "np.ndarray | None":
    """For each bar, the index of the FIRST suspended bar strictly after it.

    Returns an int array of length n (n when no later suspension exists), or
    None when no mask was supplied. `np.searchsorted` keeps this O(n log n)
    instead of scanning the horizon again for every bar.
    """
    if blocked is None:
        return None
    b = np.asarray(blocked, dtype=bool)
    if b.size < n:
        b = np.pad(b, (0, n - b.size))
    idx = np.flatnonzero(b[:n])
    if idx.size == 0:
        return np.full(n, n, dtype=int)
    pos = np.searchsorted(idx, np.arange(n), side="right")
    out = np.full(n, n, dtype=int)
    has = pos < idx.size
    out[has] = idx[pos[has]]
    return out


def forward_labels(
    close: pd.Series,
    horizon: int = 21,
    threshold: float = 0.15,
    mode: str = "first_touch",
    blocked: "np.ndarray | None" = None,
) -> pd.DataFrame:
    """Return DataFrame with label, direction, days_to_target, max/min forward return.

    `blocked` is the unified trend-suspension mask (earnings + circuit breaker).
    Live force-closes a trend on the last bar BEFORE a window, so a research
    event may not borrow prices from inside/after the window: its forward path
    is truncated at the first suspended bar. A hit reached before that bar is
    still a legitimate hit; otherwise the shortened path resolves as a miss
    (label 0) - exactly the outcome the desk would have booked. If the window
    begins on the very next bar there is no evaluable path and the event stays
    unresolved (NaN), i.e. not evidence at all.
    """
    px = close.to_numpy(dtype=float)
    n = len(px)
    cut = _next_suspended(blocked, n)
    label = np.full(n, np.nan)
    days_to_target = np.full(n, np.nan)
    fwd_max = np.full(n, np.nan)
    fwd_min = np.full(n, np.nan)
    fwd_end = np.full(n, np.nan)

    for i in range(n):
        j_end = i + horizon
        if j_end >= n:
            continue  # unresolved - leave NaN
        if cut is not None:
            j_end = min(j_end, int(cut[i]) - 1)
        if j_end <= i:
            continue  # suspension starts tomorrow: trend never opened
        window = px[i + 1 : j_end + 1]
        if window.size == 0 or not np.isfinite(px[i]) or px[i] <= 0:
            continue
        rel = window / px[i] - 1.0
        fwd_max[i] = float(np.nanmax(rel))
        fwd_min[i] = float(np.nanmin(rel))
        fwd_end[i] = float(rel[-1])

        if mode == "endpoint":
            if fwd_end[i] >= threshold:
                label[i] = 1.0
            elif fwd_end[i] <= -threshold:
                label[i] = -1.0
            else:
                label[i] = 0.0
            continue

        hit_up = np.where(rel >= threshold)[0]
        hit_dn = np.where(rel <= -threshold)[0]
        iu = int(hit_up[0]) if hit_up.size else None
        idn = int(hit_dn[0]) if hit_dn.size else None
        if iu is not None and (idn is None or iu < idn):
            label[i] = 1.0
            days_to_target[i] = iu + 1
        elif idn is not None:
            label[i] = -1.0
            days_to_target[i] = idn + 1
        else:
            label[i] = 0.0

    out = pd.DataFrame(
        {
            "label": label,
            "days_to_target": days_to_target,
            "fwd_max": fwd_max,
            "fwd_min": fwd_min,
            "fwd_end": fwd_end,
            "resolved": (~np.isnan(label)).astype(int),
        }
    )
    return out


def days_to_move(
    close: pd.Series,
    threshold: float,
    horizon: int,
    blocked: "np.ndarray | None" = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Bars until +threshold / -threshold is first touched within `horizon`.

    Two direction-specific arrays, computed independently of the label
    outcome: a bar where price later fell -15% first still records when the
    +11% side was touched, because speed categories ask "how fast does the
    FAVOURABLE side pay", not "was the trade a hit". NaN = never touched
    inside the window (including the unresolved tail of the series).

    With `blocked`, the path is truncated at the first suspension bar for the
    same reason as `forward_labels`: a speed category must not be earned by a
    move that only happened after the trend had already been force-closed.
    """
    px = close.to_numpy(dtype=float)
    n = len(px)
    cut = _next_suspended(blocked, n)
    up = np.full(n, np.nan)
    dn = np.full(n, np.nan)
    for i in range(n):
        j_end = i + horizon
        if j_end >= n:
            continue  # unresolved tail
        if cut is not None:
            j_end = min(j_end, int(cut[i]) - 1)
        if j_end <= i:
            continue
        if not np.isfinite(px[i]) or px[i] <= 0:
            continue
        rel = px[i + 1 : j_end + 1] / px[i] - 1.0
        hu = np.where(rel >= threshold)[0]
        hd = np.where(rel <= -threshold)[0]
        if hu.size:
            up[i] = hu[0] + 1
        if hd.size:
            dn[i] = hd[0] + 1
    return up, dn


def label_summary(labels: pd.DataFrame) -> dict:
    res = labels[labels["resolved"] == 1]
    if res.empty:
        return {"resolved": 0}
    counts = res["label"].value_counts().to_dict()
    total = int(len(res))
    return {
        "resolved": total,
        "bull": int(counts.get(1.0, 0)),
        "bear": int(counts.get(-1.0, 0)),
        "none": int(counts.get(0.0, 0)),
        "bull_rate": round(counts.get(1.0, 0) / total, 4),
        "bear_rate": round(counts.get(-1.0, 0) / total, 4),
        "base_rate_any": round((counts.get(1.0, 0) + counts.get(-1.0, 0)) / total, 4),
        "avg_days_to_target": round(float(res.loc[res["label"] != 0, "days_to_target"].mean()), 2)
        if (res["label"] != 0).any()
        else None,
    }
