from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_30"

THESIS: str = (
    "Healthy institutional markups simultaneously exhibit positive price drift, "
    "above-baseline volume participation, and orderly bounded return volatility. "
    "Requiring all three conditions filters out thin-volume dead-cat bounces as "
    "well as fragile high-volatility blow-off tops prone to sudden liquidation. "
    "Retail traders chasing parabolic volatility spikes or buying low-volume "
    "bear-market traps sit on the losing side."
)

FAILS_WHEN: str = (
    "This strategy fails during explosive early-cycle recoveries where volatility "
    "surges well above trailing baselines alongside genuine institutional buying. "
    "Strict multi-factor gating can keep capital sidelined across fast markups "
    "or trigger exits on harmless overnight volume lulls."
)

GRID: dict[str, list[int | float]] = {
    "win": [72, 120, 168, 216],
    "vol_cap": [1.125, 1.25, 1.375, 1.5],
}


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    win = int(params["win"])
    vol_cap = float(params["vol_cap"])
    base_win = 288
    sub_win = max(12, win // 2)
    warmup = max(win, base_win + sub_win) + 1
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    close = df["close"].astype(np.float64).clip(lower=1e-12)
    volume = df["volume"].astype(np.float64).clip(lower=0.0)

    drift = close / close.shift(win) - 1.0
    vol_fast = volume.rolling(sub_win, min_periods=sub_win).mean()
    vol_base = volume.rolling(base_win, min_periods=base_win // 2).mean()

    log_ret = np.log(close).diff()
    rv = log_ret.rolling(sub_win, min_periods=sub_win).std(ddof=1)
    rv_base = rv.rolling(base_win, min_periods=base_win // 2).mean()

    enter_cond = (
        (drift > 0.005)
        & (vol_fast > vol_base)
        & (rv <= vol_cap * rv_base)
        & (vol_base > 0.0)
        & (rv_base > 1e-12)
    )
    exit_raw = (
        (drift <= 0.0)
        | (vol_fast < 0.80 * vol_base)
        | (rv > (vol_cap + 0.125) * rv_base)
    )

    enter = enter_cond.fillna(False).to_numpy(dtype=bool)
    exit_cond = exit_raw.fillna(False).to_numpy(dtype=bool)

    raw = np.full(n, np.nan, dtype=np.float64)
    raw[enter] = 1.0
    raw[exit_cond] = 0.0
    raw[:warmup] = 0.0

    pos = pd.Series(raw, dtype=np.float64).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    return np.where(pos > 0.5, 1.0, 0.0).astype(np.float64)
