from __future__ import annotations

import math

import numpy as np
import pandas as pd

NAME: str = "slot_03"

THESIS: str = (
    "Positive multi-bar return autocorrelation emerges when fundamental news and "
    "capital inflows diffuse sequentially across heterogeneous market participants. "
    "Scaling cumulative log-returns by realized horizon volatility isolates genuine "
    "statistical drift from noisy high-variance price swings. "
    "Under-reacting discretionary traders who sell winners prematurely to lock in "
    "small gains supply liquidity on the losing side."
)

FAILS_WHEN: str = (
    "This hypothesis fails during violent V-shaped reversals and macro shock "
    "whipsaws where strong multi-day rallies abruptly invert without warning. "
    "High volatility thresholds delay entry until near trend exhaustion and "
    "realize sharp givebacks before trailing returns turn negative."
)

GRID: dict[str, list[int | float]] = {
    "lookback": [72, 120, 168, 216, 264],
    "thresh": [0.5, 0.75, 1.0, 1.25],
}


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    lookback = int(params["lookback"])
    thresh = float(params["thresh"])
    warmup = lookback + 1
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    close = df["close"].astype(np.float64).clip(lower=1e-12)
    log_ret = np.log(close).diff()

    cum_ret = log_ret.rolling(lookback, min_periods=lookback).sum()
    bar_vol = log_ret.rolling(lookback, min_periods=lookback).std(ddof=1)
    horizon_vol = bar_vol * math.sqrt(float(lookback))
    z_mom = cum_ret / horizon_vol.where(horizon_vol > 1e-12, np.nan)

    enter = (z_mom > thresh).fillna(False).to_numpy(dtype=bool)
    exit_cond = (z_mom <= 0.0).fillna(False).to_numpy(dtype=bool)

    raw = np.full(n, np.nan, dtype=np.float64)
    raw[enter] = 1.0
    raw[exit_cond] = 0.0
    raw[:warmup] = 0.0

    pos = pd.Series(raw, dtype=np.float64).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    return np.where(pos > 0.5, 1.0, 0.0).astype(np.float64)
