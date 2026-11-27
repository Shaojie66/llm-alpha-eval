from __future__ import annotations

import math

import numpy as np
import pandas as pd

NAME: str = "slot_13"

THESIS: str = (
    "High-low range volatility captures intrabar liquidity fractures and violent "
    "two-way whipsaws that close-to-close return standard deviation misses. "
    "Holding upside trends only while Parkinson range volatility stays capped "
    "below a rolling multiple avoids euphoric blow-offs and disorderly cascades. "
    "Late momentum buyers chasing wide-range exhaustion bars and unhedged holders "
    "caught in volatility spikes sit on the losing side."
)

FAILS_WHEN: str = (
    "This hypothesis fails during fast breakaway rallies where wide hourly ranges "
    "persist throughout a genuine upward repricing event. "
    "Capping Parkinson volatility forces premature exits to cash while the asset "
    "compounds higher with elevated intrabar dispersion."
)

GRID: dict[str, list[int | float]] = {
    "trend_win": [72, 120, 168, 216],
    "cap_mult": [1.125, 1.25, 1.375, 1.5],
}


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    trend_win = int(params["trend_win"])
    cap_mult = float(params["cap_mult"])
    vol_win = 48
    base_win = 288
    warmup = max(trend_win, vol_win + base_win)
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    high = df["high"].astype(np.float64)
    low = df["low"].astype(np.float64).clip(lower=1e-12)
    close = df["close"].astype(np.float64)

    hl_ratio = (high / low).clip(lower=1.0)
    hl_sq = np.log(hl_ratio) ** 2
    denom = 4.0 * math.log(2.0)
    park_vol = np.sqrt(hl_sq.rolling(vol_win, min_periods=vol_win).mean() / denom)
    park_base = park_vol.rolling(base_win, min_periods=base_win).mean()
    trend_ma = close.rolling(trend_win, min_periods=trend_win).mean()

    enter_cond = (
        (close > trend_ma * 1.002)
        & (park_vol <= cap_mult * park_base)
        & (park_base > 1e-12)
    )
    exit_raw = (close < trend_ma) | (park_vol > (cap_mult + 0.125) * park_base)

    enter = enter_cond.fillna(False).to_numpy(dtype=bool)
    exit_cond = exit_raw.fillna(False).to_numpy(dtype=bool)

    raw = np.full(n, np.nan, dtype=np.float64)
    raw[enter] = 1.0
    raw[exit_cond] = 0.0
    raw[:warmup] = 0.0

    pos = pd.Series(raw, dtype=np.float64).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    return np.where(pos > 0.5, 1.0, 0.0).astype(np.float64)
