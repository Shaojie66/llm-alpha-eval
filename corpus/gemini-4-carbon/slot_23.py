from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_23"

THESIS: str = (
    "Measuring exact 24-hour rolling log-returns compares identical UTC clock "
    "points across consecutive days and strips out diurnal seasonality noise. "
    "Persistent smoothed daily-cycle returns reflect multi-day TWAP execution "
    "programs and recurring funding or settlement flows at fixed daily intervals. "
    "Intraday contrarians fading multi-session institutional execution schedules "
    "absorb adverse price continuation."
)

FAILS_WHEN: str = (
    "This hypothesis fails during alternating day-to-day mean-reversion regimes "
    "where strong up-days are systematically followed by next-day profit-taking. "
    "Lagging daily-cycle smoothing enters after one-day pops and exits after "
    "subsequent 24-hour reversals erode capital."
)

GRID: dict[str, list[int | float]] = {
    "smooth_hours": [12, 24, 36, 48],
    "entry_z": [0.25, 0.5, 0.75, 1.0],
}


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    smooth_hours = int(params["smooth_hours"])
    entry_z = float(params["entry_z"])
    vol_win = 168
    warmup = 24 + vol_win + smooth_hours
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    close = df["close"].astype(np.float64).clip(lower=1e-12)
    r24 = np.log(close).diff(24)
    r24_smooth = r24.ewm(
        span=smooth_hours, adjust=False, min_periods=smooth_hours
    ).mean()
    vol24 = r24.rolling(vol_win, min_periods=vol_win).std(ddof=1)
    score = r24_smooth / vol24.where(vol24 > 1e-12, np.nan)

    enter = (score > entry_z).fillna(False).to_numpy(dtype=bool)
    exit_cond = (score <= 0.0).fillna(False).to_numpy(dtype=bool)

    raw = np.full(n, np.nan, dtype=np.float64)
    raw[enter] = 1.0
    raw[exit_cond] = 0.0
    raw[:warmup] = 0.0

    pos = pd.Series(raw, dtype=np.float64).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    return np.where(pos > 0.5, 1.0, 0.0).astype(np.float64)
