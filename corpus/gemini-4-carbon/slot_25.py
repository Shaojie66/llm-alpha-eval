from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_25"

THESIS: str = (
    "Institutional mandates, fund inflows, and options expiry rolls operate on "
    "strict seven-day calendar cycles spanning exactly 168 hourly bars. "
    "Smoothing 168-hour cumulative log-returns captures multi-week allocation "
    "persistence while cancelling both intraday and day-of-week seasonality. "
    "Short-horizon traders over-reacting to mid-week noise against weekly "
    "institutional rebalancing flows sit on the losing side."
)

FAILS_WHEN: str = (
    "This hypothesis fails when macro policy shocks reverse market direction "
    "abruptly inside a single week and render 168-hour trailing returns stale. "
    "Range-bound markets oscillating on bi-weekly cycles also cause weekly "
    "momentum signals to buy near local peaks and exit near troughs."
)

GRID: dict[str, list[int | float]] = {
    "smooth_hours": [12, 24, 36, 48],
    "hurdle_bps": [50, 100, 150, 200],
}


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    smooth_hours = int(params["smooth_hours"])
    hurdle_bps = float(params["hurdle_bps"])
    week_hours = 168
    warmup = week_hours + smooth_hours
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    close = df["close"].astype(np.float64).clip(lower=1e-12)
    r_week = np.log(close).diff(week_hours)
    r_smooth = r_week.ewm(
        span=smooth_hours, adjust=False, min_periods=smooth_hours
    ).mean()

    enter = (r_smooth > (hurdle_bps * 1e-4)).fillna(False).to_numpy(dtype=bool)
    exit_cond = (r_smooth <= 0.0).fillna(False).to_numpy(dtype=bool)

    raw = np.full(n, np.nan, dtype=np.float64)
    raw[enter] = 1.0
    raw[exit_cond] = 0.0
    raw[:warmup] = 0.0

    pos = pd.Series(raw, dtype=np.float64).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    return np.where(pos > 0.5, 1.0, 0.0).astype(np.float64)
