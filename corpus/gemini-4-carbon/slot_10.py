from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_10"

THESIS: str = (
    "Wide hourly bars with deep lower wicks that recover to close near the bar "
    "high reveal intrabar stop-hunting sweeps absorbed by aggressive limit buyers. "
    "Once resting stop-sell orders below local support are cleared and absorbed, "
    "overhead selling pressure drops over the subsequent multi-hour window. "
    "Traders using tight mechanical stop-loss orders below obvious intraday lows "
    "provide discounted inventory on the losing side."
)

FAILS_WHEN: str = (
    "This hypothesis fails during high-volatility distribution cascades where "
    "initial wick bounces merely reflect brief short-covering before fresh selling "
    "resumes. Repeated failed bounces accumulate round-trip transaction fees and "
    "downside continuation losses."
)

GRID: dict[str, list[int | float]] = {
    "wick_pct": [50, 55, 60, 65],
    "hold_bars": [6, 12, 18, 24],
}


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    wick_pct = float(params["wick_pct"])
    hold_bars = int(params["hold_bars"])
    range_win = 24
    warmup = range_win + hold_bars + 1
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    open_ = df["open"].astype(np.float64)
    high = df["high"].astype(np.float64)
    low = df["low"].astype(np.float64)
    close = df["close"].astype(np.float64)

    bar_range = (high - low).clip(lower=0.0)
    avg_range = bar_range.rolling(range_win, min_periods=range_win).mean().shift(1)
    safe_range = bar_range.where(bar_range > 1e-12, np.nan)

    lower_wick = (np.minimum(open_, close) - low).clip(lower=0.0)
    wick_ratio = lower_wick / safe_range
    close_loc = (close - low) / safe_range

    trigger = (
        (wick_ratio >= (wick_pct / 100.0))
        & (close_loc >= 0.70)
        & (bar_range > 1.25 * avg_range)
    )
    trig_arr = trigger.fillna(False).to_numpy(dtype=np.float64)
    trig_arr[:warmup] = 0.0

    held = (
        pd.Series(trig_arr, dtype=np.float64)
        .rolling(hold_bars, min_periods=1)
        .max()
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )
    held[:warmup] = 0.0
    return np.where(held > 0.5, 1.0, 0.0).astype(np.float64)
