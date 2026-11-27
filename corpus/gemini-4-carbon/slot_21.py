from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_21"

THESIS: str = (
    "Global 24/7 markets still concentrate institutional spot settlement and ETF "
    "hedging flows within active European and North American UTC business hours. "
    "Holding spot exposure during peak cross-regional session handoffs conditional "
    "on an established uptrend harvests directional institutional execution flow. "
    "Benchmark-constrained desks executing predictable intraday orders and thin "
    "off-hours traders absorbing overnight air pockets take the losing side."
)

FAILS_WHEN: str = (
    "This hypothesis fails when dominant directional markups shift into Asian "
    "overnight UTC hours or when daily entry and exit switching incurs excessive "
    "fee drag relative to intraday drift. Flat trends with mild positive bias "
    "cannot overcome recurring daily round-trip transaction costs."
)

GRID: dict[str, list[int | float]] = {
    "start_hour": [6, 8, 10, 12],
    "window_hours": [10, 12, 14, 16],
}


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    start_hour = int(params["start_hour"])
    window_hours = int(params["window_hours"])
    warmup = 168
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    close = df["close"].astype(np.float64)
    hours = np.asarray(df.index.hour, dtype=np.int64)
    in_session = ((hours - start_hour) % 24) < window_hours

    ema_fast = close.ewm(span=24, adjust=False).mean()
    ema_slow = close.ewm(span=warmup, adjust=False).mean()
    trend_up = (
        (ema_fast > ema_slow) & (close > ema_slow * 1.003)
    ).fillna(False).to_numpy(dtype=bool)

    out = np.where(in_session & trend_up, 1.0, 0.0).astype(np.float64)
    out[:warmup] = 0.0
    return out
