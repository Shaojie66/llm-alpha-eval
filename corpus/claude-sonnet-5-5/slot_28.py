from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_28"
THESIS: str = (
    "Trends are most durable when short-horizon and multi-day horizons agree, because "
    "hours-scale flow aligns with slower allocation flow. Requiring price above a fast EMA "
    "and above a rising slow EMA filters out counter-trend bounces within larger "
    "downtrends. Short-term bounce buyers in a falling multi-day trend lose."
)
FAILS_WHEN: str = (
    "Fails when the fast and slow trends disagree frequently, as in choppy transitions, "
    "leaving the strategy flat or whipsawed. It also lags at regime reversals "
    "because of the slow filter."
)
GRID: dict[str, list[int | float]] = {
    "fast": [6, 12, 18, 24],
    "slow": [72, 144, 216],
}


def valid(**params) -> bool:
    return params["fast"] < params["slow"]


def signal(df: pd.DataFrame, fast: int, slow: int) -> np.ndarray:
    fast = int(fast)
    slow = int(slow)
    close = df["close"]
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    fast_ok = close > ema_fast
    slow_ok = (close > ema_slow) & (ema_slow > ema_slow.shift(24))
    cond = (fast_ok & slow_ok).to_numpy()
    warm = np.arange(len(df)) >= slow + 24
    return np.where(cond & warm, 1.0, 0.0).astype(np.float64)
