from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_28"

THESIS: str = (
    "Requiring intra-day fast trend structure and multi-day slow trend structure "
    "to align ensures exposure only when short-term order flow confirms macro drift. "
    "Stepping to cash during short-term counter-trend pullbacks inside broader "
    "uptrends avoids multi-day corrective drawdowns while preserving capital. "
    "Single-horizon short-term trend traders whipsawed during macro downtrends "
    "and slow trend followers riding deep pullbacks take the losing side."
)

FAILS_WHEN: str = (
    "This strategy fails when bull trends advance through jagged overnight surges "
    "followed by shallow intraday consolidations that repeatedly trip the fast filter. "
    "Frequent fast-timeframe exits and higher re-entries accumulate one-way fee "
    "drag relative to simply holding the slow trend."
)

GRID: dict[str, list[int | float]] = {
    "fast_hours": [16, 24, 32, 40],
    "slow_hours": [144, 216, 288, 360],
}


def valid(**params: int | float) -> bool:
    return int(params["fast_hours"]) < int(params["slow_hours"])


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    fast_hours = int(params["fast_hours"])
    slow_hours = int(params["slow_hours"])
    warmup = max(fast_hours, slow_hours)
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    close = df["close"].astype(np.float64)
    fast_short = close.ewm(span=max(2, fast_hours // 2), adjust=False).mean()
    fast_long = close.ewm(span=fast_hours, adjust=False).mean()
    slow_short = close.ewm(span=max(4, slow_hours // 2), adjust=False).mean()
    slow_long = close.ewm(span=slow_hours, adjust=False).mean()

    aligned = (fast_short > fast_long) & (slow_short > slow_long) & (close > slow_long)
    raw = aligned.fillna(False).to_numpy(dtype=np.float64)
    raw[:warmup] = 0.0
    return np.where(raw > 0.5, 1.0, 0.0).astype(np.float64)
