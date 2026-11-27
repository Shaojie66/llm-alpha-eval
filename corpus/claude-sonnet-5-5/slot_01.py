from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_01"
THESIS: str = (
    "Medium-horizon price trends persist because information diffuses slowly and "
    "capital allocators adjust exposure gradually, so a fast EMA crossing above a slow EMA "
    "marks the start of a drift. Contrarian traders who fade the move and late "
    "benchmark-driven buyers who under-react to news sit on the losing side."
)
FAILS_WHEN: str = (
    "Fails in range-bound, choppy markets where price repeatedly crosses the EMAs without "
    "follow-through. Each whipsaw pays 20 bps round-trip and loses on the reversal."
)
GRID: dict[str, list[int | float]] = {
    "fast": [12, 24, 36, 48],
    "slow": [120, 180, 240, 300],
}


def valid(**params) -> bool:
    return params["fast"] < params["slow"]


def signal(df: pd.DataFrame, fast: int, slow: int) -> np.ndarray:
    close = df["close"]
    ema_fast = close.ewm(span=int(fast), adjust=False).mean()
    ema_slow = close.ewm(span=int(slow), adjust=False).mean()
    cond = (ema_fast > ema_slow).to_numpy()
    warm = np.arange(len(df)) >= int(slow)
    return np.where(cond & warm, 1.0, 0.0).astype(np.float64)
