from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_01"

THESIS: str = (
    "Medium-horizon trend persistence arises from gradual institutional portfolio "
    "rebalancing and delayed information incorporation across global sessions. "
    "When a faster exponential moving average crosses above a slower baseline, "
    "sustained directional order flow tends to continue over multi-day horizons. "
    "Anchored mean-reversion traders and passive liquidity providers who fade "
    "early breakouts take the losing side during extended directional moves."
)

FAILS_WHEN: str = (
    "This hypothesis fails during prolonged sideways range-bound markets where "
    "price oscillates around flat moving averages without follow-through. "
    "Repeated false crossovers generate whipsaw losses that compound with "
    "one-way transaction costs."
)

GRID: dict[str, list[int | float]] = {
    "fast_span": [24, 40, 56, 72],
    "slow_span": [120, 168, 216, 264],
}


def valid(**params: int | float) -> bool:
    return int(params["fast_span"]) < int(params["slow_span"])


def signal(df: pd.DataFrame, **params: int | float) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    fast_span = int(params["fast_span"])
    slow_span = int(params["slow_span"])
    warmup = max(fast_span, slow_span)
    if n <= warmup:
        return np.zeros(n, dtype=np.float64)

    close = df["close"].astype(np.float64)
    ema_fast = close.ewm(span=fast_span, adjust=False).mean()
    ema_slow = close.ewm(span=slow_span, adjust=False).mean()

    raw = (ema_fast > ema_slow).to_numpy(dtype=np.float64)
    raw[:warmup] = 0.0
    return np.where(np.isfinite(raw) & (raw > 0.5), 1.0, 0.0).astype(np.float64)
