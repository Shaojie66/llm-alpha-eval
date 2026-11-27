from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "slot_21"
THESIS = (
    "Intraday liquidity in 24/7 markets clusters around key geographic financial center overlaps. "
    "Trading during high-liquidity session handoffs conditional on prevailing trend captures systematic "
    "institutional rebalancing flow while avoiding illiquid overnight chop."
)
FAILS_WHEN = (
    "This hypothesis underperforms when market-wide catalysts or unexpected news events break outside normal "
    "trading session hours. The strategy remains in cash during off-session breakouts and can suffer adverse "
    "openings when entering at the session start."
)
GRID: dict[str, list[int | float]] = {
    "trend_window": [24, 48, 72, 96],
    "session_start": [6, 8, 10, 12],
}


def signal(df: pd.DataFrame, trend_window: int = 48, session_start: int = 8) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    close = df["close"]
    ma = close.rolling(window=trend_window, min_periods=trend_window).mean()
    trend = close > ma

    hours = df.index.hour
    in_session = (hours >= session_start) & (hours < session_start + 8)

    sig = np.where(trend & in_session, 1.0, 0.0)

    warmup = min(trend_window, n)
    sig[:warmup] = 0.0

    return sig.astype(np.float64)
