from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "slot_23"
THESIS = (
    "A 24-hour cycle return captures the complete rotational impact of daily global trading sessions. "
    "Positive 24-hour return continuation above an overarching trend baseline reflects net institutional buying "
    "across all regional trading desks, persisting into subsequent sessions."
)
FAILS_WHEN = (
    "This strategy fails during daily mean-reverting regimes where strong days are followed immediately by sharp pullbacks. "
    "In range-bound markets, buying after a full 24-hour up move repeatedly enters at the top of the daily range."
)
GRID: dict[str, list[int | float]] = {
    "ret_threshold": [0.005, 0.010, 0.015, 0.020],
    "ma_window": [48, 72, 96, 120],
}


def signal(df: pd.DataFrame, ret_threshold: float = 0.010, ma_window: int = 72) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    close = df["close"]
    ret_24h = (close - close.shift(24)) / (close.shift(24) + 1e-8)
    ma = close.rolling(window=ma_window, min_periods=ma_window).mean()

    sig = np.where((ret_24h > ret_threshold) & (close > ma), 1.0, 0.0)

    warmup = min(max(ma_window, 24), n)
    sig[:warmup] = 0.0

    return sig.astype(np.float64)
