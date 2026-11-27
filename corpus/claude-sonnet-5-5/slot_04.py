from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_04"
THESIS: str = (
    "A trend is most reliable when price sits above a slow moving average and that average is "
    "itself rising, which indicates sustained net buying rather than a single spike. "
    "Requiring a positive slope filters out stale trends that coast on past gains. "
    "Late sellers who fade strength against rising averages lose."
)
FAILS_WHEN: str = (
    "Fails at trend exhaustion and sharp reversals, because the slow average lags and the "
    "slope stays positive while price is already falling. Choppy transitions also whipsaw the "
    "dual condition."
)
GRID: dict[str, list[int | float]] = {
    "window": [48, 96, 144, 192],
    "slope_lag": [8, 16, 24],
}


def signal(df: pd.DataFrame, window: int, slope_lag: int) -> np.ndarray:
    window = int(window)
    slope_lag = int(slope_lag)
    close = df["close"]
    sma = close.rolling(window).mean()
    slope = sma - sma.shift(slope_lag)
    cond = ((close > sma) & (slope > 0.0)).to_numpy()
    warm = np.arange(len(df)) >= window + slope_lag
    return np.where(cond & warm, 1.0, 0.0).astype(np.float64)
