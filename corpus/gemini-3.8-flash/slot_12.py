from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "slot_12"
THESIS = (
    "Periods of compressed volatility reflect order-book balance that inevitably resolves into aggressive directional expansion. "
    "When price surges out of a compressed consolidation band, breakout participants capture expanding directional momentum "
    "while trapped range-bound traders are forced to liquidate."
)
FAILS_WHEN = (
    "This strategy suffers in deceptive chop regimes where range contractions resolve into immediate false breakouts. "
    "Entering upon upper-band expansion only to have price immediately mean-revert produces consecutive whipsaw losses."
)
GRID: dict[str, list[int | float]] = {
    "squeeze_window": [24, 48, 72, 96],
    "breakout_std": [1.5, 2.0, 2.5],
}


def signal(df: pd.DataFrame, squeeze_window: int = 48, breakout_std: float = 2.0) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    close = df["close"]
    ma = close.rolling(window=squeeze_window, min_periods=squeeze_window).mean()
    rolling_std = close.rolling(window=squeeze_window, min_periods=squeeze_window).std()

    upper_barrier = ma + breakout_std * rolling_std
    sig = np.where(close > upper_barrier, 1.0, 0.0)

    warmup = min(squeeze_window, n)
    sig[:warmup] = 0.0

    return sig.astype(np.float64)
