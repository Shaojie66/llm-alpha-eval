from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "slot_22"
THESIS = (
    "Institutional market participation drops significantly on weekends, causing bid-ask spreads to widen "
    "and liquidity depth to thin. Imposing a stricter momentum hurdle during weekend sessions prevents "
    "excessive exposure to erratic weekend volatility while maintaining baseline weekday trend participation."
)
FAILS_WHEN = (
    "The hypothesis underperforms during strong weekend-driven crypto/macro trends that proceed without institutional "
    "participation. Stricter weekend hurdles may cause late entries or completely missed trend segments."
)
GRID: dict[str, list[int | float]] = {
    "trend_window": [24, 48, 72, 96],
    "min_trend_return": [0.00, 0.005, 0.010, 0.015],
}


def signal(df: pd.DataFrame, trend_window: int = 48, min_trend_return: float = 0.005) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    close = df["close"]
    ma = close.rolling(window=trend_window, min_periods=trend_window).mean()

    is_weekday = df.index.dayofweek < 5
    weekday_long = close > ma
    weekend_long = close > (ma * (1.0 + min_trend_return))

    sig = np.where(is_weekday, weekday_long, weekend_long).astype(np.float64)

    warmup = min(trend_window, n)
    sig[:warmup] = 0.0

    return sig
