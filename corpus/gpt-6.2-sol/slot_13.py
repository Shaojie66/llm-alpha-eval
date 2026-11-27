import math

import numpy as np
import pandas as pd

NAME: str = "slot_13"
THESIS: str = (
    "An upside trend with contained high-low volatility may reflect sustained demand "
    "in a market with enough depth to absorb ordinary selling. Traders who fade "
    "that steady trend can lose as buyers continue to lift offers."
)
FAILS_WHEN: str = (
    "When sustained upside repricing comes with large ranges, the volatility cap "
    "removes exposure during the trend. A sharp loss after a period of narrow "
    "ranges can also occur before the rolling estimate rises enough to trigger cash."
)
GRID: dict[str, list[int | float]] = {
    "trend_hours": [36, 60, 84, 108],
    "vol_cap": [1.0, 1.15, 1.3, 1.45],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    trend_hours = int(params["trend_hours"])
    vol_cap = float(params["vol_cap"])
    close = df["close"]
    range_variance = np.log(df["high"] / df["low"]) ** 2 / (4.0 * math.log(2.0))
    volatility = np.sqrt(range_variance.rolling(24).mean())
    baseline = volatility.shift(1).rolling(168).median()
    uptrend = close > close.rolling(trend_hours).mean()
    return (
        uptrend & (baseline > 0.0) & (volatility <= vol_cap * baseline)
    ).to_numpy(dtype=float)
