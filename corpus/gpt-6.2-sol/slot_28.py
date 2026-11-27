import numpy as np
import pandas as pd

NAME: str = "slot_28"
THESIS: str = (
    "A short-term advance within an established multi-day uptrend may indicate "
    "that aggressive hourly buyers are reinforcing longer-lived demand. Sellers "
    "who treat the hourly move as an isolated fluctuation can lose on continuation."
)
FAILS_WHEN: str = (
    "A sharp rally from a declining market can run for many hours before the "
    "slow trend turns positive. The fast filter can also repeatedly exit on "
    "brief pullbacks within a still profitable slow trend."
)
GRID: dict[str, list[int | float]] = {
    "fast_hours": [6, 12, 18, 24],
    "slow_hours": [72, 120, 168, 216],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    fast_hours = int(params["fast_hours"])
    slow_hours = int(params["slow_hours"])
    close = df["close"]
    fast_up = close > close.shift(fast_hours)
    slow_average = close.rolling(slow_hours).mean()
    slow_up = (close > slow_average) & (slow_average > slow_average.shift(24))
    return (fast_up & slow_up).to_numpy(dtype=float)
