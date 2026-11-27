import numpy as np
import pandas as pd

NAME: str = "slot_19"
THESIS: str = (
    "A narrow consolidation with little trading can indicate that aggressive "
    "sellers have paused. When the first strong positive bar clears the range, "
    "traders who kept selling near its upper edge can lose on the ensuing move."
)
FAILS_WHEN: str = (
    "Quiet volume can reflect a lack of buyers as well as a lack of sellers. "
    "In a thin market a small order can create an apparent breakout that reverses "
    "once ordinary volume returns."
)
GRID: dict[str, list[int | float]] = {
    "quiet_hours": [6, 10, 14, 18],
    "quiet_ratio": [0.5, 0.6, 0.7, 0.8],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    hours = int(params["quiet_hours"])
    quiet_ratio = float(params["quiet_ratio"])
    close = df["close"]
    volume = df["volume"]
    quiet_volume = volume.shift(1).rolling(hours).mean()
    baseline = volume.shift(hours + 1).rolling(96).mean()
    ceiling = df["high"].shift(1).rolling(hours).max()
    floor = df["low"].shift(1).rolling(hours).min()
    entry = (
        (baseline > 0.0)
        & (quiet_volume < quiet_ratio * baseline)
        & (ceiling < floor * 1.015)
        & (close > ceiling)
        & (close > df["open"])
    )
    return entry.astype(float).rolling(6, min_periods=1).max().to_numpy(dtype=float)
