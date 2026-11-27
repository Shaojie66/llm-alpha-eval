import numpy as np
import pandas as pd

NAME: str = "slot_12"
THESIS: str = (
    "A narrow trading range can persist while buyers wait for liquidity or conviction "
    "to improve. When the hourly range widens and price closes above the compression "
    "range, traders who sold near its ceiling may have to repurchase at higher prices."
)
FAILS_WHEN: str = (
    "A wide bar can clear a tight range on a temporary order imbalance that leaves "
    "no sustained demand. The strategy gives up its initial gain if price revisits "
    "the range before the holding window ends."
)
GRID: dict[str, list[int | float]] = {
    "squeeze_hours": [8, 12, 16, 20],
    "expansion_ratio": [1.25, 1.5, 1.75, 2.0],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    hours = int(params["squeeze_hours"])
    expansion = float(params["expansion_ratio"])
    high = df["high"]
    low = df["low"]
    close = df["close"]
    bar_range = (high - low) / close
    quiet_range = bar_range.shift(1).rolling(hours).mean()
    baseline = bar_range.shift(hours + 1).rolling(72).mean()
    upper = high.shift(1).rolling(hours).max()
    entry = (
        (quiet_range > 0.0)
        & (quiet_range < 0.7 * baseline)
        & (bar_range > expansion * quiet_range)
        & (close > upper)
    )
    return entry.astype(float).rolling(8, min_periods=1).max().to_numpy(dtype=float)
