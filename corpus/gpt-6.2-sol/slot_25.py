import numpy as np
import pandas as pd

NAME: str = "slot_25"
THESIS: str = (
    "A positive 168-hour return at the UTC weekly reset may identify demand from "
    "allocation changes that take several sessions to complete. Traders who sell "
    "into the new week can lose when the existing demand persists and recent "
    "price action confirms it."
)
FAILS_WHEN: str = (
    "When rebalancing is contrarian, institutions may use the new week to sell "
    "last week's winners. The weekly snapshot can also miss new demand first "
    "established midweek."
)
GRID: dict[str, list[int | float]] = {
    "weekly_bps": [0, 50, 100, 150],
    "confirm_hours": [24, 36, 48, 60],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    hurdle = float(params["weekly_bps"]) / 10000.0
    confirm_hours = int(params["confirm_hours"])
    close = df["close"]
    weekly_return = close / close.shift(168) - 1.0
    reset = (df.index.dayofweek == 0) & (df.index.hour == 0)
    reset_return = weekly_return.where(reset).ffill()
    recent_up = close > close.shift(confirm_hours)
    return ((reset_return > hurdle) & (weekly_return > 0.0) & recent_up).to_numpy(
        dtype=float
    )
