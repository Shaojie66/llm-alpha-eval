import numpy as np
import pandas as pd

NAME: str = "slot_06"
THESIS: str = (
    "Urgent selling over several hours can push price below its recent average even "
    "when the underlying willingness to buy has barely changed. Traders who sell after "
    "the sharp drop concede a price discount to buyers who wait for the rebound."
)
FAILS_WHEN: str = (
    "If informed selling marks a lasting repricing, the prior average is too high and "
    "buying the dip exposes the strategy to further losses. In a tight range the "
    "recovery can be too small to cover two trades."
)
GRID: dict[str, list[int | float]] = {
    "dip_hours": [3, 5, 7, 9],
    "dip_bps": [60, 100, 140, 180],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    dip_hours = int(params["dip_hours"])
    dip = float(params["dip_bps"]) / 10000.0
    close = df["close"]
    average = close.shift(1).rolling(24).mean()
    change = close / close.shift(dip_hours) - 1.0
    entry = (change < -dip) & (close < average * (1.0 - dip / 2.0))
    exit_ = close >= average
    state = entry.astype(float).where(entry | exit_).ffill().fillna(0.0)
    return state.to_numpy(dtype=float)
