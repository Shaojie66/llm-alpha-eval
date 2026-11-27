import numpy as np
import pandas as pd

NAME: str = "slot_07"
THESIS: str = (
    "An unusually negative price deviation relative to the recent trading range may "
    "temporarily compensate buyers for absorbing aggressive sell orders. Sellers "
    "demanding immediate execution may miss the recovery toward the recent mean."
)
FAILS_WHEN: str = (
    "During sustained bearish repricing, standardizing by recent dispersion can "
    "make an early leg of a decline appear unusually cheap. A falling mean can "
    "normalize the deviation while price remains below the entry."
)
GRID: dict[str, list[int | float]] = {
    "hours": [24, 36, 48, 60],
    "entry_z": [1.5, 1.75, 2.0, 2.25],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    hours = int(params["hours"])
    hurdle = float(params["entry_z"])
    price = np.log(df["close"])
    reference = price.shift(1).rolling(hours)
    average = reference.mean()
    deviation = reference.std(ddof=0)
    entry = (deviation > 0.0) & (price < average - hurdle * deviation)
    exit_ = price >= average
    state = entry.astype(float).where(entry | exit_).ffill().fillna(0.0)
    return state.to_numpy(dtype=float)
