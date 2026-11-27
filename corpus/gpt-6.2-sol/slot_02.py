import numpy as np
import pandas as pd

NAME: str = "slot_02"
THESIS: str = (
    "A close beyond the prior trading range can indicate that persistent demand has "
    "absorbed the offers that previously capped price. Traders who sell at the old "
    "ceiling lose if the same demand continues to lift prices."
)
FAILS_WHEN: str = (
    "A range break caused by a short-lived order imbalance can reverse as liquidity "
    "returns. The lower-band exit can then give back much of the breakout before "
    "the position closes."
)
GRID: dict[str, list[int | float]] = {
    "entry_hours": [36, 48, 60, 72],
    "exit_hours": [12, 16, 20, 24],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    entry_hours = int(params["entry_hours"])
    exit_hours = int(params["exit_hours"])
    close = df["close"]
    upper = df["high"].shift(1).rolling(entry_hours).max()
    lower = df["low"].shift(1).rolling(exit_hours).min()
    entry = close > upper
    exit_ = close < lower
    state = entry.astype(float).where(entry | exit_).ffill().fillna(0.0)
    return state.to_numpy(dtype=float)
