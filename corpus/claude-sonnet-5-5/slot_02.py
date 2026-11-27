from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_02"
THESIS: str = (
    "A close above the prior rolling high signals range expansion where resting sell orders "
    "are exhausted and stop orders of short-term shorts trigger, feeding continuation. "
    "Participants who sold into resistance and breakout-fading mean reverters are on the "
    "losing side until the lower channel breaks."
)
FAILS_WHEN: str = (
    "Fails in false-breakout regimes where price pokes above the channel and quickly reverses "
    "inside a wide range. Frequent entries near the top followed by exits near the bottom "
    "lock in losses plus costs."
)
GRID: dict[str, list[int | float]] = {
    "entry_n": [24, 48, 72, 96, 120],
    "exit_n": [12, 24, 36],
}


def valid(**params) -> bool:
    return params["exit_n"] <= params["entry_n"]


def signal(df: pd.DataFrame, entry_n: int, exit_n: int) -> np.ndarray:
    close = df["close"]
    upper = df["high"].rolling(int(entry_n)).max().shift(1)
    lower = df["low"].rolling(int(exit_n)).min().shift(1)
    entry = (close > upper).to_numpy()
    exit_ = (close < lower).to_numpy()
    state = np.full(len(df), np.nan)
    state[entry] = 1.0
    state[exit_] = 0.0
    out = pd.Series(state).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    return out
