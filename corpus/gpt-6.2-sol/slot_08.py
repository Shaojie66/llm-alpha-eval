import numpy as np
import pandas as pd

NAME: str = "slot_08"
THESIS: str = (
    "When smoothed down moves dominate up moves, price-insensitive sellers may have "
    "completed much of their execution. Traders who join the selling at that point "
    "may give up the rebound as the pressure normalizes."
)
FAILS_WHEN: str = (
    "Persistent liquidation or negative information can keep selling pressure "
    "dominant for many hours. A neutrality exit can then arrive only after a "
    "sustained drawdown."
)
GRID: dict[str, list[int | float]] = {
    "hours": [8, 12, 16, 20],
    "oversold": [0.2, 0.25, 0.3, 0.35],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    hours = int(params["hours"])
    oversold = float(params["oversold"])
    move = df["close"].diff()
    gains = move.clip(lower=0.0)
    losses = -move.clip(upper=0.0)
    up = gains.ewm(alpha=1.0 / hours, min_periods=hours, adjust=False).mean()
    down = losses.ewm(alpha=1.0 / hours, min_periods=hours, adjust=False).mean()
    total = up + down
    entry = (total > 0.0) & (up < oversold * total)
    exit_ = (up >= 0.5 * total) | (total == 0.0)
    state = entry.astype(float).where(entry | exit_).ffill().fillna(0.0)
    return state.to_numpy(dtype=float)
