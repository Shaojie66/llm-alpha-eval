import numpy as np
import pandas as pd

NAME: str = "slot_23"
THESIS: str = (
    "Participants who repeatedly execute at roughly the same hour can reinforce "
    "a positive move that has persisted across a full daily cycle. Sellers who "
    "expect the move to fade can lose if those scheduled buy orders recur."
)
FAILS_WHEN: str = (
    "A positive daily return driven by a one-off catalyst can reverse once the "
    "initial buying ends. The same-hour evidence is weak when trading schedules "
    "shift across days or when hourly returns mostly reflect noise."
)
GRID: dict[str, list[int | float]] = {
    "daily_bps": [25, 50, 75, 100],
    "positive_days": [1, 2, 3],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    hurdle = float(params["daily_bps"]) / 10000.0
    positive_days = int(params["positive_days"])
    close = df["close"]
    daily_return = close / close.shift(24) - 1.0
    hourly_move = close.diff()
    first = hourly_move.shift(24)
    second = hourly_move.shift(48)
    third = hourly_move.shift(72)
    positive_count = (
        (first > 0.0).astype(int)
        + (second > 0.0).astype(int)
        + (third > 0.0).astype(int)
    )
    return (
        (daily_return > hurdle) & third.notna() & (positive_count >= positive_days)
    ).to_numpy(dtype=float)
