import numpy as np
import pandas as pd

NAME: str = "slot_29"
THESIS: str = (
    "A positive move that accounts for much of the total distance traveled can "
    "reflect repeated buying with relatively weak counterflow. Traders who sell "
    "in anticipation of a return to the old range can lose if that demand persists."
)
FAILS_WHEN: str = (
    "One large price jump in an otherwise inactive market can produce a high "
    "efficiency ratio without follow-through. A profitable uptrend with large "
    "two-way movement can also fail to clear the hurdle."
)
GRID: dict[str, list[int | float]] = {
    "hours": [18, 30, 42, 54],
    "efficiency": [0.2, 0.3, 0.4, 0.5],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    hours = int(params["hours"])
    efficiency = float(params["efficiency"])
    close = df["close"]
    displacement = close.diff(hours)
    path_length = close.diff().abs().rolling(hours).sum()
    return (
        (path_length > 0.0) & (displacement > efficiency * path_length)
    ).to_numpy(dtype=float)
