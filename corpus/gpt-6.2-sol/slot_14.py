import numpy as np
import pandas as pd

NAME: str = "slot_14"
THESIS: str = (
    "When large upward returns account for most recent squared moves, aggressive "
    "buyers may be imposing more price impact than aggressive sellers. Sellers who "
    "treat both sides of the return distribution as equally risky can miss a persistent rise."
)
FAILS_WHEN: str = (
    "An isolated upward jump can dominate the rolling sums long after buying "
    "pressure fades. Upside variation can also dominate during a late rally in "
    "a broader decline that resumes before the signal clears."
)
GRID: dict[str, list[int | float]] = {
    "hours": [24, 48, 72, 96],
    "upside_share": [0.55, 0.6, 0.65, 0.7],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    hours = int(params["hours"])
    upside_share = float(params["upside_share"])
    returns = np.log(df["close"]).diff()
    positive_square = returns.clip(lower=0.0) ** 2
    negative_square = returns.clip(upper=0.0) ** 2
    upside = positive_square.rolling(hours).mean()
    downside = negative_square.rolling(hours).mean()
    return (upside > upside_share * (upside + downside)).to_numpy(dtype=float)
