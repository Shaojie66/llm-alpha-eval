import numpy as np
import pandas as pd

NAME: str = "slot_01"
THESIS: str = (
    "Large buyers often split orders across many hours, allowing a medium-horizon "
    "price move to persist after the fast exponential average overtakes the slow one. "
    "Traders who sell early in that move give up exposure while the buy program continues."
)
FAILS_WHEN: str = (
    "In a sideways market with frequent reversals, the averages can cross repeatedly "
    "without a sustained directional move. The small gains in that regime can be "
    "consumed by round-trip costs."
)
GRID: dict[str, list[int | float]] = {
    "fast_span": [12, 18, 24, 30],
    "slow_span": [48, 72, 96, 120],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    fast_span = int(params["fast_span"])
    slow_span = int(params["slow_span"])
    close = df["close"]
    fast = close.ewm(span=fast_span, min_periods=fast_span, adjust=False).mean()
    slow = close.ewm(span=slow_span, min_periods=slow_span, adjust=False).mean()
    return (fast > slow).to_numpy(dtype=float)
