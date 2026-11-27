import numpy as np
import pandas as pd

NAME: str = "slot_04"
THESIS: str = (
    "If price is above its slow average and that average is rising faster than it "
    "did over the preceding interval, improving demand may still be drawing buyers in. "
    "Traders who take profits early can forgo the rest of the move."
)
FAILS_WHEN: str = (
    "Late-stage rallies can produce steepening average slopes shortly before demand "
    "runs out. A few large observations entering or leaving the rolling window can "
    "also change its slope in a sideways market."
)
GRID: dict[str, list[int | float]] = {
    "average_hours": [72, 96, 120, 144],
    "slope_hours": [6, 12, 18, 24],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    average_hours = int(params["average_hours"])
    slope_hours = int(params["slope_hours"])
    close = df["close"]
    average = close.rolling(average_hours).mean()
    slope = average / average.shift(slope_hours) - 1.0
    accelerating = slope > slope.shift(slope_hours)
    return ((close > average) & (slope > 0.0) & accelerating).to_numpy(dtype=float)
