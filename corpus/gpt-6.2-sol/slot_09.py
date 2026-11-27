import numpy as np
import pandas as pd

NAME: str = "slot_09"
THESIS: str = (
    "A break below a short-term lower band during a rising slow trend can reflect "
    "temporary selling into a market where underlying demand persists. Traders who "
    "sell into the dip can lose the recovery as buyers return."
)
FAILS_WHEN: str = (
    "At the start of a sustained reversal, the slow average can keep rising after "
    "demand has already weakened. The lower-band break then anticipates further losses "
    "while the slow filter catches up."
)
GRID: dict[str, list[int | float]] = {
    "band_hours": [18, 24, 30, 36],
    "band_width": [1.5, 1.75, 2.0, 2.25],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    band_hours = int(params["band_hours"])
    band_width = float(params["band_width"])
    close = df["close"]
    bands = close.shift(1).rolling(band_hours)
    middle = bands.mean()
    lower = middle - band_width * bands.std(ddof=0)
    slow = close.rolling(120).mean()
    trend = slow.diff(12)
    entry = (close < lower) & (trend >= 0.0)
    exit_ = (close >= middle) | (trend < 0.0)
    state = entry.astype(float).where(entry | exit_).ffill().fillna(0.0)
    return state.to_numpy(dtype=float)
