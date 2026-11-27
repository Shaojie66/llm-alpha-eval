import numpy as np
import pandas as pd

NAME: str = "slot_18"
THESIS: str = (
    "A rising ratio of absolute price movement to traded quote value can indicate "
    "that available liquidity absorbs less order flow before price changes. "
    "Spot holders who stay exposed as impact rises can bear larger losses when "
    "other holders need to sell quickly."
)
FAILS_WHEN: str = (
    "In a thin market dominated by buyers, high price impact can accompany a "
    "persistent rally and the filter stays in cash. In a sudden selloff, a trailing "
    "average can be slow to recognize the deterioration."
)
GRID: dict[str, list[int | float]] = {
    "impact_hours": [12, 24, 36, 48],
    "impact_cap": [0.9, 1.1, 1.3, 1.5],
}


def signal(df: pd.DataFrame, **params) -> np.ndarray:
    hours = int(params["impact_hours"])
    impact_cap = float(params["impact_cap"])
    close = df["close"]
    quote_volume = close * df["volume"]
    absolute_return = (close / close.shift(1) - 1.0).abs()
    impact = absolute_return / quote_volume.where(quote_volume > 0.0)
    recent = impact.rolling(hours).mean()
    baseline = impact.shift(hours).rolling(168).mean()
    return ((baseline > 0.0) & (recent <= impact_cap * baseline)).to_numpy(
        dtype=float
    )
