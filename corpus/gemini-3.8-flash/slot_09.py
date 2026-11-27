from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "slot_09"
THESIS = (
    "Buying statistical pullbacks to lower Bollinger bands in the direction of an overarching macro trend "
    "combines mean reversion with structural trend support. Counter-trend sellers shorting into long-term support "
    "provide favorable entry liquidity before trend continuation resumes."
)
FAILS_WHEN = (
    "This strategy suffers when a broader secular trend reverses swiftly into a multi-month bear market. "
    "The trend guard lags behind fast momentum transitions, causing the system to buy lower band penetrations "
    "during initial collapse stages."
)
GRID: dict[str, list[int | float]] = {
    "bb_window": [20, 30, 40, 50],
    "bb_std": [1.5, 2.0, 2.5, 3.0],
}


def signal(df: pd.DataFrame, bb_window: int = 30, bb_std: float = 2.0) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    close = df["close"]
    trend_window = bb_window * 4
    trend_ma = close.rolling(window=trend_window, min_periods=trend_window).mean()
    trend_ok = close >= trend_ma

    ma = close.rolling(window=bb_window, min_periods=bb_window).mean()
    std = close.rolling(window=bb_window, min_periods=bb_window).std()
    lower_band = ma - bb_std * std

    entries = (close < lower_band) & trend_ok
    exits = close >= ma

    pos_series = pd.Series(np.nan, index=df.index, dtype=np.float64)
    pos_series.loc[entries] = 1.0
    pos_series.loc[exits] = 0.0

    pos = pos_series.ffill().fillna(0.0).to_numpy(dtype=np.float64)

    warmup = min(trend_window, n)
    pos[:warmup] = 0.0

    return pos
