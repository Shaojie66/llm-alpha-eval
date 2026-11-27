from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "slot_18"
THESIS = (
    "The Amihud illiquidity ratio measures the price impact per unit of trading volume. "
    "High illiquidity indicates thin market depth where adverse price slippage and gap risks dominate. "
    "Staying long only during liquid periods ensures smooth execution and mitigates catastrophic left-tail liquidation risk."
)
FAILS_WHEN = (
    "This filter fails during high-conviction momentum rallies that happen in lower-volume environments, "
    "such as overnight or holiday drifts. The filter may keep the system in cash while prices appreciate steadily."
)
GRID: dict[str, list[int | float]] = {
    "window": [24, 48, 72, 96],
    "illiq_mult": [1.0, 1.5, 2.0, 2.5],
}


def signal(df: pd.DataFrame, window: int = 48, illiq_mult: float = 1.5) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change().abs()
    dollar_vol = close * volume
    illiq = ret / (dollar_vol + 1e-8)

    baseline_window = window * 3
    rolling_illiq = illiq.rolling(window=window, min_periods=window).mean()
    baseline_illiq = illiq.rolling(window=baseline_window, min_periods=baseline_window).mean()

    illiq_ok = rolling_illiq < (baseline_illiq * illiq_mult)
    trend_ok = close > close.rolling(window=window, min_periods=window).mean()

    sig = np.where(trend_ok & illiq_ok, 1.0, 0.0)

    warmup = min(baseline_window + 1, n)
    sig[:warmup] = 0.0

    return sig.astype(np.float64)
