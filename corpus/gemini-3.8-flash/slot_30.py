from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "slot_30"
THESIS = (
    "A robust trading regime requires positive price drift, active volume participation, and bounded volatility. "
    "Combining these three factors into a composite gate ensures that capital is only deployed when market momentum is real, "
    "liquidity is sufficient for low-slippage execution, and downside turbulence is minimal."
)
FAILS_WHEN = (
    "This conservative composite gate can be overly restrictive during rapid market recoveries or sudden momentum surges. "
    "If any single component (such as volume during an initial low-volume breakout) lags, the strategy misses early trend entry."
)
GRID: dict[str, list[int | float]] = {
    "drift_window": [24, 48, 72, 96],
    "vol_mult": [0.8, 1.0, 1.2, 1.4],
}


def signal(df: pd.DataFrame, drift_window: int = 48, vol_mult: float = 1.0) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    close = df["close"]
    volume = df["volume"]
    ret = close.pct_change()

    drift_ok = close > close.shift(drift_window)

    baseline_window = drift_window * 2
    vol_mean = volume.rolling(window=drift_window, min_periods=drift_window).mean()
    vol_baseline = volume.rolling(window=baseline_window, min_periods=baseline_window).mean()
    vol_ok = vol_mean >= (vol_baseline * vol_mult)

    realized_vol = ret.rolling(window=drift_window, min_periods=drift_window).std()
    vol_upper = realized_vol.rolling(window=baseline_window, min_periods=baseline_window).mean() * 1.5
    calm_ok = realized_vol <= vol_upper

    sig = np.where(drift_ok & vol_ok & calm_ok, 1.0, 0.0)

    warmup = min(baseline_window + 1, n)
    sig[:warmup] = 0.0

    return sig.astype(np.float64)
