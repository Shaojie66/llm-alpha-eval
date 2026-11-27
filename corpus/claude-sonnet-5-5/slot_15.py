from __future__ import annotations

import numpy as np
import pandas as pd

NAME: str = "slot_15"
THESIS: str = (
    "Abrupt jumps of realized volatility above its trailing baseline mark regime breaks, "
    "such as deleveraging, liquidity withdrawal or news shocks, where drawdowns are larger "
    "than average. Stepping to cash for a cooldown period after a spike avoids the worst "
    "of the instability. Leveraged holders who stay through the shock are on the losing side."
)
FAILS_WHEN: str = (
    "Fails in V-shaped recoveries where volatility spikes and price rebounds immediately, "
    "so cash misses the rebound. It also fails in persistently noisy regimes where the "
    "baseline adapts and spikes are common."
)
GRID: dict[str, list[int | float]] = {
    "spike_mult": [1.25, 1.5, 1.75, 2.0],
    "cooldown": [6, 12, 18],
}


def signal(df: pd.DataFrame, spike_mult: float, cooldown: int) -> np.ndarray:
    cooldown = int(cooldown)
    ret = df["close"].pct_change()
    vol = ret.rolling(24).std()
    baseline = vol.shift(1).rolling(336).mean()
    spike = (vol > float(spike_mult) * baseline).astype(float)
    in_cooldown = spike.rolling(cooldown, min_periods=1).max() > 0.0
    cond = (~in_cooldown).to_numpy()
    warm = np.arange(len(df)) >= 24 + 336 + 1
    return np.where(cond & warm, 1.0, 0.0).astype(np.float64)
