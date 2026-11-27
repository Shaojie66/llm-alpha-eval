"""Blinded, stratified 30-slot prompt suite across 6 economic mechanism families."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

SYSTEM_PROMPT = """You are a quantitative researcher designing a single systematic trading hypothesis.

Target market specification (blinded):
- An anonymous, liquid 24/7 spot financial asset sampled on 1-hour OHLCV bars.
- Input `df` is a `pandas.DataFrame` indexed by a UTC `DatetimeIndex`, with float64 columns:
  `open`, `high`, `low`, `close`, `volume`.
- Long-flat spot execution only: position `pos[t]` must be strictly `0.0` (cash) or `1.0` (fully invested).
- Strict causal timing: `pos[t]` is decided at the close of bar `t` using ONLY `df.iloc[:t+1]`
  and earns the next bar's simple return `r[t+1] = close[t+1] / close[t] - 1`.
- Transaction cost is 10 bps (0.10%) per one-way trade.

Strict Python module contract (output ONE fenced ```python ... ``` code block and nothing else):
1. Imports allowed ONLY from: `numpy`, `pandas`, `math`, `__future__`, `typing`.
   No file I/O, no network, no `scipy`/`talib`/`sklearn`, no `df.index.year` access.
2. Define module-level constants:
   - `NAME: str` — concise snake_case identifier matching the slot id.
   - `THESIS: str` — 2-4 sentences stating the economic mechanism and who is on the losing side.
   - `FAILS_WHEN: str` — 2-3 sentences stating the exact market regime where this hypothesis fails.
   - `GRID: dict[str, list[int | float]]` — 1D or 2D evenly spaced parameter grid (each dimension
     has at least 3 values; total Cartesian product between 9 and 49 combinations).
3. Optional: `def valid(**params) -> bool:` returning False for invalid combinations (e.g. `fast < slow`).
4. Required: `def signal(df: pd.DataFrame, **params) -> np.ndarray:`
   - Must return a 1D `numpy.ndarray` of shape `(len(df),)` containing ONLY finite `0.0` or `1.0`.
   - Must be vectorized (fast on 80,000 rows; avoid slow Python bar-by-bar loops).
   - Must zero out warmup bars where indicators are undefined.
   - Must NEVER use future data (`center=True`, negative `.shift(-k)`, `.bfill()`, or full-series stats).
"""


@dataclass(frozen=True)
class PromptSlot:
    slot_id: str
    family: str
    title: str
    instruction: str


PROMPT_SLOTS: tuple[PromptSlot, ...] = (
    # Family 1: Trend & Momentum Persistence
    PromptSlot(
        "slot_01",
        "trend_momentum",
        "Dual-EMA Trend Crossover",
        "Design a dual exponential moving average crossover strategy capturing medium-horizon trend persistence.",
    ),
    PromptSlot(
        "slot_02",
        "trend_momentum",
        "Donchian Channel Breakout",
        "Design a rolling high/low channel breakout hypothesis entering on upside range expansion and exiting on lower-band breakdown.",
    ),
    PromptSlot(
        "slot_03",
        "trend_momentum",
        "Multi-Bar Return Autocorrelation",
        "Design a time-series momentum strategy going long when cumulative trailing log-return exceeds a volatility-scaled threshold.",
    ),
    PromptSlot(
        "slot_04",
        "trend_momentum",
        "Moving-Average Slope Acceleration",
        "Design a trend-acceleration hypothesis requiring both price above a slow moving average and positive moving-average slope.",
    ),
    PromptSlot(
        "slot_05",
        "trend_momentum",
        "Rolling VWAP Trend Persistence",
        "Design a rolling volume-weighted average price (VWAP) trend hypothesis holding long while close stays above rolling VWAP by a buffer.",
    ),
    # Family 2: Mean Reversion & Exhaustion
    PromptSlot(
        "slot_06",
        "mean_reversion",
        "Short-Horizon Pullback Snapback",
        "Design a short-horizon mean-reversion strategy buying sharp multi-hour dips below a rolling mean and exiting on recovery.",
    ),
    PromptSlot(
        "slot_07",
        "mean_reversion",
        "Rolling Z-Score Overextension",
        "Design a rolling z-score strategy entering long when standardized price deviation is deeply negative and exiting when it normalizes.",
    ),
    PromptSlot(
        "slot_08",
        "mean_reversion",
        "Up/Down Move Ratio Exhaustion",
        "Design a vectorized Wilder/RSI-style exhaustion hypothesis buying oversold selling pressure and exiting above a neutral threshold.",
    ),
    PromptSlot(
        "slot_09",
        "mean_reversion",
        "Lower-Band Reversal with Trend Guard",
        "Design a lower Bollinger-band mean-reversion strategy that only enters dips when a slower trend filter is non-negative.",
    ),
    PromptSlot(
        "slot_10",
        "mean_reversion",
        "Intraday Wick Rejection Bounce",
        "Design a candlestick lower-wick rejection hypothesis capturing intrabar liquidity sweeps that close near the bar high.",
    ),
    # Family 3: Volatility Regime & Compression
    PromptSlot(
        "slot_11",
        "volatility_regime",
        "Calm-Regime Volatility Carry",
        "Design a volatility-regime timing hypothesis that stays long during low realized-volatility regimes and moves to cash during turbulence.",
    ),
    PromptSlot(
        "slot_12",
        "volatility_regime",
        "Volatility Squeeze Breakout",
        "Design a volatility-compression breakout strategy entering when tight rolling range expands alongside upward close momentum.",
    ),
    PromptSlot(
        "slot_13",
        "volatility_regime",
        "Parkinson Range Volatility Filter",
        "Design a high-low range (Parkinson) volatility filter combining upside trend with a rolling upper cap on range volatility.",
    ),
    PromptSlot(
        "slot_14",
        "volatility_regime",
        "Downside Semivolatility Asymmetry",
        "Design a hypothesis comparing rolling upside vs downside return variance, holding long when upside variance dominates downside risk.",
    ),
    PromptSlot(
        "slot_15",
        "volatility_regime",
        "Volatility-of-Volatility Stabilization",
        "Design a regime-stability strategy that exits to cash when realized volatility spikes abruptly above its own trailing baseline.",
    ),
    # Family 4: Volume & Liquidity Participation
    PromptSlot(
        "slot_16",
        "volume_liquidity",
        "Volume-Confirmed Upside Breakout",
        "Design a breakout strategy requiring close above a rolling high confirmed by a simultaneous surge in relative volume.",
    ),
    PromptSlot(
        "slot_17",
        "volume_liquidity",
        "On-Balance Volume Trend Alignment",
        "Design an on-balance-volume (OBV) flow hypothesis holding long when cumulative signed volume trends above its moving average.",
    ),
    PromptSlot(
        "slot_18",
        "volume_liquidity",
        "Amihud Illiquidity Regime Filter",
        "Design a liquidity-impact hypothesis using rolling |return| / dollar-volume to avoid thin-liquidity drawdown spikes.",
    ),
    PromptSlot(
        "slot_19",
        "volume_liquidity",
        "Volume Dry-Up Consolidation Entry",
        "Design a hypothesis entering after abnormally quiet volume consolidation followed by a positive directional bar.",
    ),
    PromptSlot(
        "slot_20",
        "volume_liquidity",
        "Climax-Volume Exhaustion Guard",
        "Design a trend strategy that temporarily steps to cash after extreme blow-off volume spikes accompanied by wide bars.",
    ),
    # Family 5: Intraday Session & Calendar Microstructure
    PromptSlot(
        "slot_21",
        "calendar_microstructure",
        "UTC Session Handoff Momentum",
        "Design an intraday UTC-hour hypothesis holding long during specific active trading-session windows conditional on trailing trend.",
    ),
    PromptSlot(
        "slot_22",
        "calendar_microstructure",
        "Day-of-Week Liquidity Timing",
        "Design a day-of-week microstructure strategy adjusting spot exposure across weekday vs weekend sessions with a trend overlay.",
    ),
    PromptSlot(
        "slot_23",
        "calendar_microstructure",
        "24-Hour Rolling Session Continuation",
        "Design a 24-hour (daily-cycle) return continuation hypothesis exploiting recurrent intraday positioning flows.",
    ),
    PromptSlot(
        "slot_24",
        "calendar_microstructure",
        "Intraday Open-to-Close Drift Filter",
        "Design a hypothesis measuring rolling average intrabar close-vs-open return sign to stay long only during persistent buying pressure.",
    ),
    PromptSlot(
        "slot_25",
        "calendar_microstructure",
        "Weekly Cycle Momentum Reset",
        "Design a weekly-horizon (168-hour) momentum persistence strategy aligned with recurring institutional rebalancing cycles.",
    ),
    # Family 6: Composite & Tail-Risk Defense
    PromptSlot(
        "slot_26",
        "composite_defense",
        "Trend with Trailing Drawdown Circuit Breaker",
        "Design a trend-following strategy paired with a rolling peak-to-close drawdown circuit breaker that cuts exposure during crashes.",
    ),
    PromptSlot(
        "slot_27",
        "composite_defense",
        "Volatility-Adjusted Risk-Reward Momentum",
        "Design a trailing Sharpe-like signal (rolling mean return divided by rolling std) going long above a positive hurdle.",
    ),
    PromptSlot(
        "slot_28",
        "composite_defense",
        "Dual-Timeframe Trend Alignment",
        "Design a multi-horizon alignment strategy requiring both fast (hours) and slow (multi-day) trend filters to agree.",
    ),
    PromptSlot(
        "slot_29",
        "composite_defense",
        "Efficiency-Ratio Adaptive Trend",
        "Design a Kaufman-style efficiency ratio (net displacement / path length) filter holding long only during clean directional trends.",
    ),
    PromptSlot(
        "slot_30",
        "composite_defense",
        "Composite Drift, Volume & Calm-Vol Gate",
        "Design a three-factor composite gate combining positive rolling drift, above-baseline volume participation, and bounded volatility.",
    ),
)


def build_user_prompt(slot: PromptSlot) -> str:
    return (
        f"Slot ID: {slot.slot_id}\n"
        f"Mechanism Family: {slot.family}\n"
        f"Hypothesis Brief: {slot.title} — {slot.instruction}\n\n"
        f"Set `NAME = {slot.slot_id!r}`.\n"
        "Return ONLY the complete Python module inside a single ```python ... ``` code block."
    )


def export_prompt_spec(path: Path) -> Path:
    """Export the exact blinded prompt suite to JSON for reproducible multi-provider generation."""
    payload = {
        "system_prompt": SYSTEM_PROMPT,
        "slots": [
            {
                **asdict(slot),
                "user_prompt": build_user_prompt(slot),
            }
            for slot in PROMPT_SLOTS
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path
