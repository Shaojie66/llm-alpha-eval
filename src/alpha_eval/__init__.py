"""alpha_eval: falsification benchmark for LLM-generated trading hypotheses."""

from alpha_eval.backtest import CausalCheckResult, bar_returns, check_causal, log_growth, net_returns, sharpe
from alpha_eval.contract import (
    ContractError,
    StrategySpec,
    canonical_fingerprint,
    exact_fingerprint,
    load_strategy_from_source,
)
from alpha_eval.fdr import bh_qvalues
from alpha_eval.gates import EvalConfig, GateOutcome, evaluate_strategy
from alpha_eval.permute import permute_bars, permute_bars_naive

__all__ = [
    "CausalCheckResult",
    "ContractError",
    "EvalConfig",
    "GateOutcome",
    "StrategySpec",
    "bar_returns",
    "bh_qvalues",
    "canonical_fingerprint",
    "check_causal",
    "evaluate_strategy",
    "exact_fingerprint",
    "load_strategy_from_source",
    "log_growth",
    "net_returns",
    "permute_bars",
    "permute_bars_naive",
    "sharpe",
]
