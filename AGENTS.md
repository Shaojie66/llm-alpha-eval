# Project Rules & Architecture Conventions

`llm-alpha-eval` is a clean-room, open-source falsification benchmark for evaluating LLM-generated trading hypotheses under strict anti-leakage, permutation, and multiple-testing controls.

## Directory Layout

- `src/alpha_eval/`: Core library (`contract.py`, `data.py`, `backtest.py`, `permute.py`, `gates.py`, `fdr.py`, `benchmark.py`, `plots.py`, `llm/`).
- `scripts/`: Reproducible CLI entry points (`calibrate_null.py`, `generate_corpus.py`, `run_benchmark.py`).
- `vignettes/`: Standalone methodological appendices (`n1_analog_identifiability.py`).
- `corpus/<model_slug>/`: Frozen, versioned LLM raw outputs and extracted strategy modules so all metrics and figures reproduce offline without API keys.
- `results/`: Reproducible summary CSVs (`calibration_null.csv`, `summary_by_model.csv`, `ledger_full.csv`) and tracked PNG figures in `results/figures/`.
- `data/`: Ignored by Git. Local public OHLCV parquet caches and verified raw archives (`data.binance.vision`, FRED).
- `tests/`: Automated unit, statistical power, AST sandbox, and repository hygiene tests.

## Non-Negotiable Statistical & Engineering Invariants

1. **Strict Out-of-Sample Hygiene**: Any strategy that fails AST validation, causal prefix-invariance checks, Gate 1 (in-sample Sharpe + parameter plateau), or Gate 2 (in-sample block-hour permutation) MUST NEVER touch out-of-sample data (`index >= IS_END`).
2. **No Bypassing the Sandbox or Causality Checks**: Every generated strategy module must pass static AST allowlist verification (`contract.py`) and randomized prefix-invariance verification (`check_causal`) before backtesting.
3. **Exact Execution Accounting**: Positions are long-flat binary (`0.0` or `1.0`). `pos[t]` decided at bar `t` close earns simple return `r[t+1]`, with exact multiplicative one-way turnover cost `(1 - fee * |delta_pos|) * (1 + held * r) - 1`. Sharpe ratios are computed strictly on net simple returns (never log returns) to prevent volatility-drag bias.
4. **Order-Independent Multiple Testing**: Every hypothesis that enters Gate 3 (Walk-Forward OOS) is recorded permanently in the experiment ledger and included in the batch Benjamini-Hochberg family. Hypotheses that die at Gate 3 enter BH with `p = 1.0`.
5. **Immutable Thresholds**: Statistical gate thresholds (`IS_END`, `G1_MIN_SHARPE`, `PLATEAU_RATIO`, `G2_MAX_P`, `G3_MIN_SHARPE`, `G4_MAX_P`, `PRIMARY_FEE_BPS`) are locked in code and `DECISIONS.md`. Never tune thresholds after observing out-of-sample results.
6. **Public Clean-Room Hygiene**: All tracked source code, docs, tests, and comments must be in English and free of local machine paths, credentials, or private financial data. Enforced automatically by `tests/test_hygiene.py`.

## Verification Commands

All commits are guarded by `.githooks/pre-commit`:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest -q
```
