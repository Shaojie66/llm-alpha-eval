# llm-alpha-eval

**Benchmarking LLM-Generated Trading Hypotheses under Causal, Permutation, and Multiple-Testing Controls**

Most "LLM for quantitative trading" demos prompt a language model until a backtest displays a high Sharpe ratio, then stop. That workflow confounds three separate failure modes: hidden temporal look-ahead bugs, uncalibrated permutation nulls that mistake volatility timing for directional skill, and unreported multiple testing across retries.

`llm-alpha-eval` turns that question around. It is a deterministic, zero-leakage falsification benchmark that evaluates **180 blinded trading hypotheses** generated in a single pass across **6 models** (3 frontier cloud labs, 1 fast cloud model, and 2 local open-weight models) on **77,304 hourly bars** of public `BTCUSDT` spot data (`2018-01` to `2026-10`, with cross-asset transfer checked on `ETHUSDT`). Every raw generated strategy is frozen in [`corpus/`](corpus/) so all statistics and figures reproduce offline without any API keys.

---

## Key Empirical Findings

Across **180 blind hypotheses** (30 stratified economic prompts per model, primary one-way transaction cost **10 bps**):

1. **Zero survivors after statistical falsification (`0 / 180` at Benjamini-Hochberg `q < 0.01`)**: 171 modules passed static AST sandbox and schema checks, 139 passed randomized prefix-invariance causality checks (`check_causal`), 57 cleared in-sample Sharpe and parameter-plateau screening (Gate 1), 20 cleared in-sample 7-day block-hour permutation (`p < 0.01`, Gate 2), and 4 cleared out-of-sample walk-forward Sharpe (`>= 0.3`, Gate 3). All 4 failed Gate 4 out-of-sample block-hour permutation (`p = 0.069` to `0.282`, BH-adjusted `q >= 0.949`).
2. **Walk-forward OOS Sharpe alone is not enough**: `Gemini 4 Carbon`'s `slot_16` achieved `IS Sharpe = 1.56`, `Walk-Forward OOS Sharpe = 0.78` on `BTCUSDT`, and `0.69` on `ETHUSDT` at 10 bps. Under a standard backtest it looks like genuine alpha. Gate 4 OOS block-hour permutation immediately rejects it (`p = 0.282`): preserving weekly drift shows that 28% of directionally randomized OOS paths match or beat it.
3. **100% post-2025 decay across all OOS entrants**: Every single one of the 20 strategies that entered out-of-sample testing produced a **negative Sharpe ratio** in the post-2025 window (`2025-01` to `2026-10`), including all four Gate 3 passers (`-0.17` to `-0.57`).
4. **Dynamic prefix-invariance testing catches look-ahead bugs that static linters miss**: `Qwen 3 8B` (`slot_14`) filtered positive returns across the entire array (`upside_returns = returns[returns > 0]`) and then sliced `[i - window + 1 : i + 1]` inside a bar loop, silently peeking roughly `2x` forward into future bars without using `center=True`, `shift(-k)`, or `bfill()`. `check_causal` caught it automatically at bar 1779.
5. **Naive i.i.d. bar shuffling inflates 1% false positives by 6x**: In a 1,200-trial Monte Carlo calibration on zero-edge synthetic markets (`200` replications x `499` permutations), naive global shuffling pushed empirical `P(p < 0.01)` to **0.060** and `P(p < 0.05)` to **0.095** on regime-switching low-volatility timing, while `7d x UTC-hour` block permutation held them to **0.015** and **0.045**.

---

## Multi-Model Benchmark Summary (`BTCUSDT 1h`, `IS < 2022-01-01`, `1,000` Permutations)

| Model | Tier | Generated | Contract Valid | Causal Oracle | G1: IS + Plateau | G2: IS Perm (`p<.01`) | G3: WF OOS (`>=0.3`) | G4: OOS Perm (`p<.01`) | BH FDR (`q<.01`) | Median IS Sharpe | Median OOS WF (10 bps) | Median OOS WF (80 bps) | Median ETH WF (10 bps) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemini 4 Carbon** | Frontier Cloud | 30 | 30 | 29 | 25 | 8 | 4 | 0 | 0 | 1.180 | 0.212 | -2.550 | 0.182 |
| **GPT-6.2 Sol** | Frontier Cloud | 30 | 30 | 30 | 8 | 2 | 0 | 0 | 0 | 0.400 | -0.194 | -4.486 | -0.278 |
| **Claude Sonnet 5.5** | Frontier Cloud | 30 | 30 | 24 | 11 | 3 | 0 | 0 | 0 | 0.630 | -0.399 | -4.436 | -0.369 |
| **Gemini 3.8 Flash** | Fast Cloud | 30 | 30 | 22 | 9 | 5 | 0 | 0 | 0 | 0.633 | -0.892 | -5.747 | -0.652 |
| **Gemma 4 26B** | Local Open | 30 | 26 | 23 | 2 | 1 | 0 | 0 | 0 | 0.295 | 0.107 | -1.119 | -0.119 |
| **Qwen 3 8B** | Local Open | 30 | 25 | 11 | 2 | 1 | 0 | 0 | 0 | 0.000 | -0.529 | -6.472 | -0.698 |
| **Total** | — | **180** | **171** | **139** | **57** | **20** | **4** | **0** | **0** | — | — | — | — |

Full per-strategy records live in [`results/ledger_full.csv`](results/ledger_full.csv) and [`results/summary_by_model.csv`](results/summary_by_model.csv).

![Multi-model survival funnel and failure taxonomy](results/figures/fig1_survival_funnel.png)

---

## Architecture & Statistical Methodology

### 1. Blinded Generation & AST Code Sandbox (`src/alpha_eval/contract.py`, `src/alpha_eval/llm/`)
- **Blinded 30-slot specification**: Every model receives the exact same 30 prompts across 6 economic mechanism families (`trend_momentum`, `mean_reversion`, `volatility_regime`, `volume_liquidity`, `calendar_microstructure`, `composite_defense`), describing only an anonymous liquid 24/7 spot asset on 1-hour OHLCV bars. No asset names, prices, or calendar dates appear in the prompt.
- **Static AST allowlist**: Before execution, every generated module is parsed via `ast.parse` and restricted to `numpy`, `pandas`, and `math`. File I/O, network calls, dunder reflection (`__class__`, `__subclasses__`), and `.year` calendar-regime hardcoding are blocked.
- **Alpha-normalized AST fingerprinting**: `canonical_fingerprint()` strips comments, docstrings, and metadata, then alpha-renames local variables, function parameters, and `GRID` keys (`v0, v1, ...`, `p0, p1, ...`) so isomorphic rewrites with renamed variables hash identically.
- **Randomized prefix-invariance oracle (`check_causal`)**: Evaluates `signal()` on the full in-sample series and on 25 randomized prefixes `is_df.iloc[:m]`. Any position difference `Pm != P[:m]` flags temporal look-ahead leakage without touching out-of-sample data.

### 2. Exact Execution Accounting (`src/alpha_eval/backtest.py`)
- Long-flat binary spot positions (`pos[t] in {0.0, 1.0}`). `pos[t]` decided at bar `t` close earns simple return `r[t+1] = close[t+1] / close[t] - 1`.
- Multiplicative one-way fee applied only when positions change: `net[t] = (1 - fee * |held[t] - held[t-1]|) * (1 + held[t] * r[t]) - 1`.
- Annualized Sharpe ratios are computed strictly on net simple returns (never log returns), eliminating the `-sigma^2 / 2` volatility-drag artifact that artificially favors cash-during-high-volatility timing.

### 3. Null-Calibrated Block-Hour Permutation (`src/alpha_eval/permute.py`, `scripts/calibrate_null.py`)
Each bar from index `start` onward is decomposed into four log-relative quantities `(log(O/C_prev), log(H/O), log(L/O), log(C/O))` plus volume, then permuted strictly within `(7-day calendar block x UTC clock)` strata. This preserves exact per-week price endpoints (removing permabull drift credit), multi-week volatility regimes, and diurnal Asian/European/US trading-session volatility while destroying short-horizon directional serial correlation.

![Null calibration ECDF comparing naive shuffle vs 7d x UTC-hour block permutation](results/figures/fig2_null_calibration.png)

### 4. Four-Gate Sequential Gauntlet & Order-Independent BH FDR (`src/alpha_eval/gates.py`, `src/alpha_eval/fdr.py`)
- **Gate 1 (In-Sample + Plateau)**: Grid optimum Sharpe `>= 0.5` and median of `+/-1` grid neighbors `>= 50%` of the optimum (eliminates spiky single-point overfits).
- **Gate 2 (In-Sample Block-Hour Permutation)**: Re-optimizes the full grid across `1,000` permuted in-sample series; requires `p < 0.01`. Strategies failing Gate 1 or Gate 2 **never see OOS data**.
- **Gate 3 (Walk-Forward OOS)**: Rolls forward every 30 days using a trailing 4-year training window (`IS_END = 2022-01-01`), evaluating net OOS Sharpe at `10 bps` (primary), `80 bps` (retail stress test), post-2025 sub-window, and zero-retuning `ETHUSDT` transfer. Requires OOS Sharpe `>= 0.3`.
- **Gate 4 (Walk-Forward OOS Permutation) & Batch BH**: Keeps the in-sample prefix intact, permutes the OOS suffix (`1,000` times), and re-runs the full walk-forward optimizer on every permuted path. Every strategy that touched OOS (`M = 20`) enters the batch Benjamini-Hochberg family (Gate 3 failures enter with `p = 1.0`), ensuring the FDR threshold is strictly order-independent.

![In-sample vs walk-forward out-of-sample Sharpe deflation](results/figures/fig3_sharpe_deflation.png)

![Code/causal reliability vs gate survival and BH multiple-testing penalty](results/figures/fig4_llm_diagnostics.png)

---

## Methodological Boundary: Why `N = 1` Macro Analogies Are Non-Identifiable

Permutation falsification requires many exchangeable observations (`N ~ 10^4` hourly bars). In macro research, analysts and LLMs frequently instead fit narrative historical overlays such as mapping the `2022-11` AI equity cycle onto the `1995-08` Dot-Com Nasdaq template (`N = 1` episode).

[`vignettes/n1_analog_identifiability.py`](vignettes/n1_analog_identifiability.py) isolates this mathematical boundary using public monthly FRED `NASDAQCOM` data (49 months since `2022-11` vs. the `1995-08` template peaking at month 54):
- Under four monotone time-warp families (linear, power `k^p`, accelerating exponential, decelerating log), the 1.5x-minimum profile-RMSE band spans 10 to 19 template months (`[32m, 53m]`), and the nonlinear warps exhibit a flat post-peak RMSE plateau (`0.21–0.26`) stretching from month 55 to month 150.
- Rolling the observed prefix cutoff `K` from 24 to 48 months causes the implied distance to the historical peak to drift by 16 to 19 months (and jump backwards by 7 months between `K=30` and `K=33` under power/log warps), showing that stopping-time predictions from a single historical analog are under-identified.

![Profile-RMSE non-identifiability and rolling-cutoff drift in N=1 macro analogies](results/figures/fig5_n1_identifiability.png)

---

## Reproducing Everything Offline (No API Keys Required)

```bash
# 1. Install dependencies (Python >= 3.11)
uv sync

# 2. Run static checks, type checks, unit/power tests, and clean-room hygiene guard
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest -q

# 3. Download SHA-256 verified public Binance spot OHLCV data (2018-01 .. 2026-10)
uv run python -m alpha_eval.data BTCUSDT 1h --start 2018-01 --end 2026-10
uv run python -m alpha_eval.data ETHUSDT 1h --start 2018-01 --end 2026-10

# 4. Reproduce the full 180-strategy benchmark & figures offline from frozen corpus/
uv run python scripts/run_benchmark.py --perms 1000

# 5. Reproduce the 1,200-trial Monte Carlo null calibration
uv run python scripts/calibrate_null.py --reps 200 --perms 499

# 6. Reproduce the N=1 macro analog identifiability vignette
uv run python vignettes/n1_analog_identifiability.py
```

To evaluate a new model via any OpenAI-compatible or Ollama endpoint:

```bash
uv run python scripts/generate_corpus.py \
    --model-slug my-model \
    --model my-model-id \
    --base-url "$OPENAI_BASE_URL"
```

---

## Repository Structure

```text
llm-alpha-eval/
├── AGENTS.md                         # Engineering & statistical invariants
├── DECISIONS.md                      # Locked benchmark parameters & design decisions
├── .githooks/pre-commit              # Enforces ruff + mypy + pytest before every commit
├── src/alpha_eval/
│   ├── contract.py                   # AST security sandbox, schema check, alpha-normalized fingerprint
│   ├── data.py                       # SHA-256 verified Binance OHLCV loader & synthetic DGPs
│   ├── backtest.py                   # Exact spot turnover accounting, simple-return Sharpe, check_causal
│   ├── permute.py                    # 7d x UTC-hour OHLCV permutation & naive i.i.d. control
│   ├── gates.py                      # Four-gate sequential falsification gauntlet
│   ├── fdr.py                        # Order-independent Benjamini-Hochberg FDR
│   ├── benchmark.py                  # Batch corpus evaluator & model summary aggregator
│   ├── plots.py                      # Deterministic Matplotlib figure generator
│   └── llm/                          # Blinded 30-slot prompt suite & OpenAI/Ollama HTTP adapters
├── scripts/                          # CLI entry points (calibrate_null, generate_corpus, run_benchmark)
├── vignettes/                        # Standalone N=1 macro analog identifiability proof
├── corpus/                           # Frozen raw LLM strategies (6 models x 30 slots = 180 modules)
├── results/                          # Reproducible CSV ledgers and tracked PNG figures
└── tests/                            # Sandbox, causality, statistical power, FDR & clean-room hygiene tests
```
