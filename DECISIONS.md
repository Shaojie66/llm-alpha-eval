# Project Decisions

Project-level design decisions for `llm-alpha-eval`.

## Active Decisions

- 2026-11-27 | Repository and package naming: keep repository name `llm-alpha-eval` with Python package `alpha_eval`, framed as a falsification benchmark for LLM-generated trading hypotheses under causal, permutation, and FDR controls.
- 2026-11-27 | Include an isolated methodological vignette `vignettes/n1_analog_identifiability.py` demonstrating scale-warp non-identifiability and rolling-cutoff drift in `N = 1` macro historical analogies, kept strictly separate from the core `src/alpha_eval/` package.
- 2026-11-27 | Market scope and transaction cost regime: primary benchmark on `BTCUSDT 1h` (`2018-01` through `2026-10`, `IS_END = 2022-01-01`) with zero-retuning cross-asset transfer check on `ETHUSDT 1h`; primary one-way fee `10 bps` (`0.001`) plus secondary `80 bps` (`0.008`) retail high-friction stress test.
- 2026-11-27 | Model benchmark matrix: 6 models x 30 stratified economic-mechanism prompts (`N = 180` hypotheses total), covering 3 frontier cloud families (`gemini-4-carbon`, `gpt-6.2-sol`, `claude-sonnet-5-5`), 1 fast cloud tier (`gemini-3.8-flash`), and 2 open-weight local models (`gemma4:26b`, `qwen3:8b`). Raw generations are frozen in `corpus/` for offline reproducibility.

## Ruled Out

- 2026-11-27 | Do not include any personal portfolio ledgers, currency-specific retail tax wrappers, or live web-scraping stock baskets in this repository.
- 2026-11-27 | Do not create or push to a public GitHub remote until local implementation, experiments, and verification are complete and explicitly approved.
