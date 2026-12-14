# CHRONO-RSI

**CHRONO-RSI: Audited Point-in-Time Relational Feature Discovery via Frozen Paired-Swap Calibration**

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/chrono_rsi_kdd2027.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Overview

**CHRONO-RSI** is an audited point-in-time (PIT) relational feature compiler for multi-table temporal databases without LLM parameter fine-tuning:

1. **Typed PIT Relational Algebra & Pre-Gate 3-Way Screening** (`chrono_rsi/dsl/`): Compiles JSON ASTs over 10 core temporal relational operators (plus optional pre-registered calendar `TextSemantic` checkpoints) into vectorized DuckDB SQL with strict per-hop `fact.ts <= anchor.__cutoff_ts` predicates, deterministic tie-breaking, exposed-cohort 3-way counterfactual PIT screening (`max |Delta| <= 1e-6` abs.), and collinearity pruning (`|r| <= 0.99`).
2. **Causal Entity-Cohort Firewall, `Exact-TS` Pairing & Frozen Paired-Swap Probe** (`chrono_rsi/models/`, `chrono_rsi/engine/`): Hashes entities into disjoint cohorts before reading labels, fits two-stage Ridge + depth-3 LightGBM residualizers and 1-D adapters strictly on exposed cohorts, and forms time-stratified (`Exact-TS`), prognostic-margin-matched disjoint entity pairs over fresh cohorts to yield exact sign-flip anti-symmetry under log-odds and Huber losses.
3. **Zero-Boost Wang--Ramdas Step Calibration (`Exact-TS MatchBonf* (Full)`)** (`chrono_rsi/stats/`): Converts exact-orbit / fresh-OS sign-flip randomization $p$-values into MDL-weighted Wang--Ramdas step-calibrated e-values supporting our primary unconditional deployment policy **`Exact-TS MatchBonf* (Full)`** (3.59% rank-calibrated step-1 pair-null FWER ceiling at $M=36, \alpha=15\%$), alongside online FDR gates (`Deferred Online e-BH*`, `Uniform e-LOND*`) and anytime exact-$|D_p|$ betting.
4. **End-to-End Empirical Auditing Across 30 Databases (53 Tasks, 207.8M Rows)**: Evaluated across RelBench v1/v2 warehouses, untouched external databases (Tiers 5--7 and the SHA-256-locked 1--100 MiB V40 Census), exact Class-A compiled-SQL controls (`C1`, `C2`, `C1-Mix`), row-wise and correlated entity+calendar-day predictive-null redraws (`scripts/run_v41_correlated_nulls.py`), offline 3-cutoff/prefix physical PIT audits (`<= 1e-9` rel.), and 4-thread warm-batch serving benchmarks.

## Repository Structure

```text
CHRONO-RSI/
├── chrono_rsi/
│   ├── data/        # Temporal relational DuckDB PIT loader & walk-forward folds
│   ├── dsl/         # Typed PIT combinator ASTs, DuckDB SQL compiler & 3-way counterfactual auditor
│   ├── engine/      # Entity-cohort runner, crossed SQL-agent harness, semi-synthetic GT & LODO templates
│   ├── llm/         # Disk-cached OpenAI-compatible LLM client & JSON prompt templates
│   ├── models/      # Frozen paired-swap probe, 4-backbone evaluators & temporal HeteroGNN baseline
│   └── stats/       # Sign-flip randomization, Wang-Ramdas step calibration, online e-BH & betting gates
├── scripts/
│   ├── run_benchmark.py                    # Core RelBench benchmark, LODO, 3-seed, multi-LLM & FDR suites
│   ├── run_supplement_audits.py            # 2x2 factorial hard-null, Huber regression & scaling audits
│   ├── run_v37_exact_compiled_sql_controls.py  # Exact Class-A compiled-SQL controls (C1, C2, C3)
│   ├── run_v38_exact_sql_class_a_and_mix.py    # Post-admission C1-Mix & empirical stress test C2-Mix
│   ├── run_v41_correlated_nulls.py         # 16-DB correlated entity + calendar-day predictive-null audit
│   ├── stage_v38_tier6_prospective.py      # Prospective Tier-6 external schema staging
│   ├── stage_v39_tier7_prespec.py          # Prespecified Tier-7 external schema staging
│   ├── stage_v40_fixed_plan.py             # SHA-256-locked 1-100 MiB V40 exhaustive census staging
│   ├── aggregate_v40_all_prospective.py    # Unified 16-DB prospective aggregation & paired CIs
│   ├── draw_kdd_conceptual_figs.py         # Generates Figures 1 & 2 (paradigm comparison & architecture)
│   ├── regen_v40_figures.py                # Generates Figures 3 & 4 (FDR audits & 16-DB frontier)
│   └── test_chrono_rsi_unit.py             # Unit tests for PIT compilation, auditing & statistical gates
├── paper/
│   ├── chrono_rsi_kdd2027.pdf              # Compiled manuscript (8-page main text + 2-page refs + appendix)
│   ├── chrono_rsi_kdd2027.tex              # LaTeX source (ACM sigconf)
│   ├── tables/                             # Paper and appendix LaTeX tables
│   └── figures/                            # High-resolution vector PDF & PNG figures
├── requirements.txt
└── LICENSE
```

## Quick Start

### 1. Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure an OpenAI-Compatible LLM Endpoint

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"  # or any OpenAI-compatible endpoint
```

### 3. Run Unit & Import Tests

```bash
PYTHONPATH=. python3 scripts/test_chrono_rsi_unit.py
```

### 4. Run Audits & Benchmarks

Place downloaded RelBench v1/v2 datasets under `./data/relbench/<dataset_name>/` (or external schemas staged via `scripts/stage_v38..v40_*.py`), then run:

```bash
# Core RelBench benchmark suite
PYTHONPATH=. python3 scripts/run_benchmark.py \
  --data-root ./data/relbench \
  --out-dir ./runs/chrono_rsi \
  --cache-dir ./llm_cache \
  --suites baselines_v10,main_v10,meta_lodo_v10

# Exact Class-A compiled-SQL controls (C1, C2, C1-Mix) & C2-Mix stress test
PYTHONPATH=. python3 scripts/run_v38_exact_sql_class_a_and_mix.py

# Correlated entity + calendar-day predictive-null audit across 16 prospective DBs
PYTHONPATH=. python3 scripts/run_v41_correlated_nulls.py --worker-id 0 --num-workers 1
```

## Paper & Compilation

The compiled manuscript is included at [`paper/chrono_rsi_kdd2027.pdf`](paper/chrono_rsi_kdd2027.pdf). To recompile from LaTeX source:

```bash
cd paper
pdflatex chrono_rsi_kdd2027.tex
bibtex chrono_rsi_kdd2027
pdflatex chrono_rsi_kdd2027.tex
pdflatex chrono_rsi_kdd2027.tex
```

## License

Released under the [MIT License](LICENSE).
