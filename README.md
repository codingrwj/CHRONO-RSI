# CHRONO-RSI

**CHRONO-RSI: Martingale-Gated Recursive Self-Improvement for Leakage-Free Relational Feature Discovery under Temporal Drift**

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/chrono_rsi_kdd2027.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Overview

**CHRONO-RSI** is an LLM-driven, compiler-backed framework for automated temporal feature discovery on multi-table relational databases without LLM fine-tuning:

1. **Typed Point-in-Time (PIT) Relational Algebra & 3-Way Structural Auditing** (`chrono_rsi/dsl/`): Compiles structured JSON ASTs over a compact temporal grammar into vectorized DuckDB SQL with strict per-hop `fact.ts <= anchor.__cutoff_ts` predicates, pre-registered calendar `TextSemantic` checkpoints, and exposed-cohort 3-way structural counterfactual PIT auditing.
2. **Causal Entity-Cohort Firewall & Orthogonalized Margin-Matched Paired-Swap Probe** (`chrono_rsi/models/`, `chrono_rsi/engine/`): Hashes entities into disjoint cohorts prior to label access, residualizes candidates via two-stage Ridge + depth-3 LightGBM orthogonalization on exposed cohorts, and evaluates swap-invariant paired loss differences over same-fold, prognostic-margin-matched entity pairs.
3. **Exact Step-Calibrated Online e-BH & Anytime Betting** (`chrono_rsi/stats/`): Converts finite-sample sign-flip randomization $p$-values into MDL-weighted Wang--Ramdas step-calibrated e-values paired with deferred-pool online e-BH (plus an anytime-valid exact-$|D_p|$ betting variant) for online adaptive FDR control.
4. **Scalar Recursive Feedback & Cross-Database LODO Template Transfer** (`chrono_rsi/engine/meta_library.py`): Combines causal scalar walk-forward feedback with cross-database operator distillation to warm-start unseen relational schemas at Round 0.5 (0 LLM calls).

## Repository Structure

```text
CHRONO-RSI/
├── chrono_rsi/
│   ├── data/        # RelBench v1/v2 DuckDB PIT loader & walk-forward folds
│   ├── dsl/         # Typed PIT combinator ASTs, DuckDB SQL compiler & 3-way counterfactual auditor
│   ├── engine/      # Entity-cohort runner, semi-synthetic GT benchmark & LODO meta-operator library
│   ├── llm/         # Disk-cached OpenAI-compatible LLM client & JSON prompt templates
│   ├── models/      # Frozen-base paired-swap probe, 4-backbone evaluators & temporal HeteroGNN baseline
│   └── stats/       # Sign-flip randomization, Wang-Ramdas calibrated e-BH & exact-|D_p| betting gates
├── scripts/
│   ├── run_benchmark.py          # Full 16-task benchmark, LODO, 3-seed, multi-LLM & FDR audit suite
│   ├── run_supplement_audits.py  # 2x2 factorial hard-null, 7-regression Huber & fixed-workload scaling audits
│   ├── run_chrono_rsi_bench.py   # Single-task CLI runner
│   ├── aggregate_results.py      # Reproduces all paper tables, figures, and summary JSON
│   ├── draw_conceptual_figs.py   # Generates architecture and motivation diagrams
│   └── test_chrono_rsi_unit.py   # Unit tests for PIT compilation, auditing, and statistical gates
├── reports/
│   └── summary_metrics.json      # Aggregated metrics across all 16 RelBench v1/v2 tasks
├── paper/
│   ├── chrono_rsi_kdd2027.pdf    # Compiled 22-page paper (8-page main text + references + appendix)
│   ├── chrono_rsi_kdd2027.tex    # LaTeX source (ACM sigconf)
│   ├── tables/                   # Auto-generated LaTeX tables
│   └── figures/                  # Vector PDF & PNG figures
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

### 3. Run Unit Tests

```bash
PYTHONPATH=. python3 scripts/test_chrono_rsi_unit.py
```

### 4. Run Benchmark Suites on RelBench v1/v2

Place downloaded RelBench v1/v2 datasets under `./data/relbench/<dataset_name>/` (e.g., `rel-f1`, `rel-event`, `rel-trial`, `rel-hm`, `rel-arxiv`, `rel-stack`), then run:

```bash
# Full unified benchmark suite (baselines, main, LODO, 3-seed, multi-LLM, FDR audits)
PYTHONPATH=. python3 scripts/run_benchmark.py   --data-root ./data/relbench   --out-dir ./runs/kdd2027_v10   --cache-dir ./llm_cache   --suites baselines_v10,main_v10,meta_lodo_v10

# Zero-LLM statistical safety audits (All-Null, Hard Conditional-Null, Semi-Synthetic GT)
PYTHONPATH=. python3 scripts/run_benchmark.py   --data-root ./data/relbench   --out-dir ./runs/kdd2027_v10   --suites all_null_80trials_v10,hard_null_40trials_v10,semisynth_gt_v10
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
