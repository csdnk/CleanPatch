# CleanPatch: Shortcut-Erased Selection and Verified Repair for Secure Code Generation

Official replication package and implementation for **CleanPatch**, a training-free, oracle-free closed-loop framework that unites SVD-based orthogonal shortcut erasure, execution-consensus candidate selection, and fail-closed verified repair over frozen code LLMs.

## Overview

![CleanPatch Three-Stage Architecture](assets/architecture.png)

CleanPatch operates in three stages without modifying base model weights or relying on LLM-synthesized expected test outputs:

1. **Stage 1 — Offline Shortcut Erasure & Risk Calibration (`ast_purifier.py`)**: Constructs semantics-preserving AST rewrites (`strip_comments`, `strip_docstrings`, `rename_vars`, `control_flow_equiv`) and an `overdefensive_stub` variant on labeled vulnerable–fixed function pairs, applies SVD to the induced hidden-state shifts to extract a low-rank orthogonal projection matrix ($P_\perp = I_d - U U^\top$, $r \le 32$), and calibrates statement-level vulnerability prototypes alongside single-statement open-set abstention ($\tau_{\mathrm{ood}}$) and repair trigger ($\tau_{\mathrm{trig}}$) thresholds.
2. **Stage 2 — Online Execution-Consensus Selection & Early Exit (`cleanpatch_engine.py`, `diff_regression.py`)**: Filters initial candidates via behavioral consensus on normal inputs alone, ranks survivors using shortcut-erased risk and offline static analysis (`sast_tools.py`), and exits early on benign or low-risk code using the calibrated open-set abstention threshold.
3. **Stage 3 — Localized Repair & Three-Gate Verification (`cleanpatch_engine.py`, `diff_regression.py`)**: For flagged programs, generates localized edits and accepts a patch only when structural compatibility (Gate 1), fail-closed differential testing against the selected program or Flask route checks (Gate 2), and risk-reduction reassessment (Gate 3) all pass—reverting losslessly otherwise.

Under the same eight-completion budget, CleanPatch supports two unified operating regimes:
- **CleanPatch-Repair (Full)**: Default $4+4$ early-exit verified repair loop.
- **CleanPatch-Select (Rerank-8)**: Zero-repair consensus-and-risk selection over all eight upfront candidates.

## Key Results (4 Open-Weight LLMs × 5 Public Benchmarks)

Evaluated across `Qwen2.5-Coder-7B-Instruct`, `DeepSeek-Coder-6.7B-Instruct`, `Meta-Llama-3.1-8B-Instruct`, and `Qwen2.5-Coder-3B-Instruct` on `SeCodePLT` (655 calibration pairs; 164 held-out test tasks), `CWEval-Python` (25 tasks), `BaxBench-Flask` (27 backends), `HumanEval+` (164 benign tasks), and `PrimeVul-Paired` (406 C/C++ CVE pairs):

| Metric | Key Finding |
| :--- | :--- |
| **Held-Out Rewritten AUROC (RQ1)** | **72.22%** (+5.94 pp over independent raw probes; **+15.60 pp** at matched deep layers) |
| **Strict 0-Line Localization, Len ≥ 5 (RQ1)** | **67.19% Top-2** (+7.29 pp over raw probes, +18.09 pp over exact random, +35.94 pp over SAST) |
| **Pooled Dynamic `Func&Sec@1`, N=864 (RQ2)** | **10.88%** (**+46.8%** rel. over greedy `7.41%`, **+32.4%** over sec. prompting `8.22%`, **+56.8%** over Self-Refine `6.94%`, all Holm-significant) |
| **Functional Regressions (RQ3)** | Reduced by **85.7%** via Gate 2 differential testing (**7.95% → 1.14%**) |
| **Benign `HumanEval+` Pass@1, N=656 (RQ2/RQ5)** | **73.48%** (**+2.60 pp** over greedy `70.88%`, **+11.89 pp** over adapted SCoDE `61.59%`, **99.2%** early exit, **15%** lower latency vs. equal-budget consensus) |
| **Dual Operating Regimes (RQ4)** | `CleanPatch-Repair` and `CleanPatch-Select` both reach **94/864** joint passes with **14 unique wins each** |

All aggregated per-model and pooled results are archived under [`results/`](results/).

## Repository Structure

```text
CleanPatch/
├── src/
│   ├── v10_cleanpatch/           # Unified CleanPatch core library (Stages 1–3, strict RQ1, dual regimes, CAA-style, CodeT+Semgrep, E2E latency)
│   └── v9_cleanpatch/            # Full-pool & baseline evaluation library (Stage 1–3 + SCoDE/PromSec/Self-Refine baselines)
├── runners/
│   ├── run_full_pipeline.py      # End-to-end calibration, baseline & CleanPatch runner
│   └── run_supplementary_suite.py# Strict held-out RQ1, dual regimes, ablations & cold-cache E2E latency runner
├── scripts/
│   ├── summarize_results.py      # 16-method pooled statistical aggregator (exact McNemar + Holm–Bonferroni)
│   ├── plot_figures.py           # Reproduces paper quantitative figures directly from results/*.json
│   ├── run_cloud_mi300x_full.sh  # GPU cluster launcher (full pipeline)
│   └── run_cloud_mi300x_suite.sh # GPU cluster launcher (controlled supplementary suite)
├── tests/
│   ├── test_cleanpatch_core.py   # Core unit & regression tests
│   └── test_cleanpatch_suite.py  # Strict localization, consensus guard, CAA hook & aggregator tests
├── results/                      # Frozen 4-model aggregated JSON summaries (Tables II–VII)
├── assets/                       # Paper architecture overview diagram
├── requirements.txt
└── LICENSE
```

## Quick Start

### 1. Environment Setup
```bash
pip install -r requirements.txt
```

### 2. Run Unit & Regression Tests (CPU)
```bash
PYTHONPATH=src pytest -q tests/
```

### 3. Re-generate Paper Quantitative Figures from Archived Results
```bash
python scripts/plot_figures.py
```

### 4. Full GPU Reproduction
Download the four open-weight instruction-tuned backbones (`Qwen2.5-Coder-7B-Instruct`, `DeepSeek-Coder-6.7B-Instruct`, `Meta-Llama-3.1-8B-Instruct`, `Qwen2.5-Coder-3B-Instruct`) and public benchmarks (`SeCodePLT`, `CWEval`, `BaxBench`, `HumanEval+`, `PrimeVul-Paired`), then launch:
```bash
bash scripts/run_cloud_mi300x_full.sh
bash scripts/run_cloud_mi300x_suite.sh
```

## License

This project is released under the [MIT License](LICENSE).
