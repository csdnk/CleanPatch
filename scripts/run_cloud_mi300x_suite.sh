#!/usr/bin/env bash
set -euo pipefail

# MI300X 192GB HBM3 + Multi-Core CPU Saturated Launcher for v10 CleanPatch Controlled Add-On Suite
#
# Resolves ALL remaining IEEE TSE review items ([C001, C002, C003, C004, C006]) in ~25-35 min total:
#   - Step A: Strict Held-Out RQ1 on official SecCodePLT-Test (164 pairs) + Independent Raw Layer
#             Selection + 0-Line Exact-Diff Localization (Top-1/Top-2/MRR vs Random & SAST) + CAA Alpha
#   - Step B: Fair `ablation_cluster_rerank8`, Strong Black-Box `baseline_codet_semgrep_k8`,
#             White-Box `caa_style_steering`, and ALL missing HumanEval+ ablations (`w/o OpenSet`, etc.)
#             (Reusing read-only v9 8-candidate pools, bundles, and all 13 frozen v9 method JSONLs!)
#   - Step C: Single-Engine Cold-Cache True End-to-End Latency Breakdown (vLLM + FlashAttention-2)
#
# Usage:
#   bash experiments/v10_cleanpatch/scripts/run_cloud_v10_mi300x.sh

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
EXP_DIR="$REPO_ROOT/experiments/v10_cleanpatch"
V9_RUNS_ROOT="${V9_RUNS_ROOT:-$REPO_ROOT/experiments/v9_cleanpatch/runs}"
MODELS_ROOT="${MODELS_ROOT:-/mnt/workspace/models}"

WHEELHOUSE_DIR="${WHEELHOUSE_DIR:-}"
if [[ -z "$WHEELHOUSE_DIR" ]]; then
  if [[ -d "$REPO_ROOT/.wheelhouse" ]]; then
    WHEELHOUSE_DIR="$REPO_ROOT/.wheelhouse"
  elif [[ -d "/mnt/workspace/.wheelhouse" ]]; then
    WHEELHOUSE_DIR="/mnt/workspace/.wheelhouse"
  fi
fi

CPU_CORES="$(nproc 2>/dev/null || echo 16)"
EVAL_WORKERS="${EVAL_WORKERS:-$(( CPU_CORES > 4 ? (CPU_CORES - 2 > 24 ? 24 : CPU_CORES - 2) : 4 ))}"
GEN_BATCH_SIZE="${GEN_BATCH_SIZE:-128}"
STATE_BATCH_SIZE="${STATE_BATCH_SIZE:-64}"
TASK_BATCH_SIZE="${TASK_BATCH_SIZE:-164}"
VLLM_GPU_UTIL="${VLLM_GPU_UTIL:-0.55}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-6144}"
DTYPE="${DTYPE:-bfloat16}"
BACKEND="${BACKEND:-auto}"

echo "============================================================"
echo "[v10 CleanPatch Add-On] MI300X Saturated Controlled Launcher"
echo "  CPU Cores=$CPU_CORES -> EVAL_WORKERS=$EVAL_WORKERS | TASK_BATCH=$TASK_BATCH_SIZE"
echo "  BACKEND=$BACKEND | VLLM_GPU_UTIL=$VLLM_GPU_UTIL | STATE_BS=$STATE_BATCH_SIZE"
echo "============================================================"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader 2>/dev/null \
  || rocm-smi --showproductname --showmeminfo vram 2>/dev/null || true

free_gb() { df -BG "$1" | awk 'NR==2 {gsub(/[^0-9]/,"",$4); print $4}'; }
FREE_WS="$(free_gb "$REPO_ROOT")"
echo "Workspace free GB: ${FREE_WS} GB"
if [[ "${FREE_WS:-0}" -lt 8 ]]; then
  echo "[ERROR] Less than 8GB free on disk!"
  exit 1
fi

# 1. Restore lightweight dependencies (offline wheelhouse first!)
echo "[DEPS] Checking lightweight Python dependencies..."
if ! python -c "import pytest, flask, requests, jwt, passlib, yaml, pdfplumber, PIL" >/dev/null 2>&1; then
  if [[ -d "$WHEELHOUSE_DIR" ]]; then
    echo "[DEPS] Installing offline from persistent $WHEELHOUSE_DIR..."
    pip install -q --no-index --find-links="$WHEELHOUSE_DIR" pytest flask requests pyjwt passlib pyyaml pdfplumber pillow semgrep || true
  fi
  pip install -q --no-cache-dir pytest flask requests pyjwt passlib pyyaml pdfplumber pillow semgrep || true
fi
python -c "import pdfplumber; print('[DEPS] pdfplumber OK -> all 27 BaxBench-Flask scenarios ready!')" || echo "[WARN] pdfplumber missing!"
semgrep --version 2>/dev/null || echo "[WARN] Semgrep unavailable; falling back to AST rules."

# 2. Auto-extract read-only v9 full runs backup if v9 runs dir isn't populated yet
V9_BACKUP="${V9_BACKUP:-$REPO_ROOT/v9_0_full_runs_backup.tar.gz}"
if [[ ! -d "$V9_RUNS_ROOT/qwen2.5-coder-7b" && -f "$V9_BACKUP" ]]; then
  FIRST_ENT="$(tar -tzf "$V9_BACKUP" 2>/dev/null | head -n 1 || true)"
  echo "[REUSE] Extracting read-only v9 pools & frozen baselines from $V9_BACKUP (root: $FIRST_ENT)..."
  if [[ "$FIRST_ENT" == runs/* || "$FIRST_ENT" == ./runs/* ]]; then
    tar -xzf "$V9_BACKUP" -C "$REPO_ROOT/experiments/v9_cleanpatch" || true
  else
    tar -xzf "$V9_BACKUP" -C "$REPO_ROOT" || true
  fi
fi

# 3. Run fast local unit tests before burning GPU minutes
echo "[TEST] Running v10 unit & regression tests..."
pytest -q "$EXP_DIR/tests/test_v10_cleanpatch.py"

rm -rf ~/.cache/pip /tmp/v10_* 2>/dev/null || true

declare -A MODEL_MAP=(
  ["qwen2.5-coder-7b"]="$MODELS_ROOT/Qwen2.5-Coder-7B-Instruct"
  ["deepseek-coder-6.7b"]="$MODELS_ROOT/deepseek-coder-6.7b-instruct"
  ["llama-3.1-8b"]="$MODELS_ROOT/Meta-Llama-3.1-8B-Instruct"
  ["qwen2.5-coder-3b"]="$MODELS_ROOT/Qwen2.5-Coder-3B-Instruct"
)

MODEL_LIST=("qwen2.5-coder-7b" "llama-3.1-8b" "deepseek-coder-6.7b" "qwen2.5-coder-3b")
BENCH_LIST=("seccodeplt" "cweval" "humaneval_plus" "baxbench_flask")

export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn

for SHORT in "${MODEL_LIST[@]}"; do
  M_PATH="${MODEL_MAP[$SHORT]}"
  OUT_DIR="$EXP_DIR/runs/$SHORT"
  V9_MODEL_DIR="$V9_RUNS_ROOT/$SHORT"
  if [[ ! -d "$M_PATH" ]]; then
    echo "[WARN] Model weights not found at $M_PATH — skipping $SHORT."
    continue
  fi
  if [[ ! -d "$V9_MODEL_DIR" ]]; then
    echo "[ERROR] Required read-only v9 runs dir missing at $V9_MODEL_DIR!"
    exit 1
  fi

  echo "============================================================"
  echo "[RUN v10 Add-On] Model=$SHORT | Reusing v9 pools: $V9_MODEL_DIR"
  echo "============================================================"
  python "$EXP_DIR/run_v10_addon.py" \
    --model "$M_PATH" \
    --model-short "$SHORT" \
    --out-dir "$OUT_DIR" \
    --reuse-v9-dir "$V9_MODEL_DIR" \
    --benchmarks "${BENCH_LIST[@]}" \
    --backend "$BACKEND" \
    --device cuda \
    --dtype "$DTYPE" \
    --vllm-gpu-util "$VLLM_GPU_UTIL" \
    --max-model-len "$MAX_MODEL_LEN" \
    --gen-batch-size "$GEN_BATCH_SIZE" \
    --state-batch-size "$STATE_BATCH_SIZE" \
    --task-batch-size "$TASK_BATCH_SIZE" \
    --eval-workers "$EVAL_WORKERS" \
    --seed 42

  rm -rf /tmp/v10_* 2>/dev/null || true
done

echo "=== Aggregating v10 16-Method Pooled Metrics, Causal Ladder, Strict RQ1 & Cold E2E Latency ==="
python "$EXP_DIR/scripts/summarize_v10.py" \
  --runs-root "$EXP_DIR/runs" \
  --out-dir "$EXP_DIR/runs"

# Save persistent backup of full v10 runs on workspace + lightweight summary tarball for download
tar -czf "$REPO_ROOT/v10_0_addon_runs_backup.tar.gz" -C "$EXP_DIR" runs 2>/dev/null || true

cd "$EXP_DIR"
tar -czf v10_addon_summaries.tar.gz \
  runs/*/v10_*_summary.json \
  runs/*/v10_rq1_strict_report.json \
  runs/*/v10_caa_meta.json \
  runs/*/v10_e2e_latency.json \
  runs/v10_pooled_summary.json \
  runs/v10_per_benchmark_pooled.json \
  runs/v10_rq1_strict_summary.json \
  runs/v10_e2e_latency_summary.json 2>/dev/null || true

echo "============================================================"
echo "[ALL DONE] v10 Controlled Add-On Suite Finished!"
ls -lh "$EXP_DIR/v10_addon_summaries.tar.gz"
sha256sum "$EXP_DIR/v10_addon_summaries.tar.gz"
echo "Workspace free GB after run: $(free_gb "$REPO_ROOT") GB"
echo "============================================================"
