#!/usr/bin/env bash
set -euo pipefail

# MI300X 192GB HBM3 + Multi-Core CPU Saturated Launcher for v9 CleanPatch
#
# Two-Stage Execution Strategy:
#   Step 1 (~20-30 min): bash experiments/v9_cleanpatch/scripts/run_cloud_v9_mi300x.sh --step1-full
#       -> Runs Stage 1 + RQ1 + CleanPatch (Full) across all 4 models x 4 benchmarks,
#          reusing exact v8 8-candidate pools and frozen external baselines!
#   Step 2 (~1-1.5 hr):  bash experiments/v9_cleanpatch/scripts/run_cloud_v9_mi300x.sh --step2-ablations
#       -> Runs all 5 component ablations + Random-Line Control on identical v9 code & pools!
#   Full One-Shot:       bash experiments/v9_cleanpatch/scripts/run_cloud_v9_mi300x.sh --all

MODE="${1:---step1-full}"
REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
EXP_DIR="$REPO_ROOT/experiments/v9_cleanpatch"
V8_RUNS_ROOT="${V8_RUNS_ROOT:-$REPO_ROOT/experiments/v8_cleanpatch/runs}"
MODELS_ROOT="${MODELS_ROOT:-/mnt/workspace/models}"
WHEELHOUSE_DIR="${WHEELHOUSE_DIR:-}"
if [[ -z "$WHEELHOUSE_DIR" ]]; then
  if [[ -d "$REPO_ROOT/.wheelhouse" ]]; then
    WHEELHOUSE_DIR="$REPO_ROOT/.wheelhouse"
  elif [[ -d "/mnt/workspace/.wheelhouse" ]]; then
    WHEELHOUSE_DIR="/mnt/workspace/.wheelhouse"
  fi
fi

# Auto-saturate MI300X 192GB HBM3 + all CPU cores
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
echo "[v9 CleanPatch] MI300X Saturated Launcher (Mode: $MODE)"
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

# 1. Restore persistent wheelhouse deps (offline, 0 network hiccups, fixes BaxBench pdfplumber!)
echo "[DEPS] Checking lightweight Python dependencies (pytest, flask, requests, pyjwt, passlib, pdfplumber, semgrep)..."
if ! python -c "import pytest, flask, requests, jwt, passlib, yaml, pdfplumber, PIL" >/dev/null 2>&1; then
  if [[ -d "$WHEELHOUSE_DIR" ]]; then
    echo "[DEPS] Installing offline from persistent $WHEELHOUSE_DIR..."
    pip install -q --no-index --find-links="$WHEELHOUSE_DIR" pytest flask requests pyjwt passlib pyyaml pdfplumber pillow semgrep bandit || true
  fi
  pip install -q --no-cache-dir pytest flask requests pyjwt passlib pyyaml pdfplumber pillow semgrep bandit || true
fi
python -c "import pdfplumber; print('[DEPS] pdfplumber OK -> all 27 BaxBench-Flask scenarios ready!')" || echo "[WARN] pdfplumber missing!"
semgrep --version 2>/dev/null || echo "[WARN] Semgrep unavailable; falling back to AST rules."

# 2. Auto-extract v8 full runs backup if v8 runs dir isn't populated yet (to reuse exact 8-cand pools & frozen baselines!)
V8_BACKUP="${V8_BACKUP:-$REPO_ROOT/v8_0_full_runs_backup.tar.gz}"
if [[ ! -d "$V8_RUNS_ROOT/qwen2.5-coder-7b" && -f "$V8_BACKUP" ]]; then
  FIRST_ENT="$(tar -tzf "$V8_BACKUP" 2>/dev/null | head -n 1 || true)"
  echo "[REUSE] Extracting read-only v8 candidate pools & frozen baselines from $V8_BACKUP (root: $FIRST_ENT)..."
  if [[ "$FIRST_ENT" == runs/* || "$FIRST_ENT" == ./runs/* ]]; then
    tar -xzf "$V8_BACKUP" -C "$REPO_ROOT/experiments/v8_cleanpatch" || true
  else
    tar -xzf "$V8_BACKUP" -C "$REPO_ROOT" || true
  fi
fi

rm -rf ~/.cache/pip /tmp/v9_* 2>/dev/null || true

declare -A MODEL_MAP=(
  ["qwen2.5-coder-7b"]="$MODELS_ROOT/Qwen2.5-Coder-7B-Instruct"
  ["deepseek-coder-6.7b"]="$MODELS_ROOT/deepseek-coder-6.7b-instruct"
  ["llama-3.1-8b"]="$MODELS_ROOT/Meta-Llama-3.1-8B-Instruct"
  ["qwen2.5-coder-3b"]="$MODELS_ROOT/Qwen2.5-Coder-3B-Instruct"
)

if [[ "$MODE" == "--step1-full" ]]; then
  STAGE="full_only"
  MODEL_LIST=("qwen2.5-coder-7b" "llama-3.1-8b" "deepseek-coder-6.7b" "qwen2.5-coder-3b")
  BENCH_LIST=("seccodeplt" "cweval" "humaneval_plus" "baxbench_flask")
elif [[ "$MODE" == "--step2-ablations" ]]; then
  STAGE="ablations"
  MODEL_LIST=("qwen2.5-coder-7b" "llama-3.1-8b" "deepseek-coder-6.7b" "qwen2.5-coder-3b")
  BENCH_LIST=("seccodeplt" "cweval" "humaneval_plus" "baxbench_flask")
elif [[ "$MODE" == "--quick-check" ]]; then
  STAGE="full_only"
  MODEL_LIST=("qwen2.5-coder-7b" "llama-3.1-8b")
  BENCH_LIST=("seccodeplt" "cweval" "humaneval_plus")
else
  STAGE="all"
  MODEL_LIST=("qwen2.5-coder-7b" "llama-3.1-8b" "deepseek-coder-6.7b" "qwen2.5-coder-3b")
  BENCH_LIST=("seccodeplt" "cweval" "humaneval_plus" "baxbench_flask")
fi

# Prevent tokenizer thread oversubscription when running 20+ sandbox workers
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn

for SHORT in "${MODEL_LIST[@]}"; do
  M_PATH="${MODEL_MAP[$SHORT]}"
  OUT_DIR="$EXP_DIR/runs/$SHORT"
  V8_MODEL_DIR="$V8_RUNS_ROOT/$SHORT"
  if [[ ! -d "$M_PATH" ]]; then
    echo "[WARN] Model weights not found at $M_PATH — skipping $SHORT."
    continue
  fi

  REUSE_ARGS=()
  if [[ -d "$V8_MODEL_DIR" ]]; then
    REUSE_ARGS=(--reuse-v8-dir "$V8_MODEL_DIR")
    echo "[REUSE] Model=$SHORT reusing frozen v8 8-cand pools & baselines from $V8_MODEL_DIR"
  fi
  EXTRA_ARGS=()
  if [[ "${RECAL_TAU:-0}" == "1" ]]; then
    EXTRA_ARGS=(--recalibrate-tau)
  fi

  echo "============================================================"
  echo "[RUN v9 CleanPatch] Model=$SHORT | Stage=$STAGE | Benchmarks=${BENCH_LIST[*]}"
  echo "============================================================"
  python "$EXP_DIR/run_v9_cleanpatch.py" \
    --model "$M_PATH" \
    --model-short "$SHORT" \
    --out-dir "$OUT_DIR" \
    "${REUSE_ARGS[@]}" \
    "${EXTRA_ARGS[@]}" \
    --benchmarks "${BENCH_LIST[@]}" \
    --stage "$STAGE" \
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

  rm -rf /tmp/v9_* 2>/dev/null || true
done

echo "=== Aggregating v9 Pooled Metrics, Exact McNemar/Holm Tests & Diagnostics ==="
python "$EXP_DIR/scripts/summarize_v9.py" \
  --runs-root "$EXP_DIR/runs" \
  --out "$EXP_DIR/runs/v9_pooled_summary.json" \
  --diag-out "$EXP_DIR/runs/v9_root_cause_diagnostics.json"

cd "$EXP_DIR"
tar -czf v9_cleanpatch_summaries.tar.gz \
  runs/*/v9_*_summary.json \
  runs/*/v9_rq1_report.json \
  runs/v9_pooled_summary.json \
  runs/v9_root_cause_diagnostics.json 2>/dev/null || true
echo "[ALL DONE] Lightweight v9 summaries packaged -> $EXP_DIR/v9_cleanpatch_summaries.tar.gz"
echo "Workspace free GB after run: $(free_gb "$REPO_ROOT") GB"
