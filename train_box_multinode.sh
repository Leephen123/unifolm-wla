#!/usr/bin/env bash
# Slurm allocates nodes; srun starts one torchrun agent per node.
# Each agent starts eight GPU workers (Accelerate + DeepSpeed ZeRO-2).
#SBATCH --job-name=zoubinghong-wla
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --gpus-per-task=8
#SBATCH --partition=wangdonglinlab-h100
#SBATCH --account=wangdonglin
#SBATCH --qos=normal
#SBATCH --time=72:00:00

set -euo pipefail

PROJECT_ROOT=/storage/wangdonglinLab/weizhenyu/zbh/unifolm-wla
CONFIG_PATH=unifolm_wla/config/training/fold_shorts_base_mpds.yaml
TRAIN_ARGS=()
SBATCH_ARGS=()

usage() {
  echo 'Usage: bash train_box_multinode.sh [--config PATH] [--batch-size N] [--output PATH] [--resume CHECKPOINT] [--smoke-steps N] [Slurm options]'
  echo 'Defaults: 2 nodes, 8 GPUs/node, MPDS config; batch/output from config.'
  echo 'Slurm options: --nodes=2 --nodelist=nv-h100-010,nv-h100-011, etc.'
}

while (($#)); do
  case "$1" in
    --help|-h) usage; exit 0 ;;
    --config) CONFIG_PATH="${2:?--config requires a path}"; shift 2 ;;
    --config=*) CONFIG_PATH="${1#*=}"; shift ;;
    --batch-size|--output|--resume|--smoke-steps)
      TRAIN_ARGS+=("$1" "${2:?$1 requires a value}"); shift 2 ;;
    --batch-size=*|--output=*|--resume=*|--smoke-steps=*)
      TRAIN_ARGS+=("$1"); shift ;;
    --validate-smoke|--disable-checkpointing|--profile)
      TRAIN_ARGS+=("$1"); shift ;;
    *) SBATCH_ARGS+=("$1"); shift ;;
  esac
done

cd "$PROJECT_ROOT"
if [[ "$CONFIG_PATH" != /* ]]; then CONFIG_PATH="$PROJECT_ROOT/$CONFIG_PATH"; fi
[[ -f "$CONFIG_PATH" ]] || { echo "Config does not exist: $CONFIG_PATH" >&2; exit 1; }
PYTHON_BIN="$PROJECT_ROOT/.venv/bin/python"
[[ -x "$PYTHON_BIN" ]] || { echo "Python does not exist: $PYTHON_BIN" >&2; exit 1; }

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  mkdir -p "$PROJECT_ROOT/logs"
  timestamp=$(date +%Y%m%d_%H%M%S)
  exec sbatch --output="$PROJECT_ROOT/logs/slurm-wla-${timestamp}-%j.out" \
    --error="$PROJECT_ROOT/logs/slurm-wla-${timestamp}-%j.err" \
    "${SBATCH_ARGS[@]}" "$PROJECT_ROOT/train_box_multinode.sh" \
    --config "$CONFIG_PATH" "${TRAIN_ARGS[@]}"
fi

if ((${#SBATCH_ARGS[@]})); then
  echo 'Slurm options must be supplied when submitting, not inside an existing allocation.' >&2
  exit 1
fi

export PROJECT_ROOT PYTHON_BIN CONFIG_PATH
export PATH="$PROJECT_ROOT/.venv/bin:$PATH"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCHINDUCTOR_COMPILE_THREADS=1
export WANDB_MODE="${WANDB_MODE:-offline}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_NVLS_ENABLE=0
export LD_LIBRARY_PATH="/storage/wangdonglinLab/weizhenyu/miniconda3/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
hosts=$(scontrol show hostnames "${SLURM_JOB_NODELIST:?Missing Slurm node list}")
export MASTER_ADDR="${hosts%%$'\n'*}"
export MASTER_PORT="${MASTER_PORT:-29791}"
export NNODES="${SLURM_NNODES:?Missing Slurm node count}"

echo "nodes=$hosts"
echo "nnodes=$NNODES GPUs_per_node=8 master=$MASTER_ADDR:$MASTER_PORT"
echo "config=$CONFIG_PATH wandb_mode=$WANDB_MODE"

srun --ntasks="$NNODES" --ntasks-per-node=1 --gpus-per-task=8 --kill-on-bad-exit=1 \
  bash -c '
    set -euo pipefail
    ulimit -n 65536
    cd "$PROJECT_ROOT"
    persistent_cache="$PROJECT_ROOT/logs/compile_cache/$(hostname -s)"
    cache_root=$(mktemp -d "/tmp/wla-compile-${SLURM_JOB_ID}-${SLURM_PROCID}-XXXXXX")
    export TRITON_CACHE_DIR="$cache_root/triton"
    export TORCHINDUCTOR_CACHE_DIR="$cache_root/inductor"
    export TORCH_EXTENSIONS_DIR="$cache_root/torch_extensions"
    cache_filters=(--exclude="tmp.pid_*" --exclude=".nfs*" --exclude="lock" --exclude="locks/")
    for kind in triton inductor torch_extensions; do
      mkdir -p "$persistent_cache/$kind" "$cache_root/$kind"
      rsync -a "${cache_filters[@]}" "$persistent_cache/$kind/" "$cache_root/$kind/"
    done
    "$PYTHON_BIN" "$PROJECT_ROOT/scripts/relocate_triton_cache.py" "$TRITON_CACHE_DIR"
    save_cache() {
      status=$?
      trap - EXIT
      sync_status=0
      for kind in triton inductor torch_extensions; do
        rsync -a "${cache_filters[@]}" "$cache_root/$kind/" "$persistent_cache/$kind/" || sync_status=$?
      done
      echo "compile caches saved: $persistent_cache (sync status=$sync_status)"
      if ((status == 0)); then status=$sync_status; fi
      exit "$status"
    }
    trap save_cache EXIT
    echo "compile caches: triton=$TRITON_CACHE_DIR inductor=$TORCHINDUCTOR_CACHE_DIR extensions=$TORCH_EXTENSIONS_DIR"
    "$PYTHON_BIN" -m torch.distributed.run \
      --nnodes "$NNODES" --nproc-per-node 8 --node-rank "$SLURM_PROCID" \
      --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" \
      -m examples.unifolm_wla.train_full_pipeline --config "$CONFIG_PATH" "$@" &
    train_pid=$!
    stop_training() {
      trap - TERM INT
      if kill -0 "$train_pid" 2>/dev/null; then kill -TERM "$train_pid"; fi
      set +e
      wait "$train_pid"
      exit "$1"
    }
    trap "stop_training 143" TERM
    trap "stop_training 130" INT
    wait "$train_pid"
  ' bash "${TRAIN_ARGS[@]}"
