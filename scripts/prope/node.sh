#!/usr/bin/env bash
set -euo pipefail

mode="${1:?Usage: node.sh <real|synthetic> <rank_offset> <exp_dir>}"
rank_offset="${2:?}"
export EXP="${3:?}"

export BASE=/storage/wangdonglinLab/weizhenyu/liyifan/unifolm-wla
export REPO="$BASE"
export DATA="$BASE/dataset/prepared/fold_jeans_short_long_mpds_20261209"
export STAGE="$BASE/runs/.wla-fast-history.VVEAqi"

source "$STAGE/env.sh"
cd "$REPO"
export PYTHONPATH="$REPO"
export WLA_MPDS_PREPARED_ROOT="$DATA"
export WANDB_MODE=offline
export NCCL_IB_HCA="=mlx5_1,mlx5_5,mlx5_7,mlx5_10"
export NCCL_MAX_NCHANNELS=16
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

node_rank=$((SLURM_PROCID + rank_offset))
master_addr="192.168.181.4"

case "$mode" in
  real)
    port=29881
    args=(
      -m examples.unifolm_wla.train_full_pipeline
      --config "$EXP/check.yaml"
      --output "$EXP/real"
      --smoke-steps 3
    )
    ;;
  synthetic)
    port=29882
    args=(
      -m scripts.verify_prope_views
      --config "$EXP/check.yaml"
      --output "$EXP/synthetic"
    )
    ;;
  *)
    echo "Unsupported mode: $mode" >&2
    exit 2
    ;;
esac

printf '[%s] Launching PRoPE %s on job %s.%s host %s node_rank=%d/5 master=%s:%s\n' \
  "$(date -Is)" "$mode" "${SLURM_JOB_ID:-local}" "${SLURM_STEP_ID:-0}" "$(hostname)" "$node_rank" "$master_addr" "$port"

exec "$venv/bin/python" -m torch.distributed.run \
  --nnodes 5 --nproc-per-node 8 \
  --node-rank "$node_rank" \
  --master-addr "$master_addr" \
  --master-port "$port" \
  "${args[@]}"
