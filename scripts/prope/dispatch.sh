#!/usr/bin/env bash
set -euo pipefail

mode="${1:?Usage: dispatch.sh <real|synthetic> [--dry-run] [--timeout SECONDS]}"
shift || true

dry_run=0
timeout_sec=1200
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) dry_run=1; shift ;;
    --timeout) timeout_sec="${2:?}"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

case "$mode" in
  real|synthetic) ;;
  *) echo "Unsupported mode: $mode (expected real or synthetic)" >&2; exit 2 ;;
esac

export BASE=/storage/wangdonglinLab/weizhenyu/liyifan/unifolm-wla
export REPO="$BASE"
export EXP="${EXP:?EXP environment variable must be set}"
node="$REPO/scripts/prope/node.sh"
test -x "$node"
test -f "$EXP/check.yaml"
mkdir -p "$EXP/logs"

cmd_a=(
  srun --jobid=174922 --job-name="lyf-prope-$mode-a" --nodes=3
  --ntasks-per-node=1 --gpus-per-node=8 --cpus-per-task=96
  --cpu-bind=cores --exact --kill-on-bad-exit=1
  "$node" "$mode" 0 "$EXP"
)
cmd_b=(
  srun --jobid=192265 --job-name="lyf-prope-$mode-b" --nodes=2
  --ntasks-per-node=1 --gpus-per-node=8 --cpus-per-task=96
  --cpu-bind=cores --exact --kill-on-bad-exit=1
  "$node" "$mode" 3 "$EXP"
)

if [[ "$dry_run" -eq 1 ]]; then
  echo "[DRY-RUN] mode=$mode timeout=${timeout_sec}s EXP=$EXP"
  printf '[DRY-RUN] A: '; printf '%q ' "${cmd_a[@]}"; echo "> $EXP/logs/$mode-a.log 2>&1"
  printf '[DRY-RUN] B: '; printf '%q ' "${cmd_b[@]}"; echo "> $EXP/logs/$mode-b.log 2>&1"
  exit 0
fi

# Exclusive lock on EXP dispatch
exec 8>"$EXP/dispatch.lock"
flock -n 8

# Ensure allocations are still RUNNING and no conflicting active step is running
[[ "$(squeue -h -j 174922 -o '%T|%N')" == 'RUNNING|nv-h100-[004,012-013]' ]]
[[ "$(squeue -h -j 192265 -o '%T|%N')" == 'RUNNING|nv-h100-[009,016]' ]]
active1="$(squeue --steps -h -j 174922 -o '%j' | grep -E '^(wla30-|lyf-prope-|lyf-wla-)' || true)"
active2="$(squeue --steps -h -j 192265 -o '%j' | grep -E '^(wla30-|lyf-prope-|lyf-wla-)' || true)"
if [[ -n "$active1" || -n "$active2" ]]; then
  echo "ERROR: conflicting active steps present: j174922=[$active1] j192265=[$active2]" >&2
  exit 1
fi

pa=""
pb=""
cancel_only_this_mode() {
  local s1 s2
  s1="$(squeue --steps -h -j 174922 -o '%i %j' | awk -v n="lyf-prope-$mode-a" '$2==n {print $1}')"
  s2="$(squeue --steps -h -j 192265 -o '%i %j' | awk -v n="lyf-prope-$mode-b" '$2==n {print $1}')"
  if [[ -n "$s1" ]]; then scancel --signal=TERM $s1 2>/dev/null || true; fi
  if [[ -n "$s2" ]]; then scancel --signal=TERM $s2 2>/dev/null || true; fi
  [[ -n "$pa" ]] && kill "$pa" 2>/dev/null || true
  [[ -n "$pb" ]] && kill "$pb" 2>/dev/null || true
}
trap cancel_only_this_mode INT TERM

echo "[$(date -Is)] Dispatching PRoPE $mode across 174922 (3n) + 192265 (2n), timeout=${timeout_sec}s"
"${cmd_a[@]}" >"$EXP/logs/$mode-a.log" 2>&1 </dev/null &
pa=$!
"${cmd_b[@]}" >"$EXP/logs/$mode-b.log" 2>&1 </dev/null &
pb=$!
echo "$pa $pb" > "$EXP/logs/$mode.pids"

start_ts="$(date +%s)"
timed_out=0
while kill -0 "$pa" 2>/dev/null && kill -0 "$pb" 2>/dev/null; do
  now="$(date +%s)"
  if (( now - start_ts >= timeout_sec )); then
    echo "[$(date -Is)] ERROR: PRoPE $mode timed out after ${timeout_sec}s" >&2
    timed_out=1
    cancel_only_this_mode
    break
  fi
  sleep 2
done

# Collect BOTH exit codes independently; if one fails early, cancel the sibling verification step.
rc_a=0
rc_b=0
if ! kill -0 "$pa" 2>/dev/null; then
  wait "$pa" || rc_a=$?
  if [[ "$rc_a" -ne 0 ]]; then
    echo "[$(date -Is)] Group A (174922) exited with rc=$rc_a; cancelling sibling step B" >&2
    s2="$(squeue --steps -h -j 192265 -o '%i %j' | awk -v n="lyf-prope-$mode-b" '$2==n {print $1}')"
    [[ -n "$s2" ]] && scancel --signal=TERM $s2 2>/dev/null || true
    kill "$pb" 2>/dev/null || true
  fi
  wait "$pb" || rc_b=$?
else
  wait "$pb" || rc_b=$?
  if [[ "$rc_b" -ne 0 ]]; then
    echo "[$(date -Is)] Group B (192265) exited with rc=$rc_b; cancelling sibling step A" >&2
    s1="$(squeue --steps -h -j 174922 -o '%i %j' | awk -v n="lyf-prope-$mode-a" '$2==n {print $1}')"
    [[ -n "$s1" ]] && scancel --signal=TERM $s1 2>/dev/null || true
    kill "$pa" 2>/dev/null || true
  fi
  wait "$pa" || rc_a=$?
fi

echo "[$(date -Is)] PRoPE $mode finished: rc_a=$rc_a rc_b=$rc_b timed_out=$timed_out"
if [[ "$timed_out" -ne 0 ]]; then
  exit 124
fi
if [[ "$rc_a" -ne 0 ]]; then
  exit "$rc_a"
fi
if [[ "$rc_b" -ne 0 ]]; then
  exit "$rc_b"
fi
exit 0
