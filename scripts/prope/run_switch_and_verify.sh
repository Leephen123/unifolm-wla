#!/usr/bin/env bash
set -euo pipefail

export BASE=/storage/wangdonglinLab/weizhenyu/liyifan/unifolm-wla
export REPO="$BASE"
export OLD="$BASE/runs/wla_fold_jeans_short_long_mpds_image_history_30s_0p5s_refaug50_fp8_5n40g_bs11"
export STAGE="$BASE/runs/.wla-fast-history.VVEAqi"
export JOBDIR="$STAGE/nohil-5node-work"
export EXP="${EXP:-/storage/wangdonglinLab/weizhenyu/liyifan/unifolm-wla/runs/prope-check-20261214-172802}"
export PY=/storage/wangdonglinLab/weizhenyu/kuimouyu/research/unifoLM-WLA/.venv/bin/python

mkdir -p "$EXP"/{logs,reports}
exec 7>"$EXP/controller-v3.lock"
flock -n 7

stopped_original=0
resumed_original=0
real_status="NOT_RUN"
synthetic_status="NOT_RUN"
failure_reason=""

log() {
  printf '[%s] %s\n' "$(date -Is)" "$*"
}

verify_and_record_latest_ckpt() {
  CKPT=$("$PY" - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ["OLD"]) / "checkpoints"
p = max((d for d in root.iterdir() if d.name.isdigit() and (d / "COMPLETE").is_file()),
        key=lambda d: int(d.name))
progress = json.loads((p / "progress.json").read_text())
assert int(p.name) == progress["step"] < 40000, progress
assert all(k in progress for k in ("epoch", "batches_in_epoch"))
assert all((p / x).stat().st_size > 0 for x in ("model.safetensors", "custom_checkpoint_0.pkl", "latest"))
shards = list((p / "pytorch_model").glob("*zero_pp_rank_*_optim_states.pt"))
assert len(shards) == 40 and all(f.stat().st_size > 0 for f in shards), f"optim shards={len(shards)}"
assert all((p / f"random_states_{r}.pkl").stat().st_size > 0 for r in range(40))
mstates = list((p / "pytorch_model").glob("*model_states.pt"))
assert len(mstates) >= 1 and all(f.stat().st_size > 0 for f in mstates)
print(p)
PY
  )
  export CKPT
  printf '%s\n' "$CKPT" > "$EXP/resume-path"
  log "Verified latest complete checkpoint: $CKPT ($(cat "$CKPT/progress.json"))"
}

resume_original() {
  if [[ "$stopped_original" -eq 0 || "$resumed_original" -eq 1 ]]; then
    return 0
  fi
  set +e
  log "=== ENTERING IDEMPOTENT RESUME SEQUENCE ==="

  # Cancel any lingering verification steps ONLY (never allocations, never wla30 steps)
  for jid in 174922 192265; do
    rem="$(squeue --steps -h -j "$jid" -o '%i %j' | awk '$2 ~ /^lyf-prope-/ {print $1}')"
    if [[ -n "$rem" ]]; then
      log "Cleaning leftover verification steps on $jid: $rem"
      scancel --signal=TERM $rem 2>/dev/null || true
    fi
  done

  # Wait up to 60s for any lyf-prope-* steps to finish exiting
  for _ in $(seq 1 30); do
    left="$(squeue --steps -h -j 174922,192265 -o '%j' | grep -E '^lyf-prope-' || true)"
    [[ -z "$left" ]] && break
    sleep 2
  done

  # Idempotency check: do not double-start if original training is already active
  already="$(squeue --steps -h -j 174922,192265 -o '%j' | grep -E '^wla30-' || true)"
  if [[ -n "$already" ]]; then
    log "Original training steps already active ($already); skipping duplicate launch."
    resumed_original=1
    return 0
  fi

  sha256sum -c "$EXP/original.sha256" || log "WARNING: original.sha256 check failed!"
  export CKPT="$(cat "$EXP/resume-path")"
  if [[ ! -f "$CKPT/COMPLETE" ]]; then
    log "ERROR: $CKPT/COMPLETE missing!"
    return 1
  fi
  bash -n "$EXP/launch-resume.sh"

  log "Launching persistent original training resume from $CKPT"
  nohup bash "$EXP/launch-resume.sh" start 7>&- \
    > "$EXP/logs/resume-controller.log" 2>&1 </dev/null &
  rpid=$!
  echo "$rpid" > "$EXP/resume-controller.pid"
  log "Started resume launcher PID=$rpid"

  # Wait up to 30s for both wla30-nohil-5n-a and b steps to appear
  for _ in $(seq 1 15); do
    sa="$(squeue --steps -h -j 174922 -o '%i %j' | awk '$2=="wla30-nohil-5n-a" {print $1}')"
    sb="$(squeue --steps -h -j 192265 -o '%i %j' | awk '$2=="wla30-nohil-5n-b" {print $1}')"
    if [[ -n "$sa" && -n "$sb" ]]; then
      log "Confirmed resumed steps RUNNING: A=$sa B=$sb"
      resumed_original=1
      break
    fi
    sleep 2
  done
  if [[ "$resumed_original" -eq 0 ]]; then
    log "WARNING: resumed steps did not both appear within 30s; check $EXP/logs/resume-controller.log"
    cat "$EXP/logs/resume-controller.log" || true
  fi
  set -e
}

on_exit() {
  rc=$?
  if [[ "$stopped_original" -eq 1 && "$resumed_original" -eq 0 ]]; then
    resume_original || true
  fi
  "$PY" - "$EXP/reports/controller-summary.json" "$real_status" "$synthetic_status" "$failure_reason" "$resumed_original" <<'PY' || true
import json, sys, datetime
from pathlib import Path
out, rs, ss, fr, res = sys.argv[1:6]
Path(out).write_text(json.dumps({
    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "real_status": rs,
    "synthetic_status": ss,
    "failure_reason": fr,
    "resumed_original": bool(int(res)),
}, indent=2) + "\n")
PY
  log "Controller exiting with rc=$rc (real=$real_status synthetic=$synthetic_status resumed=$resumed_original)"
}
trap on_exit EXIT

# ---------------------------------------------------------------------------
# Step A: Wait cleanly for step 32000 boundary if imminent
# ---------------------------------------------------------------------------
cur_step="$("$PY" -c 'import json; from pathlib import Path; lines=Path("'"$OLD"'/metrics.jsonl").read_text().strip().splitlines(); print(json.loads(lines[-1])["step"])')"
log "Current original training metrics step=$cur_step"
if (( cur_step >= 31950 && cur_step < 32010 )); then
  target_ckpt=32000
  log "Near 250-step boundary $target_ckpt; waiting up to 240s for checkpoints/$target_ckpt/COMPLETE and validation-optimized/$target_ckpt/READY..."
  for _ in $(seq 1 120); do
    if [[ -f "$OLD/checkpoints/$target_ckpt/COMPLETE" && -f "$OLD/validation-optimized/$target_ckpt/READY" ]]; then
      log "Checkpoint $target_ckpt COMPLETE and validation READY!"
      break
    fi
    sleep 2
  done
fi

# ---------------------------------------------------------------------------
# Step B: Re-verify live step IDs, user, allocations, and latest checkpoint
# ---------------------------------------------------------------------------
[[ "$(squeue -h -j 174922 -o '%T|%N')" == 'RUNNING|nv-h100-[004,012-013]' ]]
[[ "$(squeue -h -j 192265 -o '%T|%N')" == 'RUNNING|nv-h100-[009,016]' ]]

step_a="$(squeue --steps -h -j 174922 -o '%i %j %u' | awk '$2=="wla30-nohil-5n-a" && $3=="weizhenyu" {print $1}')"
step_b="$(squeue --steps -h -j 192265 -o '%i %j %u' | awk '$2=="wla30-nohil-5n-b" && $3=="weizhenyu" {print $1}')"
if [[ -z "$step_a" || -z "$step_b" ]]; then
  log "ERROR: Expected active steps wla30-nohil-5n-a/b not found (A='$step_a' B='$step_b'). Aborting."
  exit 1
fi
log "Verified live original steps: A=$step_a B=$step_b"
scontrol show step "$step_a" | head -n 4
scontrol show step "$step_b" | head -n 4

verify_and_record_latest_ckpt

# Record exact pre-stop metrics offset and last record
"$PY" - <<'PY'
import json, os
from pathlib import Path
old = Path(os.environ["OLD"])
exp = Path(os.environ["EXP"])
mpath = old / "metrics.jsonl"
raw = mpath.read_bytes()
lines = raw.decode("utf-8").strip().splitlines()
last = json.loads(lines[-1])
ckpt = Path((exp / "resume-path").read_text().strip())
prog = json.loads((ckpt / "progress.json").read_text())
info = {
    "metrics_path": str(mpath),
    "pre_stop_bytes": len(raw),
    "pre_stop_lines": len(lines),
    "pre_stop_last_step": last["step"],
    "pre_stop_last_time_utc": last["time_utc"],
    "resume_ckpt": str(ckpt),
    "resume_ckpt_step": prog["step"],
    "steps_to_replay": last["step"] - prog["step"],
}
(exp / "reports/pre-stop-metrics.json").write_text(json.dumps(info, indent=2) + "\n")
print("Pre-stop metrics snapshot:", json.dumps(info))
PY

# ---------------------------------------------------------------------------
# Step C: Stop ONLY the two verified training steps (never allocations!)
# ---------------------------------------------------------------------------
log "Stopping ONLY steps $step_a and $step_b with TERM..."
scancel --signal=TERM "$step_a" "$step_b"
stopped_original=1

log "Waiting for original steps to exit and launch.lock to release..."
for _ in $(seq 1 60); do
  s_left="$(squeue --steps -h -j 174922,192265 -o '%i' | grep -E "^(${step_a}|${step_b})$" || true)"
  if [[ -z "$s_left" ]]; then
    if flock -n "$OLD/launch.lock" -c true 2>/dev/null; then
      log "Both original steps exited and $OLD/launch.lock is free."
      break
    fi
  fi
  sleep 2
done

# Confirm allocations are still RUNNING
[[ "$(squeue -h -j 174922 -o '%T|%N')" == 'RUNNING|nv-h100-[004,012-013]' ]]
[[ "$(squeue -h -j 192265 -o '%T|%N')" == 'RUNNING|nv-h100-[009,016]' ]]
log "Allocations 174922 & 192265 confirmed RUNNING."

# ---------------------------------------------------------------------------
# Step D: Run 5-node 40-GPU REAL 3-view short smoke training (3 steps)
# ---------------------------------------------------------------------------
if [[ "${SKIP_REAL:-0}" == "1" ]]; then
  log "=== PHASE 1: SKIP_REAL=1 — reusing already-passed $EXP/real reports ==="
  rc_real=0
else
  log "=== PHASE 1: 5-node 40-GPU REAL 3-view verification ==="
  set +e
  bash "$REPO/scripts/prope/dispatch.sh" real --timeout 900
  rc_real=$?
  set -e
fi

if [[ "$rc_real" -ne 0 ]]; then
  real_status="FAIL(rc=$rc_real)"
  failure_reason="real 5-node verification exited with rc=$rc_real"
  log "ERROR: $failure_reason; skipping synthetic phase and restoring original training."
  resume_original
  exit 1
fi

set +e
"$PY" - <<'PY'
import json, os, math
from pathlib import Path
root = Path(os.environ["EXP"]) / "real"
files = sorted(root.glob("smoke-rank-*.json"))
assert len(files) == 40, f"Expected 40 reports, found {len(files)}"
reports = [json.loads(p.read_text()) for p in files]
assert {r["rank"] for r in reports} == set(range(40))
hosts = sorted({r["hostname"] for r in reports})
assert len(hosts) == 5, f"Expected 5 hosts, found {hosts}"
for r in reports:
    assert r["status"] == "PASS" and r["steps"] == 3, r
    assert r["prediction_shape"] == [32, 50, 114], r["prediction_shape"]
    assert r["records"], "empty records"
    for m in r["records"]:
        assert math.isfinite(m["loss"]) and math.isfinite(m["grad_norm"]), m
jc = reports[0]["global_jeans_counts"]
assert jc["short"] > 0 and jc["long"] > 0 and jc["total"] == 3840, jc
print(f"PASS: 40 real-data smoke reports across 5 hosts ({hosts}), jeans={jc}")
PY
rc_real_val=$?
set -e

if [[ "$rc_real_val" -ne 0 ]]; then
  real_status="FAIL(validation_rc=$rc_real_val)"
  failure_reason="real smoke report validation failed with rc=$rc_real_val"
  log "ERROR: $failure_reason; skipping synthetic phase and restoring original training."
  resume_original
  exit 1
fi
real_status="PASS"
log "Phase 1 (real 3-view 5-node) PASSED!"

# ---------------------------------------------------------------------------
# Step E: Run 5-node 40-GPU SYNTHETIC 4-view verification
# ---------------------------------------------------------------------------
log "=== PHASE 2: 5-node 40-GPU SYNTHETIC 4-view verification ==="
set +e
bash "$REPO/scripts/prope/dispatch.sh" synthetic --timeout 900
rc_syn=$?
set -e

if [[ "$rc_syn" -ne 0 ]]; then
  synthetic_status="FAIL(rc=$rc_syn)"
  failure_reason="synthetic 5-node verification exited with rc=$rc_syn"
  log "ERROR: $failure_reason; restoring original training."
  resume_original
  exit 1
fi

set +e
"$PY" - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ["EXP"]) / "synthetic"
summary = json.loads((root / "synthetic-summary.json").read_text())
assert summary["status"] == "PASS" and summary["synthetic"] is True
assert summary["world_size"] == 40 and summary["num_hosts"] == 5
files = sorted(root.glob("synthetic-rank-*.json"))
assert len(files) == 40
print(f"PASS: 40 synthetic PRoPE reports across 5 hosts ({summary['hosts']})")
PY
rc_syn_val=$?
set -e

if [[ "$rc_syn_val" -ne 0 ]]; then
  synthetic_status="FAIL(validation_rc=$rc_syn_val)"
  failure_reason="synthetic summary validation failed with rc=$rc_syn_val"
  log "ERROR: $failure_reason; restoring original training."
  resume_original
  exit 1
fi
synthetic_status="PASS"
log "Phase 2 (synthetic 4-view 5-node) PASSED!"

# ---------------------------------------------------------------------------
# Step F: Restore original 40-GPU training immediately
# ---------------------------------------------------------------------------
resume_original
log "=== ALL PHASES COMPLETE ==="
