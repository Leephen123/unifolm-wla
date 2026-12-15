"""Keep the top twenty by mean metric percentile and the latest recoverable checkpoint."""
import json
import shutil
from pathlib import Path

METRICS = ('root_delta_rmse_m', 'body_xyz_rmse_cm', 'hand_rmse',
           'rotation_mean_deg', 'rotation_rmse_deg')
TASKS = ('full_pipeline',)


def select_top_checkpoints(results, top_k=20):
    rankings, keep = {}, set()
    for task in TASKS:
        scores = {step: [] for step in results}
        for metric in METRICS:
            ordered = sorted(results, key=lambda s: (results[s][task][metric], s))
            pos, n = 0, len(ordered)
            while pos < n:
                end = pos + 1
                value = results[ordered[pos]][task][metric]
                while end < n and results[ordered[end]][task][metric] == value:
                    end += 1
                # Match the monitor: smaller errors win; tied values share their mean rank.
                percentile = 100 * (1 - (pos + end - 1) / (2 * max(n - 1, 1)))
                for step in ordered[pos:end]:
                    scores[step].append(percentile)
                pos = end
        scores = {step: sum(values) / len(METRICS) for step, values in scores.items()}
        ordered = sorted(scores, key=lambda step: (-scores[step], step))
        rankings[task] = {'overall': ordered[:top_k], 'scores': scores}
        keep.update(ordered[:top_k])
    return keep, rankings


def prune_checkpoints(out, top_k=20):
    out = Path(out).resolve()
    checkpoints = {int(p.name.removeprefix('step_')): p for p in (out / 'checkpoints').iterdir()
                   if (p / 'COMPLETE').is_file()}
    if not checkpoints:
        return
    # Rank ALL historical evaluations, including weights already pruned.
    results = {}
    for ready in (out / 'validation-optimized').glob('*/READY'):
        step = int(ready.parent.name)
        results[step] = {task: json.loads((out / 'validation-optimized' / str(step) / 'checkpoint.json').read_text())['metrics']
                         for task in TASKS}
    keep, rankings = select_top_checkpoints(results, top_k=top_k)
    keep.add(max(checkpoints))
    # Pending evaluations retain their checkpoint until evaluation completes.
    keep.update(set(checkpoints) - set(results))
    removed = []
    for step, path in checkpoints.items():
        if step not in keep:
            assert path.resolve().parent == out / 'checkpoints'
            shutil.rmtree(path)
            removed.append(step)
    record = {'policy': f'metric_percentile_mean_top{top_k}_plus_latest', 'top_k': top_k,
              'rankings': rankings, 'retained': sorted(keep), 'removed_now': removed,
              'latest_recovery': max(checkpoints)}
    tmp = out / 'checkpoint-retention.json.tmp'
    tmp.write_text(json.dumps(record, indent=2))
    tmp.replace(out / 'checkpoint-retention.json')
