"""Index complete, single-control-segment chunks without modifying MPDS sources."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from unifolm_wla.dataloader.mpds_backend import inspect_delta_yaw_mpds_episode


def index_episode(job):
    directory, output = job
    name = f"{directory.parent.name}/{directory.name}"
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines() if line.strip()]
    success = not events or (len(events) == 1 and events[0]["label"] == "hil_run:pause:model")
    report = dict(episode=name, pool="success" if success else "correction")
    video = directory / f"{directory.name}.mpds.mp4"
    yaw = directory / "data_root_relative_prev_yaw_6D_v2.json"
    if not video.exists() or not yaw.exists():
        return None, dict(report, excluded="missing MPDS or delta yaw")
    info = inspect_delta_yaw_mpds_episode(video, yaw, cache_npz_path=output / "body" / (name + ".npz"))
    if not info["num_frames"]:
        return None, dict(report, excluded="no valid actions")
    frames = [row["front_head_frame_index"] for row in json.loads(yaw.read_text())]
    boundaries = [event["frame"] for event in events]
    if boundaries != sorted(boundaries):
        raise ValueError(name)
    segments = np.searchsorted(boundaries, frames, side="right")
    # Segment 0 precedes the first event. A pause never starts a valid segment.
    first = events[0]["label"].split(":")[-1].split("->")[0] if events else "model"
    modes = [first] + [e["label"].split("->")[-1] if "->" in e["label"] else "pause" for e in events]
    with np.load(info["body_cache"]) as cache:
        c = cache["centers"]
        keep = (segments[c] == segments[c + 50]) & ~cache["frozen"][c]
        keep &= np.asarray(modes)[segments[c]] == ("model" if success else "teleop")
    rows = np.flatnonzero(keep).tolist()
    report.update(eligible=len(rows), rejected=len(c) - len(rows))
    if not rows:
        return None, dict(report, excluded="no complete eligible segment")
    return dict(train_path=name, mpds_path=str(video), mpds_layout="delta_yaw_v2",
                mpds_body_cache=info["body_cache"], valid_rows=rows, pool=report["pool"]), report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    root = Path(cfg.flowdagger.source)
    manifest = Path(cfg.datasets.vla_data.manifest_path)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    held_out = json.loads((Path(cfg.validation.dataset).parent / "selection.json").read_text())
    exclude = {Path(e["source_original"]).resolve() for e in held_out["episodes"]}
    paths = sorted(p for p in root.glob("*/episode_*") if p.is_dir()
                   and not p.parent.name.startswith("1203") and p.resolve() not in exclude)
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(index_episode, [(p, manifest.parent) for p in paths]))
    entries = [entry for entry, _ in results if entry]
    counts = Counter()
    for entry in entries:
        counts[entry["pool"]] += len(entry["valid_rows"])
    if not counts["success"] or not counts["correction"]:
        raise ValueError(counts)
    manifest.with_name("selection.json").write_text(json.dumps([r for _, r in results], indent=2))
    manifest.write_text(json.dumps(dict(source_format="mpds", head_camera="front_head",
                                        prompt=cfg.flowdagger.prompt, episodes=entries)))
    print(len(paths), len(entries), counts)


if __name__ == "__main__":
    main()
