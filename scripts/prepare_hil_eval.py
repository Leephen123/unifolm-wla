#!/usr/bin/env python3
"""Build an independent MPDS HIL open-loop evaluation set and move its source episodes out of training."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from fractions import Fraction
import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import sys
from zoneinfo import ZoneInfo

import av
import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
SKILL = Path('/storage/wangdonglinLab/weizhenyu/liyifan/wr/.agents/skills/mpds_to_delta_yaw_temp_HIL')
spec = importlib.util.spec_from_file_location('hil_converter', SKILL / 'scripts/mpds_to_delta_yaw.py')
conv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(conv)
CAMS = ('front_head', 'left_hand', 'right_hand')


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def note(msg):
    print(datetime.now(ZoneInfo('Asia/Shanghai')).strftime('[%H:%M:%S] ') + msg, flush=True)


def read_rows(path):
    rows = json.loads(path.read_text())
    np.testing.assert_allclose([v['timestamp'] for v in rows], np.arange(len(rows)) / 50, rtol=0, atol=1e-10)
    return rows


def modes_for(source, rows):
    events = conv.read_hil_events(source)
    positions = np.searchsorted([e[0] for e in events], [r['front_head_frame_index'] for r in rows], side='right') - 1
    modes = np.asarray([events[0][1] if i < 0 else events[i][2] for i in positions])
    if not np.isin(modes, ('model', 'teleop')).all():
        raise ValueError(f'Paused records survived conversion: {source}')
    return modes


def timeline(rows, modes):
    n = len(rows)
    # A fixed 20 Hz observation grid on the compacted 50 Hz body timeline.
    # Integer arithmetic avoids drifting to a future body sample at .05 s ties.
    centers = np.arange(((n - 1) * 2) // 5 + 1, dtype=np.int64) * 5 // 2
    frozen = np.asarray([r.get(conv.MARKER_FIELD) is True for r in rows])
    prefix = np.r_[0, np.cumsum(frozen)]
    complete = centers + 50 < n
    candidates = np.flatnonzero(complete)
    candidates = [int(i) for i in candidates if modes[centers[i]] == 'teleop'
                  and prefix[centers[i] + 51] == prefix[centers[i] + 1]]
    anchors, previous = [], -50
    for i in candidates:
        if centers[i] >= previous + 50:
            anchors.append(i)
            previous = centers[i]
    return centers, np.asarray(anchors, dtype=np.int64), frozen


def convert(source):
    source = Path(source)
    output = source.parent / conv.OUTPUT_FILENAME
    if output.exists():
        raise FileExistsError(output)
    result = conv.process_mpds_episode(source, output)
    if result['status'] == 'written':
        rows = read_rows(output)
        modes = modes_for(source, rows)
        centers, anchors, frozen = timeline(rows, modes)
        result.update(teleop_eval_windows=len(anchors), teleop_body_frames=int((modes == 'teleop').sum()))
    return {'source': str(source), **result}


def make_video(source, stream_index, selected, output):
    """Decode each source camera in presentation order; keep the exact JSON-referenced frames."""
    output.parent.mkdir(parents=True, exist_ok=True)
    pos = 0
    with av.open(str(source)) as src, av.open(str(output), mode='w') as dst:
        stream = src.streams[stream_index]
        stream.thread_count = 1
        writer = dst.add_stream('libx264', rate=20)
        writer.width, writer.height = stream.width, stream.height
        writer.pix_fmt = 'yuv420p'
        writer.options = {'crf': '18', 'preset': 'fast', 'threads': '1'}
        for index, frame in enumerate(src.decode(stream)):
            while pos < len(selected) and selected[pos] == index:
                # Independent copies are needed for repeated image references.
                image = av.VideoFrame.from_ndarray(frame.to_ndarray(format='rgb24'), format='rgb24')
                image.pts, image.time_base = pos, Fraction(1, 20)
                for packet in writer.encode(image):
                    dst.mux(packet)
                pos += 1
            if pos == len(selected):
                break
        if pos != len(selected):
            raise ValueError(f'{source}: decoded only {pos}/{len(selected)} selected frames')
        for packet in writer.encode():
            dst.mux(packet)
    with av.open(str(output)) as check:
        stream = check.streams.video[0]
        if stream.average_rate != 20 or stream.frames != len(selected):
            raise ValueError(f'Bad output video rate/count: {output}')
    return {'frames': pos, 'width': writer.width, 'height': writer.height}


def build(job):
    eid, source, stage, destination_root = job
    source, stage, destination_root = Path(source), Path(stage), Path(destination_root)
    rows = read_rows(source.parent / conv.OUTPUT_FILENAME)
    modes = modes_for(source, rows)
    centers, anchors, frozen = timeline(rows, modes)
    if not len(anchors):
        raise ValueError(f'No valid manual anchors: {source}')
    state = np.asarray([r['body_joint'] + r['imu'] + r['hand_state'] for r in rows], dtype=np.float32)
    from unifolm_wla.dataloader.mpds_backend import mocap_138_to_arm_actions_102
    from examples.unifolm_wla.open_loop_eval import canonical
    action = np.concatenate((mocap_138_to_arm_actions_102(np.asarray([r['mocap'] for r in rows])),
                             np.asarray([r['hand_cmd'] for r in rows])), axis=-1).astype(np.float32)
    indices = centers[anchors, None] + np.arange(1, 51)
    targets = canonical(action[indices]).reshape(-1, 114)
    category = 'long' if 'long_jeans' in source.parent.parent.name else 'short'
    scene = f'HIL fold {category} jeans | {source.parent.parent.name}'
    dest_episode = destination_root / 'source_mpds' / source.parent.parent.name / source.parent.name
    mapping = np.asarray([[row[f'{cam}_frame_index'] for cam in CAMS] for row in rows], dtype=np.int64)
    if np.any(np.diff(mapping, axis=0) < 0):
        raise ValueError(f'Non-monotonic camera mapping: {source}')
    body_path = stage / 'dataset/body' / f'episode_{eid:06d}.npz'
    body_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(body_path, state47=state, action114=action,
                        body_timestamps=np.arange(len(rows)) / 50, frozen=frozen,
                        centers=centers, source_camera_indices=mapping, source_modes=modes)
    duration = len(centers) / 20
    video_times = np.concatenate([i / 20 + np.arange(1, 51) / 50 for i in anchors])
    group = dict(id=eid, frames=len(targets), video_frames=len(centers), video_duration=duration,
                 times=video_times.tolist(),
                 chunks=[dict(id=k, anchor=int(a), anchor_video_s=int(a) / 20, segment=0,
                              scene=scene, start=k * 50, stop=(k + 1) * 50, mode='teleop')
                         for k, a in enumerate(anchors)],
                 segments=[dict(index=0, scene=scene, video_start=0., video_stop=duration)])
    segment = dict(segment_index=0, scene=scene, frame_start=0,
                   frame_stop_exclusive=len(centers), body_frames=len(rows))
    reference = stage / 'prepared';reference.mkdir(exist_ok=True)
    write(reference / f'episode-{eid}.json', dict(group=group, segments=[segment],
          source_episode=str(dest_episode), source_dataset=source.parent.parent.name,
          source_episode_index=int(source.parent.name.removeprefix('episode_')),
          supervision='teleop_anchor', body_timestamp_policy='continuous_zero_based_50hz'))
    np.savez_compressed(reference / f'episode-{eid}.npz', states=state[centers],
                        state_valid=~frozen[centers], targets=targets, anchors=anchors,
                        centers=centers[anchors], segment_ids=np.zeros(len(targets), dtype=np.int64),
                        time_s=(indices / 50).reshape(-1))
    from mpds import MPDataset
    with MPDataset.open(source) as ds:
        metadata = ds.metadata
    video_results = {}
    for ci, cam in enumerate(CAMS):
        key = rows[0][cam].rsplit('#', 1)[0]
        selected = mapping[centers, ci]
        output = stage / 'dataset/videos/chunk-000' / cam / f'episode_{eid:06d}.mp4'
        video_results[cam] = make_video(source, metadata['features'][key]['index'], selected, output)
    # Check the 20 Hz reference history exactly matches the 50 Hz training grid,
    # including masks, with both model and teleop states available as context.
    from unifolm_wla.dataloader.state_history import history_rows
    for a in anchors:
        hr, hv = history_rows(int(a))
        hp = centers[a] - np.arange(250, 0, -5)
        safe = np.maximum(hp, 0)
        np.testing.assert_array_equal(centers[hr], safe)
        np.testing.assert_array_equal(hv & ~frozen[centers[hr]], (hp >= 0) & ~frozen[safe])
    mixed = int(np.sum(np.any(modes[indices] != 'teleop', axis=1)))
    return {'eval_episode_id': eid, 'dataset': source.parent.parent.name,
            'episode': source.parent.name, 'source_original': str(source.parent),
            'source_eval': str(dest_episode), 'source_mpds': str(dest_episode / source.name),
            'category': category, 'video_frames': len(centers), 'body_frames': len(rows),
            'eval_windows': len(anchors), 'mixed_future_windows': mixed,
            'video_checks': video_results, 'group': group, 'segments': [segment]}


def current_training_references(selected_sources):
    """Refuse to move sources referenced by a current prepared training manifest."""
    refs = []
    for d in (R / 'dataset/prepared').iterdir():
        for name in ('manifest.json', 'manifest_background_masks_tracked.json'):
            p = d / name
            if not p.is_file():
                continue
            for e in json.loads(p.read_text()).get('episodes', []):
                if e.get('mpds_path') in selected_sources:
                    refs.append((str(p), e['mpds_path']))
    return refs


def main(args):
    log, root, output = args.log.resolve(), args.source.resolve(), args.output.absolute()
    if output.exists():
        raise FileExistsError(output)
    stage = output.with_name('.' + output.name + '-' + log.name)
    stage.mkdir(parents=True)
    datasets = sorted(d for d in root.iterdir() if d.is_dir() and args.start <= d.name[:4] <= args.stop)
    if len(datasets) != 7:
        raise ValueError(f'Expected 7 datasets, found {len(datasets)}')
    sources = []
    for ds in datasets:
        for ep in sorted(ds.glob('episode_*')):
            found = list(ep.glob('*.mpds.mp4'))
            if len(found) != 1:
                raise ValueError(f'{ep}: expected one MPDS')
            if (ep / conv.OUTPUT_FILENAME).exists():
                raise FileExistsError(ep / conv.OUTPUT_FILENAME)
            sources.append(str(found[0]))
    write(log / 'plan.json', dict(source=str(root), datasets=[str(d) for d in datasets],
          raw_episodes=len(sources), per_dataset=args.per_dataset, random_seed=args.seed,
          output=str(output), staging=str(stage), conversion_skill=str(SKILL)))
    note(f'CONVERT {len(sources)} episodes on {os.uname().nodename}, workers={args.workers}')
    converted = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(convert, src) for src in sources]
        for n, f in enumerate(as_completed(futures), 1):
            converted.append(f.result())
            if n % 10 == 0 or n == len(futures):
                note(f'6D {n}/{len(futures)}')
    write(log / 'conversion_results.json', sorted(converted, key=lambda r:r['source']))
    selected, rng = [], random.Random(args.seed)
    for ds in datasets:
        eligible = sorted(r['source'] for r in converted if Path(r['source']).parent.parent == ds
                          and r['status'] == 'written' and r['teleop_eval_windows'] > 0)
        if len(eligible) < args.per_dataset:
            raise ValueError(f'{ds}: only {len(eligible)} eligible episodes')
        for src in rng.sample(eligible, args.per_dataset):
            selected.append(src)
    write(log / 'selected_sources.json', selected)
    references = current_training_references(set(selected))
    if references:
        raise ValueError(f'Selected sources are already referenced by prepared training data: {references}')
    # Inventory the whole selected episode directories before moving them.
    inventories = {str(Path(src).parent): sorted((str(p.relative_to(Path(src).parent)),p.stat().st_size)
                   for p in Path(src).parent.rglob('*') if p.is_file()) for src in selected}
    built = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(selected))) as pool:
        futures = [pool.submit(build, (eid, src, str(stage), str(output))) for eid, src in enumerate(selected)]
        for n, f in enumerate(as_completed(futures), 1):
            built.append(f.result());note(f'EVAL {n}/{len(futures)}')
    built.sort(key=lambda r:r['eval_episode_id'])
    from scripts.prepare_eval import evaluation_channels
    write(stage / 'prepared/manifest.json', dict(groups=[b['group'] for b in built],
          channels=evaluation_channels(), head_camera='front_head', supervision='teleop_anchor'))
    write(stage / 'dataset/meta/info.json', dict(format='mpds_hil_open_loop_eval', fps=20,
          total_episodes=len(built), total_frames=sum(b['video_frames'] for b in built),
          cameras=list(CAMS), body_fps=50, action_horizon=50))
    write(stage / 'dataset/segments.json', {str(b['eval_episode_id']):b['segments'] for b in built})
    selection = {k:v for k,v in vars(args).items() if k not in ('log','source','output')}
    selection.update(source=str(root), output=str(output), created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
          episodes=[{k:v for k,v in b.items() if k not in ('group','segments')} for b in built])
    write(stage / 'selection.json', selection)
    write(log / 'selection.json', selection)
    # No evaluation or training config is modified. This snippet supplies only
    # the dataset/reference/IDs to merge into a caller's own model configuration.
    (stage / 'validation_paths.yaml').write_text('validation:\n  dataset: '+str(output/'dataset')+'\n  reference: '+str(output/'prepared')+'\n  episodes: '+str(list(range(len(built))))+'\n')
    write(stage / 'prepared/acceptance.json', dict(status='PASS', episodes=len(built),
          chunks=sum(b['eval_windows'] for b in built), supervision='teleop_anchor',
          exact_source_camera_mapping=True, continuous_body_timestamps=True,
          state_history_matches_training=True, mixed_future_windows=sum(b['mixed_future_windows'] for b in built)))
    # Publish complete outputs before moving raw source directories. Persist a
    # move plan first, so any interrupted move can be resumed explicitly.
    write(log / 'move_plan.json', [{'from':b['source_original'],'to':b['source_eval']} for b in built])
    for b in built:
        if Path(b['source_eval']).exists():
            raise FileExistsError(b['source_eval'])
    stage.rename(output)
    for b in built:
        src, dest = Path(b['source_original']), Path(b['source_eval'])
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dest))
        after = sorted((str(p.relative_to(dest)),p.stat().st_size) for p in dest.rglob('*') if p.is_file())
        if after != inventories[str(src)] or src.exists():
            raise ValueError(f'Move verification failed: {src} -> {dest}')
        note('MOVED '+str(src)+' -> '+str(dest))
    report = dict(status='PASS', source_episodes_before=len(sources), source_episodes_after=len(sources)-len(built),
          converted=sum(r['status']=='written' for r in converted),
          skipped=[r for r in converted if r['status']!='written'], selected_episodes=len(built),
          long_episodes=sum(b['category']=='long' for b in built),short_episodes=sum(b['category']=='short' for b in built),
          windows=sum(b['eval_windows'] for b in built), mixed_future_windows=sum(b['mixed_future_windows'] for b in built),
          output=str(output), source_moves_verified=True, prepared_training_references=references)
    text = [f'独立 HIL 验证集：{output}',f'转换 skill：{SKILL}',f'随机种子：{args.seed}；每个数据集随机选择 {args.per_dataset} 条可评测 episode。',
          '只评人工遥操锚点；模型执行数据仅作为上下文。锚点后 50 步必须完整且不含冻结标记。',
          '暂停和 WAITING 已剔除，动作时间轴从 0 开始以 50 Hz 连续递增。',
          '原始 episode 目录整体移入验证集，不在训练根目录保留软链接。',
          f'长裤 {report["long_episodes"]} 条；短裤 {report["short_episodes"]} 条；有效评测窗口 {report["windows"]} 个。','']
    for b in built:
        text.extend([f'eval episode {b["eval_episode_id"]:02d}: {b["dataset"]}/{b["episode"]}',
             f'  原训练路径：{b["source_original"]}',f'  现验证路径：{b["source_eval"]}',
             f'  人工锚点评测窗口：{b["eval_windows"]}；未来含模型动作窗口：{b["mixed_future_windows"]}',''])
    txt=log/'HIL_1209_1210_eval_selected_episodes.txt';txt.write_text('\n'.join(text)+'\n')
    report['selection_txt']=str(txt);write(log/'result.json',report);write(output/'result.json',report)
    note('COMPLETE '+json.dumps(report,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--log',type=Path,required=True);p.add_argument('--workers',type=int,default=16)
    p.add_argument('--start',default='1209');p.add_argument('--stop',default='1210')
    p.add_argument('--per-dataset',type=int,default=2);p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    try:main(args)
    except Exception:
        import traceback
        write(args.log/'error.json',{'error':traceback.format_exc()});raise
