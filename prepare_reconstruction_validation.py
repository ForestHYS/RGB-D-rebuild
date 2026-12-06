"""Prepare final frozen-protocol observations and the full existing third sequence."""
import json
import tarfile
from pathlib import Path,PurePosixPath
from dataclasses import asdict
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from rgbd_keyframes.dataset import load_tum_sequence,CameraIntrinsics
from prepare_tum import evenly_spaced_indices
from run_tum_experiments import write_json

BASE=Path('data/tum')


def extract_and_write(name,output,frames,groups):
    for kind in ['rgb','depth']:(output/kind).mkdir(parents=True,exist_ok=True)
    lookup={}
    for ids,suffix in groups:
        for i in ids:
            for kind in ['rgb','depth']:
                filename=getattr(frames[i],kind+'_path').name;lookup[kind,filename]=output/kind/filename
    found=set()
    with tarfile.open(BASE/'downloads'/f'{name}.tgz','r:gz') as tar:
        for member in tar:
            path=PurePosixPath(member.name)
            if not member.isfile() or '..' in path.parts or len(path.parts)<2:continue
            key=path.parts[-2],path.name
            if key not in lookup:continue
            raw=np.frombuffer(tar.extractfile(member).read(),np.uint8);image=cv2.imdecode(raw,cv2.IMREAD_UNCHANGED)
            if image is None or image.shape[:2]!=(480,640):raise ValueError(member.name)
            if not cv2.imwrite(str(lookup[key]),np.ascontiguousarray(image[::2,::2])):raise IOError(lookup[key])
            found.add(key)
    assert found==set(lookup)
    for ids,suffix in groups:
        for kind in ['rgb','depth']:
            (output/f'{kind}{suffix}.txt').write_text(''.join(f'{frames[i].timestamp:.8f} {kind}/{getattr(frames[i],kind+"_path").name}\n' for i in ids),encoding='utf-8')
        (output/f'groundtruth{suffix}.txt').write_text(''.join(f'{frames[i].timestamp:.8f} '+ ' '.join(f'{x:.10f}' for x in np.r_[frames[i].pose_c2w[:3,3],Rotation.from_matrix(frames[i].pose_c2w[:3,:3]).as_quat()])+'\n' for i in ids),encoding='utf-8')


def prepare_existing(scene):
    name=f'rgbd_dataset_freiburg1_{scene}';output=BASE/f'{name}_320';frames=load_tum_sequence(BASE/'metadata'/name)
    used={f.depth_path.name for suffix in ['','_holdout','_audit'] for f in load_tum_sequence(output,suffix=suffix)}
    seen=set(used);remaining=[]
    for i,f in enumerate(frames):
        if f.depth_path.name not in seen:remaining.append(i);seen.add(f.depth_path.name)
    assert len(remaining)>=90
    ids=[remaining[j] for j in evenly_spaced_indices(len(remaining),90)]
    extract_and_write(name,output,frames,[(ids,'_validation')])
    validation=load_tum_sequence(output,suffix='_validation')
    assert len(validation)==90 and not ({f.depth_path.name for f in validation}&used)
    write_json(output/'validation_preparation.json',dict(scene=scene,count=90,remaining_unused=len(remaining),original_indices=ids,
        depth_files=[f.depth_path.name for f in validation],excluded_depth_files=sorted(used),policy='Frozen reconstruction configuration; same-trajectory new observations, not a new scene.'))
    print(f'{scene}: prepared 90 final validation views from {len(remaining)} previously unused depths',flush=True)


def prepare_pioneer():
    name='rgbd_dataset_freiburg2_pioneer_slam3';output=BASE/f'{name}_full_320'
    original=load_tum_sequence(BASE/'metadata'/name)
    old=BASE/'freiburg2_pioneer_slam3_slow_fast_320'
    old_inputs={f.depth_path.name for f in load_tum_sequence(old)}
    old_holdout={f.depth_path.name for f in load_tum_sequence(old,suffix='_holdout')}
    frames=[];original_ids=[];seen=set(old_holdout)
    for i,f in enumerate(original):
        if f.depth_path.name not in seen:frames.append(f);original_ids.append(i);seen.add(f.depth_path.name)
    ids=evenly_spaced_indices(len(frames),300);used={frames[i].depth_path.name for i in ids}|old_inputs|old_holdout
    remaining=[i for i,f in enumerate(frames) if f.depth_path.name not in used]
    validation=[remaining[j] for j in evenly_spaced_indices(len(remaining),90)]
    extract_and_write(name,output,frames,[(ids,''),(validation,'_validation')])
    intr=CameraIntrinsics(320,240,262.5,262.5,159.75,119.75);write_json(output/'intrinsics.json',asdict(intr))
    inputs=load_tum_sequence(output);audit=load_tum_sequence(output,suffix='_validation')
    assert len(inputs)==300 and len(audit)==90
    assert not ({f.depth_path.name for f in audit}&used)
    write_json(output/'validation_preparation.json',dict(scene='pioneer_full',input_count=300,validation_count=90,
        duration_seconds=inputs[-1].timestamp-inputs[0].timestamp,
        input_original_indices=[original_ids[i] for i in ids],validation_original_indices=[original_ids[i] for i in validation],
        depth_files=[f.depth_path.name for f in audit],excluded_prior_clip_inputs=len(old_inputs),excluded_prior_clip_holdout=len(old_holdout),
        policy='Entire synchronized trajectory; unchanged method. A 10-second subset of this sequence was evaluated previously.'))
    print(f'pioneer full: 300 inputs + 90 new validation views; {inputs[-1].timestamp-inputs[0].timestamp:.1f} seconds',flush=True)

if __name__=='__main__':
    for scene in ['room','desk']:prepare_existing(scene)
    prepare_pioneer()
