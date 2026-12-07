"""Prepare three predeclared recordings without changing prior data or algorithms."""
import argparse
import hashlib
import json
import shutil
import tarfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path,PurePosixPath
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from prepare_tum import SOURCES,download,evenly_spaced_indices
from rgbd_keyframes.dataset import CameraIntrinsics,load_tum_sequence
from run_tum_experiments import write_json

ROOT=Path('data/tum')
PROTOCOL=Path('experiments/three_case_protocol.json')


def prepare(key,spec,protocol):
    SOURCES[key]=(spec['url'],spec['bytes'])
    archive=download(key,ROOT/'downloads',archive_name=spec['sequence']+'.tgz',workers=4)
    metadata=ROOT/'metadata'/spec['sequence'];metadata.mkdir(parents=True,exist_ok=True)
    with tarfile.open(archive,'r:gz') as tar:
        for member in tar:
            rel=PurePosixPath(member.name)
            if member.isfile() and '..' not in rel.parts and rel.name in ['rgb.txt','depth.txt','groundtruth.txt']:
                with tar.extractfile(member) as src,(metadata/rel.name).open('wb') as dst:shutil.copyfileobj(src,dst)
    original=load_tum_sequence(metadata);frames=[];original_ids=[];seen=set()
    for i,f in enumerate(original):
        if f.depth_path.name not in seen:frames.append(f);original_ids.append(i);seen.add(f.depth_path.name)
    assert len(frames)>=protocol['input_frames']+protocol['heldout_frames']
    inputs=evenly_spaced_indices(len(frames),protocol['input_frames']);used=set(inputs)
    remaining=[i for i in range(len(frames)) if i not in used]
    heldout=[remaining[j] for j in evenly_spaced_indices(len(remaining),protocol['heldout_frames'])]
    out=ROOT/(spec['sequence']+'_320');lookup={}
    for kind in ['rgb','depth']:(out/kind).mkdir(parents=True,exist_ok=True)
    for i in inputs+heldout:
        for kind in ['rgb','depth']:
            filename=getattr(frames[i],kind+'_path').name;lookup[kind,filename]=out/kind/filename
    found=set()
    with tarfile.open(archive,'r:gz') as tar:
        for member in tar:
            rel=PurePosixPath(member.name)
            if not member.isfile() or '..' in rel.parts or len(rel.parts)<2:continue
            entry=rel.parts[-2],rel.name
            if entry not in lookup:continue
            im=cv2.imdecode(np.frombuffer(tar.extractfile(member).read(),np.uint8),cv2.IMREAD_UNCHANGED)
            if im is None or im.shape[:2]!=(480,640):raise ValueError(member.name)
            if not cv2.imwrite(str(lookup[entry]),np.ascontiguousarray(im[::2,::2])):raise IOError(lookup[entry])
            found.add(entry)
    assert found==set(lookup)
    for ids,suffix in [(inputs,''),(heldout,'_holdout')]:
        for kind in ['rgb','depth']:
            (out/f'{kind}{suffix}.txt').write_text(''.join(f'{frames[i].rgb_path.stem} {kind}/{getattr(frames[i],kind+"_path").name}\n' for i in ids),encoding='utf-8')
        (out/f'groundtruth{suffix}.txt').write_text(''.join(f'{frames[i].rgb_path.stem} '+' '.join(f'{x:.10f}' for x in np.r_[frames[i].pose_c2w[:3,3],Rotation.from_matrix(frames[i].pose_c2w[:3,:3]).as_quat()])+'\n' for i in ids),encoding='utf-8')
    intr=CameraIntrinsics(320,240,*[x/2 for x in spec['intrinsics_full']]);write_json(out/'intrinsics.json',asdict(intr))
    train=load_tum_sequence(out);test=load_tum_sequence(out,suffix='_holdout')
    assert len(train)==len({f.depth_path for f in train})==300
    assert len(test)==len({f.depth_path for f in test})==90
    assert not ({f.depth_path for f in train}&{f.depth_path for f in test})
    for actual,source in zip(train,[frames[i] for i in inputs]):
        assert actual.depth_path.name==source.depth_path.name and np.allclose(actual.pose_c2w,source.pose_c2w,atol=1e-8)
    sha=hashlib.sha256()
    with archive.open('rb') as handle:
        for block in iter(lambda:handle.read(8*1024*1024),b''):sha.update(block)
    manifest=dict(scene=key,source=spec,archive_sha256=sha.hexdigest(),input_count=len(train),holdout_count=len(test),
        synchronized_count=len(original),unique_depth_count=len(frames),intrinsics=asdict(intr),
        input_original_indices=[original_ids[i] for i in inputs],holdout_original_indices=[original_ids[i] for i in heldout],
        input_depths=[f.depth_path.name for f in train],holdout_depths=[f.depth_path.name for f in test],
        input_source_pose_timestamps=[frames[i].timestamp for i in inputs],holdout_source_pose_timestamps=[frames[i].timestamp for i in heldout],
        duration_seconds=train[-1].timestamp-train[0].timestamp,policy=protocol['data_rule'],depth_scale=5000)
    write_json(out/'preparation.json',manifest)
    print(f'PREPARED {key}: {len(train)} inputs + {len(test)} holdouts; {manifest["duration_seconds"]:.1f} s, zero shared depths',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol',type=Path,default=PROTOCOL)
    p.add_argument('--scenes',nargs='+');args=p.parse_args()
    protocol=json.loads(args.protocol.read_text());args.scenes=args.scenes or list(protocol['scenes'])
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(prepare,key,protocol['scenes'][key],protocol) for key in args.scenes]
        for job in jobs:job.result()
