"""Extract additional depth-disjoint TUM audit views, without changing inputs."""
import argparse
import json
import tarfile
from pathlib import Path, PurePosixPath
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from rgbd_keyframes.dataset import load_tum_sequence
from prepare_tum import evenly_spaced_indices
from run_tum_experiments import write_json


def prepare(scene,count=120):
    base=Path('data/tum');name=f'rgbd_dataset_freiburg1_{scene}'
    output=base/f'{name}_320';metadata=base/'metadata'/name
    manifest=json.loads((output/'preparation.json').read_text())
    frames=load_tum_sequence(metadata)
    excluded=set(manifest['input_original_indices']+manifest['holdout_original_indices'])
    depths={frames[i].depth_path.name for i in excluded}
    remaining=[];seen=set(depths)
    for i,f in enumerate(frames):
        if f.depth_path.name not in seen:
            remaining.append(i);seen.add(f.depth_path.name)
    ids=[remaining[i] for i in evenly_spaced_indices(len(remaining),count)]
    assert len(ids)==count
    lookup={}
    for i in ids:
        for kind in ['rgb','depth']:
            filename=getattr(frames[i],kind+'_path').name
            lookup[kind,filename]=output/kind/filename
    found=set()
    with tarfile.open(base/'downloads'/f'{name}.tgz','r:gz') as tar:
        for member in tar:
            rel=PurePosixPath(member.name)
            if not member.isfile() or '..' in rel.parts or len(rel.parts)<2:continue
            key=rel.parts[-2],rel.name
            if key not in lookup:continue
            raw=np.frombuffer(tar.extractfile(member).read(),dtype=np.uint8)
            im=cv2.imdecode(raw,cv2.IMREAD_UNCHANGED)
            if im is None or im.shape[:2]!=(480,640):raise ValueError(member.name)
            if not cv2.imwrite(str(lookup[key]),np.ascontiguousarray(im[::2,::2])):raise IOError(lookup[key])
            found.add(key)
    assert found==set(lookup)
    for kind in ['rgb','depth']:
        (output/f'{kind}_audit.txt').write_text('# Additional audit observations\n'+''.join(
            f'{frames[i].timestamp:.6f} {kind}/{getattr(frames[i],kind+"_path").name}\n' for i in ids),encoding='utf-8')
    (output/'groundtruth_audit.txt').write_text('# timestamp tx ty tz qx qy qz qw\n'+''.join(
        f'{frames[i].timestamp:.6f} '+ ' '.join(f'{x:.10f}' for x in np.r_[frames[i].pose_c2w[:3,3],Rotation.from_matrix(frames[i].pose_c2w[:3,:3]).as_quat()])+'\n' for i in ids),encoding='utf-8')
    loaded=load_tum_sequence(output,suffix='_audit')
    assert len(loaded)==count and len({f.depth_path.name for f in loaded})==count
    assert not ({f.depth_path.name for f in loaded}&depths)
    result=dict(scene=scene,count=count,original_indices=ids,depth_files=[f.depth_path.name for f in loaded],
        excluded_input_and_development_depths=len(depths),archive_sha256=manifest['archive_sha256'],
        scope='New observations in the same trajectory, adjacent and temporally correlated; not an unseen-scene test.')
    write_json(output/'audit_preparation.json',result)
    print(f'{scene}: {count} additional audit views; zero depth overlap with inputs/development views',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scenes',nargs='+',default=['room','desk']);a=p.parse_args()
    for scene in a.scenes:prepare(scene)
