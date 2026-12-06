"""Prepare a pose-selected, uninterrupted real TUM clip; no frame repetition or retiming."""
import hashlib
import json
import shutil
import tarfile
from dataclasses import asdict
from pathlib import Path, PurePosixPath
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from prepare_tum import SOURCES, download, evenly_spaced_indices
from rgbd_keyframes.dataset import CameraIntrinsics, load_tum_sequence

ROOT=Path('data/tum')
NAME='freiburg2_pioneer_slam3'
OUT=ROOT/(NAME+'_slow_fast_320')

def main():
    candidate=json.loads((ROOT/'motion_scan/candidates.json').read_text())[0]
    assert candidate['sequence']==NAME and candidate['start_s']==24.5 and candidate['duration_s']==10
    url=f'https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg2/rgbd_dataset_{NAME}.tgz'
    SOURCES[NAME]=(url,1438276880)
    archive=download(NAME,ROOT/'downloads',archive_name=f'rgbd_dataset_{NAME}.tgz',workers=12)
    metadata=ROOT/'metadata'/f'rgbd_dataset_{NAME}';metadata.mkdir(parents=True,exist_ok=True)
    with tarfile.open(archive,'r:gz') as tar:
        for m in tar:
            rel=PurePosixPath(m.name)
            if m.isfile() and '..' not in rel.parts and rel.name in ['rgb.txt','depth.txt','groundtruth.txt']:
                with tar.extractfile(m) as src,(metadata/rel.name).open('wb') as dst:shutil.copyfileobj(src,dst)
    original=load_tum_sequence(metadata)
    start=candidate['origin_timestamp']+candidate['start_s'];end=start+candidate['duration_s']
    seen=set();frames=[];original_indices=[]
    for i,f in enumerate(original):
        if start<=f.timestamp<end and f.depth_path not in seen:
            frames.append(f);original_indices.append(i);seen.add(f.depth_path)
    n=len(frames);holdout_count=40
    input_count=min(200,20*((n-holdout_count)//20))
    if input_count<60:raise ValueError(f'Not enough synchronized observations: {n}')
    selected=evenly_spaced_indices(n,input_count);selected_set=set(selected)
    remaining=[i for i in range(n) if i not in selected_set]
    heldout=[remaining[j] for j in evenly_spaced_indices(len(remaining),holdout_count)]
    assert not ({frames[i].depth_path for i in selected}&{frames[i].depth_path for i in heldout})
    lookup={}
    for kind in ['rgb','depth']:(OUT/kind).mkdir(parents=True,exist_ok=True)
    for i in selected+heldout:
        for kind in ['rgb','depth']:
            path=getattr(frames[i],kind+'_path');lookup[(kind,path.name)]=OUT/kind/path.name
    with tarfile.open(archive,'r:gz') as tar:
        for m in tar:
            rel=PurePosixPath(m.name)
            if not m.isfile() or '..' in rel.parts or len(rel.parts)<2:continue
            key=(rel.parts[-2],rel.name)
            if key in lookup:
                im=cv2.imdecode(np.frombuffer(tar.extractfile(m).read(),np.uint8),cv2.IMREAD_UNCHANGED)
                assert im.shape[:2]==(480,640)
                assert cv2.imwrite(str(lookup[key]),np.ascontiguousarray(im[::2,::2]))
    for ids,suffix in [(selected,''),(heldout,'_holdout')]:
        for kind in ['rgb','depth']:
            (OUT/f'{kind}{suffix}.txt').write_text(''.join(f'{frames[i].timestamp:.8f} {kind}/{getattr(frames[i],kind+"_path").name}\n' for i in ids))
        (OUT/f'groundtruth{suffix}.txt').write_text(''.join(f'{frames[i].timestamp:.8f} '+ ' '.join(f'{v:.10f}' for v in np.r_[frames[i].pose_c2w[:3,3],Rotation.from_matrix(frames[i].pose_c2w[:3,:3]).as_quat()])+'\n' for i in ids))
    intr=CameraIntrinsics(320,240,262.5,262.5,159.75,119.75)
    (OUT/'intrinsics.json').write_text(json.dumps(asdict(intr),indent=2))
    sha=hashlib.sha256()
    with archive.open('rb') as handle:
        for block in iter(lambda:handle.read(8*1024*1024),b''):sha.update(block)
    manifest=dict(candidate=candidate,source_url=url,archive_sha256=sha.hexdigest(),archive_bytes=archive.stat().st_size,
        start_timestamp=start,end_timestamp=end,split_timestamp=start+5,available_unique_depth_frames=n,
        input_count=input_count,holdout_count=holdout_count,input_original_indices=[original_indices[i] for i in selected],
        holdout_original_indices=[original_indices[i] for i in heldout],
        construction='Continuous original 10-second interval; uniform input thinning; no duplication, splicing or timestamp changes. Selected using ground-truth motion only, before running selectors.',
        calibration='TUM recommended registered RGB-D default 525,525,319.5,239.5 at 640x480; exact 2x decimation',
        input_rule='200 candidate frames and 40 disjoint held-out depth frames if available; otherwise floor((available-40)/20)*20 candidates')
    (OUT/'preparation.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('PREPARED',json.dumps(manifest),flush=True)

if __name__=='__main__':main()
