"""Matched room scaling datasets; keep existing 300 inputs and 90 test observations."""
import json,tarfile,hashlib
from pathlib import Path,PurePosixPath
from dataclasses import asdict
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from rgbd_keyframes.dataset import load_tum_sequence,CameraIntrinsics
from prepare_tum import evenly_spaced_indices
from run_tum_experiments import write_json

ROOT=Path('data/tum/room_scaling')

def main():
    old=Path('data/tum/rgbd_dataset_freiburg1_room_320')
    base=load_tum_sequence(old);test=load_tum_sequence(old,suffix='_validation')
    assert len(base)==len({f.depth_path.name for f in base})==300
    assert len(test)==len({f.depth_path.name for f in test})==90
    used={f.depth_path.name for f in base+test};available=[]
    for f in load_tum_sequence(Path('data/tum/metadata/rgbd_dataset_freiburg1_room')):
        if f.depth_path.name not in used:available.append(f);used.add(f.depth_path.name)
    added=[available[i] for i in evenly_spaced_indices(len(available),300)]
    dense=sorted(base+added,key=lambda f:float(f.rgb_path.stem))
    archive=Path('data/tum/downloads/rgbd_dataset_freiburg1_room.tgz')
    requested={(kind,getattr(f,kind+'_path').name) for f in dense+test for kind in ['rgb','depth']}
    for size in [320,640]:
        for kind in ['rgb','depth']:(ROOT/f'images_{size}'/kind).mkdir(parents=True,exist_ok=True)
    found=set()
    with tarfile.open(archive,'r:gz') as tar:
        for m in tar:
            p=PurePosixPath(m.name)
            if not m.isfile() or '..' in p.parts or len(p.parts)<2:continue
            key=(p.parts[-2],p.name)
            if key not in requested:continue
            if all((ROOT/f'images_{size}'/key[0]/key[1]).exists() for size in [320,640]):
                found.add(key);continue
            im=cv2.imdecode(np.frombuffer(tar.extractfile(m).read(),np.uint8),cv2.IMREAD_UNCHANGED)
            assert im is not None and im.shape[:2]==(480,640)
            for size,image in [(640,im),(320,im[::2,::2])]:
                assert cv2.imwrite(str(ROOT/f'images_{size}'/key[0]/key[1]),np.ascontiguousarray(image))
            found.add(key)
    assert found==requested
    manifests={}
    for count,size,frames in [(300,320,base),(300,640,base),(600,320,dense),(600,640,dense)]:
        root=ROOT/f'{count}_{size}';root.mkdir(parents=True,exist_ok=True)
        for fs,suffix in [(frames,''),(test,'_holdout')]:
            for kind in ['rgb','depth']:
                (root/f'{kind}{suffix}.txt').write_text(''.join(f'{f.rgb_path.stem} ../images_{size}/{kind}/{getattr(f,kind+"_path").name}\n' for f in fs),encoding='utf-8')
            (root/f'groundtruth{suffix}.txt').write_text(''.join(f'{f.rgb_path.stem} '+' '.join(f'{v:.10f}' for v in np.r_[f.pose_c2w[:3,3],Rotation.from_matrix(f.pose_c2w[:3,:3]).as_quat()])+'\n' for f in fs),encoding='utf-8')
        scale=size/640
        intr=CameraIntrinsics(size,int(size*.75),525*scale,525*scale,319.5*scale,239.5*scale)
        write_json(root/'intrinsics.json',asdict(intr))
        loaded=load_tum_sequence(root);held=load_tum_sequence(root,suffix='_holdout')
        assert len(loaded)==len({f.depth_path.name for f in loaded})==count
        assert len(held)==90 and not ({f.depth_path.name for f in loaded}&{f.depth_path.name for f in held})
        for a,b in zip(loaded,frames):assert a.depth_path.name==b.depth_path.name and np.allclose(a.pose_c2w,b.pose_c2w,atol=1e-8)
        manifests[f'{count}_{size}']=dict(input_count=count,size=[size,int(size*.75)],intrinsics=asdict(intr),
            input_depths=[f.depth_path.name for f in frames],input_rgbs=[f.rgb_path.name for f in frames],
            holdout_depths=[f.depth_path.name for f in test],duration_seconds=float(frames[-1].rgb_path.stem)-float(frames[0].rgb_path.stem))
    assert set(manifests['300_320']['input_depths'])<set(manifests['600_320']['input_depths'])
    # Exact physical pixel correspondence across resolutions and identical old low-resolution inputs.
    for f in base+test:
        for kind in ['rgb','depth']:
            name=getattr(f,kind+'_path').name
            low=cv2.imread(str(ROOT/'images_320'/kind/name),-1)
            high=cv2.imread(str(ROOT/'images_640'/kind/name),-1)
            assert np.array_equal(low,high[::2,::2])
            assert np.array_equal(low,cv2.imread(str(getattr(f,kind+'_path')),-1))
    sha=hashlib.sha256()
    with archive.open('rb') as handle:
        for block in iter(lambda:handle.read(8*1024*1024),b''):sha.update(block)
    write_json(ROOT/'preparation.json',dict(datasets=manifests,archive_sha256=sha.hexdigest(),
        policy='Original 300 inputs and 90 external holdouts preserved. 600 inputs contain all 300 plus 300 time-uniform additional unique depths, excluding all external tests. Native 640x480 decoded from original archive; 320 uses exact decimation. Fourth 600x640 dataset only for a common F-score proxy reference.'))
    print('Prepared matched 300/600-frame and native/decimated datasets; all invariants verified.',flush=True)

if __name__=='__main__':main()
