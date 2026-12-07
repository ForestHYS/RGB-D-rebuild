"""Download official TUM sequences and prepare full-trajectory RGB-D subsets."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import requests

from rgbd_keyframes.dataset import CameraIntrinsics, load_tum_sequence

SOURCES = {
    'desk': ('https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz', 344011403),
    'room': ('https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_room.tgz', 782381450),
    'desk2': ('https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk2.tgz', 349445005),
}


def evenly_spaced_indices(total: int, count: int) -> list[int]:
    if total < 2 or count < 2:
        raise ValueError('At least two frames are needed to cover a trajectory')
    return np.rint(np.linspace(0, total - 1, min(total, count))).astype(int).tolist()


def download(name: str, dest: Path, archive_name: str = None, workers: int = 4) -> Path:
    url, expected = SOURCES[name]
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / (archive_name or f'rgbd_dataset_freiburg1_{name}.tgz')
    if path.exists() and path.stat().st_size == expected:
        return path
    partial = path.with_suffix('.tgz.part')
    # Range support allows several modest parallel transfers on the official server.
    offset = partial.stat().st_size if partial.exists() else 0
    chunk_size = 16 * 1024 * 1024
    ranges = [(start, min(start + chunk_size, expected) - 1) for start in range(offset, expected, chunk_size)]

    def fetch_range(bounds):
        start, end = bounds
        piece = dest / f'{path.name}.{start}-{end}.chunk'
        for attempt in range(5):
            written = piece.stat().st_size if piece.exists() else 0
            if written == end - start + 1:
                return piece
            try:
                with requests.get(url, headers={'Range': f'bytes={start + written}-{end}'}, stream=True, timeout=(30, 60)) as response:
                    response.raise_for_status()
                    if response.status_code != 206 or not response.headers.get('Content-Range', '').startswith(f'bytes {start + written}-{end}/'):
                        raise OSError('Server did not return the requested byte range')
                    with piece.open('ab') as handle:
                        for block in response.iter_content(1024 * 1024):
                            handle.write(block)
                if piece.stat().st_size != end - start + 1:
                    raise OSError('Incomplete byte range')
                return piece
            except (OSError, requests.RequestException) as error:
                print(f'{name} range {start}: retry {attempt + 1} {type(error).__name__}', flush=True)
                if attempt == 4:
                    raise
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(fetch_range, item):item for item in ranges}
        done_bytes = offset
        for job in as_completed(jobs):
            piece = job.result();done_bytes += piece.stat().st_size
            print(f'{name}: {done_bytes / 1e6:.0f}/{expected / 1e6:.0f} MB downloaded', flush=True)
    with partial.open('ab') as handle:
        for start, end in ranges:
            piece = dest / f'{path.name}.{start}-{end}.chunk'
            with piece.open('rb') as source:
                shutil.copyfileobj(source, handle, length=1024 * 1024)
    if partial.stat().st_size != expected:
        raise OSError('Assembled archive has unexpected size')
    partial.replace(path)
    for start, end in ranges:
        (dest / f'{path.name}.{start}-{end}.chunk').unlink()
    return path


def prepare(name: str, root: Path, frame_count: int, holdout_count: int) -> dict:
    archive = download(name, root / 'downloads')
    sequence = f'rgbd_dataset_freiburg1_{name}'
    metadata = root / 'metadata' / sequence
    metadata.mkdir(parents=True, exist_ok=True)
    # Extract text records first. Only named regular files are ever read.
    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar:
            rel = PurePosixPath(member.name)
            if not member.isfile() or '..' in rel.parts:
                continue
            if rel.name in ['rgb.txt', 'depth.txt', 'groundtruth.txt']:
                with tar.extractfile(member) as src, (metadata / rel.name).open('wb') as out:
                    shutil.copyfileobj(src, out)
    original = load_tum_sequence(metadata)
    frames=[];seen=set()
    for frame in original:
        if frame.depth_path.name not in seen:frames.append(frame);seen.add(frame.depth_path.name)
    selected = evenly_spaced_indices(len(frames), frame_count)
    input_depths = {frames[i].depth_path for i in selected}
    selected_set = set(selected)
    remaining = [i for i in range(len(frames)) if i not in selected_set and frames[i].depth_path not in input_depths]
    holdout = [remaining[i] for i in evenly_spaced_indices(len(remaining), holdout_count)]
    if len({frames[i].depth_path for i in holdout}) != len(holdout):
        raise ValueError('Held-out observations contain duplicate depth images')
    used = sorted(selected + holdout)
    output = root / f'{sequence}_320'
    for sub in ['rgb', 'depth']:
        (output / sub).mkdir(parents=True, exist_ok=True)
    lookup = {}
    for i in used:
        for attr, kind in [('rgb_path', 'rgb'), ('depth_path', 'depth')]:
            file = getattr(frames[i], attr)
            lookup[(kind, file.name)] = output / kind / file.name
    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar:
            rel = PurePosixPath(member.name)
            if not member.isfile() or '..' in rel.parts or len(rel.parts) < 2:
                continue
            key = (rel.parts[-2], rel.name)
            if key not in lookup:
                continue
            raw = np.frombuffer(tar.extractfile(member).read(), dtype=np.uint8)
            im = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
            if im is None or im.shape[:2] != (480, 640):
                raise ValueError(f'Unexpected image: {member.name}')
            # Exact 2:1 decimation preserves RGB/depth pixel alignment and uint16 depths.
            # No averaging across foreground/background depth discontinuities.
            cv2.imwrite(str(lookup[key]), np.ascontiguousarray(im[::2, ::2]))
    rows = []
    from scipy.spatial.transform import Rotation
    for i in used:
        f = frames[i]
        t = f.pose_c2w[:3, 3]
        q = Rotation.from_matrix(f.pose_c2w[:3, :3]).as_quat()
        rows.append((i, f, ' '.join(f'{x:.10f}' for x in np.r_[t, q])))
    for indices, suffix in [(set(selected), ''), (set(holdout), '_holdout')]:
        chosen = [(i, f, pose) for i, f, pose in rows if i in indices]
        for kind in ['rgb', 'depth']:
            (output / f'{kind}{suffix}.txt').write_text('# timestamp filename\n' + ''.join(
                f'{f.rgb_path.stem} {kind}/{getattr(f, kind + "_path").name}\n' for _, f, _ in chosen), encoding='utf-8')
        (output / f'groundtruth{suffix}.txt').write_text('# timestamp tx ty tz qx qy qz qw\n' + ''.join(
            f'{f.rgb_path.stem} {pose}\n' for _, f, pose in chosen), encoding='utf-8')
    # Official TUM recommendation for pre-registered RGB-D without undistortion.
    intr = CameraIntrinsics(320, 240, 525 / 2, 525 / 2, 319.5 / 2, 239.5 / 2)
    (output / 'intrinsics.json').write_text(json.dumps(asdict(intr), indent=2), encoding='utf-8')
    sha = hashlib.sha256()
    with archive.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            sha.update(block)
    manifest = {
        'sequence': name, 'source_url': SOURCES[name][0], 'archive_bytes': archive.stat().st_size,
        'archive_sha256': sha.hexdigest(), 'synchronized_available': len(frames),
        'input_count': len(selected), 'holdout_count': len(holdout),
        'input_original_indices': selected, 'holdout_original_indices': holdout,
        'first_timestamp': frames[selected[0]].timestamp, 'last_timestamp': frames[selected[-1]].timestamp,
        'duration_seconds': frames[selected[-1]].timestamp - frames[selected[0]].timestamp,
        'resize': 'RGB and uint16 depth both exact [::2, ::2] decimation',
        'intrinsics': asdict(intr), 'depth_scale': 5000, 'max_association_delta_s': .03,
        'pose_source': 'TUM motion-capture groundtruth, nearest within 0.03 seconds',
        'calibration_source': 'https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats',
    }
    (output / 'preparation.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'{name}: prepared {len(selected)} input + {len(holdout)} held-out frames at {output}', flush=True)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sequences', nargs='+', choices=list(SOURCES), default=['desk', 'room'])
    p.add_argument('--root', type=Path, default=Path('data/tum'))
    p.add_argument('--frames', type=int, default=300)
    p.add_argument('--holdout', type=int, default=90)
    a = p.parse_args()
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(prepare, name, a.root, a.frames, a.holdout) for name in a.sequences]
        for job in jobs:
            job.result()


if __name__ == '__main__':
    main()
