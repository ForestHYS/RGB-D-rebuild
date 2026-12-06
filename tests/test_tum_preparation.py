import json
from dataclasses import asdict

import numpy as np
import pytest

from generate_demo import generate
from prepare_tum import evenly_spaced_indices
from rgbd_keyframes.dataset import CameraIntrinsics, inspect_sequence, load_tum_sequence


def test_sampling_covers_whole_trajectory():
    indices = evenly_spaced_indices(1400, 300)
    assert len(indices) == len(set(indices)) == 300
    assert indices[0] == 0 and indices[-1] == 1399
    assert max(np.diff(indices)) - min(np.diff(indices)) <= 1
    assert evenly_spaced_indices(12, 300) == list(range(12))


def test_explicit_calibration_and_holdout(tmp_path):
    generate(tmp_path, frames=8, width=80, height=60)
    frames = load_tum_sequence(tmp_path)
    intr = CameraIntrinsics(80, 60, 65.625, 65.625, 39.9375, 29.9375)
    (tmp_path / 'intrinsics.json').write_text(json.dumps(asdict(intr)))
    assert inspect_sequence(tmp_path, frames) == intr
    for name in ['rgb', 'depth', 'groundtruth']:
        lines = (tmp_path / f'{name}.txt').read_text().splitlines()
        (tmp_path / f'{name}_holdout.txt').write_text('\n'.join([lines[0], lines[2], lines[-1]]) + '\n')
    heldout = load_tum_sequence(tmp_path, suffix='_holdout')
    assert len(heldout) == 2
    assert heldout[-1].rgb_path == frames[-1].rgb_path
    wrong = asdict(intr); wrong['width'] = 160
    (tmp_path / 'intrinsics.json').write_text(json.dumps(wrong))
    with pytest.raises(ValueError, match='dimensions'):
        inspect_sequence(tmp_path, frames)
