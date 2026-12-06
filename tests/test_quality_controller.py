from pathlib import Path
import numpy as np
from rgbd_keyframes.dataset import RGBDFrame
from rgbd_keyframes.quality_controller import probe_indices,decide_stage


def test_probe_selection_excludes_duplicate_fused_depths():
    frames=[RGBDFrame(float(i),Path('rgb'),Path(f'{i//2}.png'),np.eye(4)) for i in range(20)]
    probes=probe_indices(frames,[0,6,12,19],32)
    fused={frames[i].depth_path for i in [0,6,12,19]}
    assert not (fused&{frames[i].depth_path for i in probes})
    assert len(probes)==len({frames[i].depth_path for i in probes})
    assert probe_indices(frames,list(range(20)))==[]


def test_controller_rejects_degradation_and_skips_completion_when_covered():
    cfg={'minimum_loss_improvement_m':.0005,'completion_coverage_threshold':.98}
    base={'loss_m':.03,'coverage':.9}
    assert decide_stage(base,{'loss_m':.031,'coverage':.99},cfg)==('baseline',False)
    assert decide_stage(base,{'loss_m':.0298,'coverage':.99},cfg)==('baseline',False)
    assert decide_stage(base,{'loss_m':.028,'coverage':.99},cfg)==('fine_tsdf',False)
    assert decide_stage(base,{'loss_m':.028,'coverage':.95},cfg)==('fine_tsdf',True)
