import cv2
import numpy as np
import open3d as o3d

from rgbd_keyframes.dataset import CameraIntrinsics, RGBDFrame
from rgbd_keyframes.metrics import per_view_metrics,block_comparison


def test_raycast_depth_uses_camera_z_and_counts_missing_coverage(tmp_path):
    depth=np.full((6,8),10000,dtype=np.uint16);depth[0,0]=0
    path=tmp_path/'depth.png';cv2.imwrite(str(path),depth)
    intr=CameraIntrinsics(8,6,4,4,3.5,2.5)
    frame=RGBDFrame(0,path,path,np.eye(4))
    mesh=o3d.geometry.TriangleMesh()
    mesh.vertices=o3d.utility.Vector3dVector([[-3,-3,2],[3,-3,2],[3,3,2],[-3,3,2]])
    mesh.triangles=o3d.utility.Vector3iVector([[0,1,2],[0,2,3]])
    result,views=per_view_metrics(mesh,[frame],intr,stride=1)
    assert views[0]['valid']==47
    assert result['holdout_coverage']==1
    assert result['holdout_within_5cm']==1
    assert result['holdout_mae_m']<1e-5
    mesh.translate([0,0,.1])
    shifted,_=per_view_metrics(mesh,[frame],intr,stride=1)
    assert np.isclose(shifted['holdout_mae_m'],.1,atol=1e-5)
    assert shifted['holdout_within_5cm']==0
    audit,views=per_view_metrics(mesh,[frame],intr,stride=1)
    assert views[0]['valid']==47
    for key in ['holdout_coverage','holdout_within_5cm','holdout_mae_m']:
        assert np.isclose(audit[key],shifted[key],atol=1e-7)
    assert np.isclose(audit['clipped_mae_with_missing_m'],.1,atol=1e-6)
    # Shrinking the plane removes predictions: those pixels must fail, and
    # receive the full 10 cm clipped penalty rather than disappear from MAE.
    mesh.scale(.1,center=np.array([0.,0.,2.1]))
    partial,views=per_view_metrics(mesh,[frame],intr,stride=1)
    assert partial['holdout_coverage']<1
    assert partial['holdout_within_5cm']==0
    assert np.isclose(partial['clipped_mae_with_missing_m'],.1,atol=1e-6)


def test_paired_intervals_with_two_views_have_no_empty_blocks():
    base=[dict(timestamp=float(i),valid=10,close_5=5) for i in range(2)]
    new=[dict(timestamp=float(i),valid=10,close_5=6) for i in range(2)]
    result=block_comparison(new,base)
    assert result['delta_pp']==10.
    assert np.allclose(result['temporal_block_bootstrap_95_pp'],[10.,10.])
