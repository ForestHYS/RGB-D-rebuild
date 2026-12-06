import cv2
import numpy as np
import open3d as o3d

from rgbd_keyframes.dataset import CameraIntrinsics, RGBDFrame
from run_tum_experiments import holdout_depth_metrics


def test_raycast_depth_uses_camera_z_and_counts_missing_coverage(tmp_path):
    depth=np.full((6,8),10000,dtype=np.uint16);depth[0,0]=0
    path=tmp_path/'depth.png';cv2.imwrite(str(path),depth)
    intr=CameraIntrinsics(8,6,4,4,3.5,2.5)
    frame=RGBDFrame(0,path,path,np.eye(4))
    mesh=o3d.geometry.TriangleMesh()
    mesh.vertices=o3d.utility.Vector3dVector([[-3,-3,2],[3,-3,2],[3,3,2],[-3,3,2]])
    mesh.triangles=o3d.utility.Vector3iVector([[0,1,2],[0,2,3]])
    result=holdout_depth_metrics(mesh,[frame],intr,stride=1)
    assert result['holdout_valid_pixels']==47
    assert result['holdout_coverage']==1
    assert result['holdout_within_5cm']==1
    assert result['holdout_mae_m']<1e-5
    mesh.translate([0,0,.1])
    shifted=holdout_depth_metrics(mesh,[frame],intr,stride=1)
    assert np.isclose(shifted['holdout_mae_m'],.1,atol=1e-5)
    assert shifted['holdout_within_5cm']==0
