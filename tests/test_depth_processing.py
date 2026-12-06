import cv2
import numpy as np
from pathlib import Path
from rgbd_keyframes.dataset import CameraIntrinsics,RGBDFrame
from rgbd_keyframes.depth_processing import process_depths,depth_time_poses
from rgbd_keyframes.surface_reconstruction import oriented_input_cloud,prune_free_space
import open3d as o3d


def plane_frames(tmp_path):
    frames=[]
    for i,z in enumerate([.98,1.,1.02]):
        rgb=tmp_path/f'r{i}.png';depth=tmp_path/f'{i+1:.1f}.png'
        cv2.imwrite(str(rgb),np.full((12,16,3),128,np.uint8))
        d=np.full((12,16),round(z*5000),np.uint16);d[0,0]=0;cv2.imwrite(str(depth),d)
        frames.append(RGBDFrame(float(i+1),rgb,depth,np.eye(4)))
    return frames,CameraIntrinsics(16,12,16.,16.,7.5,5.5)


def test_filters_use_selected_only_and_preserve_missing(tmp_path):
    frames,intr=plane_frames(tmp_path)
    frames.append(RGBDFrame(4,Path('missing_rgb'),Path('missing_depth'),np.eye(4)))
    for mode in ['median','bilateral','temporal','temporal_median']:
        output=process_depths(frames,[0,1,2],intr,mode)
        assert set(output)=={0,1,2}
        assert all(d.dtype==np.uint16 and d[0,0]==0 for d in output.values())
        if mode.startswith('temporal'):
            assert abs(float(output[0][5,5])/5000-1.)<.02
            assert abs(float(output[2][5,5])/5000-1.)<.02


def test_depth_pose_interpolation_is_not_nearest_rgb_time(tmp_path):
    gt=tmp_path/'gt.txt';gt.write_text('0 0 0 0 0 0 0 1\n2 2 0 0 0 0 0 1\n')
    frame=RGBDFrame(0.,Path('rgb'),Path('1.0.png'),np.eye(4))
    corrected=depth_time_poses([frame],gt)[0]
    assert corrected.timestamp==1. and np.allclose(corrected.pose_c2w[:3,3],[1,0,0])
    assert np.allclose(frame.pose_c2w,np.eye(4))


def test_oriented_normals_and_free_space_rejection(tmp_path):
    frames,intr=plane_frames(tmp_path)
    cloud=oriented_input_cloud(frames,[1],intr,voxel=.01)
    assert len(cloud.points)>0 and np.all(np.asarray(cloud.normals)[:,2]<-.99)
    mesh=o3d.geometry.TriangleMesh()
    mesh.vertices=o3d.utility.Vector3dVector([[-.1,-.1,1],[.1,-.1,1],[0,.1,1],[-.1,-.1,.5],[.1,-.1,.5],[0,.1,.5]])
    mesh.triangles=o3d.utility.Vector3iVector([[0,1,2],[3,4,5]])
    kept,diagnostics=prune_free_space(mesh,frames,[1],intr)
    assert len(kept.triangles)==1 and diagnostics['free_space_rejected']==3
    assert np.allclose(np.asarray(kept.vertices)[:,2],1.)
