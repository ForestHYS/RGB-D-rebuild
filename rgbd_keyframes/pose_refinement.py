"""Conservative input-only point-to-plane refinement against an initial TSDF."""
from dataclasses import replace
import cv2
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation
from .reconstruction import reconstruct_tsdf,to_open3d_intrinsics


def refine_selected_poses(frames,indices,intr,strength=.5):
    initial=reconstruct_tsdf(frames,indices,intr,voxel_length=.03,sdf_trunc=.09)
    target=initial.point_cloud.voxel_down_sample(.02)
    target.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=.08,max_nn=30))
    result=list(frames);diagnostics=[];camera=to_open3d_intrinsics(intr)
    estimation=o3d.pipelines.registration.TransformationEstimationPointToPlane(
        o3d.pipelines.registration.TukeyLoss(k=.03))
    for i in indices:
        depth=cv2.imread(str(frames[i].depth_path),-1)
        source=o3d.geometry.PointCloud.create_from_depth_image(o3d.geometry.Image(depth),camera,
            depth_scale=5000.,depth_trunc=4.,stride=2).voxel_down_sample(.02)
        source.transform(frames[i].pose_c2w)
        registration=o3d.pipelines.registration.registration_icp(source,target,.06,np.eye(4),estimation,
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=20))
        pose=registration.transformation@frames[i].pose_c2w
        movement=pose[:3,3]-frames[i].pose_c2w[:3,3]
        rotation=Rotation.from_matrix(pose[:3,:3]@frames[i].pose_c2w[:3,:3].T).as_rotvec()
        # Small corrections only. Global position is anchored by the fixed
        # initial map and conservative absolute camera-motion limits.
        factor=min(strength,.03/max(np.linalg.norm(movement),1e-12),np.deg2rad(1.5)/max(np.linalg.norm(rotation),1e-12))
        if registration.fitness<.5:factor=0.
        adjusted=frames[i].pose_c2w.copy()
        adjusted[:3,3]+=factor*movement
        adjusted[:3,:3]=Rotation.from_rotvec(factor*rotation).as_matrix()@frames[i].pose_c2w[:3,:3]
        result[i]=replace(frames[i],pose_c2w=adjusted)
        diagnostics.append(dict(index=i,fitness=registration.fitness,inlier_rmse=registration.inlier_rmse,
            translation_m=float(factor*np.linalg.norm(movement)),rotation_deg=float(np.rad2deg(factor*np.linalg.norm(rotation))),
            pose_c2w=adjusted.tolist()))
    return result,diagnostics
