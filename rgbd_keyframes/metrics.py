"""Depth validation and shared-reference mesh metrics for the two retained pipelines."""
import cv2
import numpy as np
import open3d as o3d
from .evaluation import compare_point_clouds,metrics_dict

def per_view_metrics(mesh,frames,intr,stride=4):
    scene=o3d.t.geometry.RaycastingScene(nthreads=6)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    v,u=np.mgrid[0:intr.height:stride,0:intr.width:stride]
    camera=np.stack(((u-intr.cx)/intr.fx,(v-intr.cy)/intr.fy,np.ones_like(u)),-1).reshape(-1,3)
    rows=[]
    for frame in frames:
        truth=cv2.imread(str(frame.depth_path),-1)[::stride,::stride].astype(np.float32).ravel()/5000
        valid=(truth>.05)&(truth<4.)
        directions=camera@frame.pose_c2w[:3,:3].T
        rays=np.ascontiguousarray(np.c_[np.broadcast_to(frame.pose_c2w[:3,3],directions.shape),directions],dtype=np.float32)
        prediction=scene.cast_rays(o3d.core.Tensor(rays),nthreads=6)['t_hit'].numpy()
        covered=valid&np.isfinite(prediction)&(prediction>.05)
        errors=np.abs(prediction[covered]-truth[covered])
        row=dict(timestamp=frame.timestamp,valid=int(valid.sum()),covered=int(covered.sum()),
            error_sum=float(errors.sum()),clipped_error_sum=float(np.minimum(errors,.10).sum()+.10*(valid.sum()-covered.sum())))
        for cm in [2,5,10]:row[f'close_{cm}']=int((errors<cm/100).sum())
        rows.append(row)
    valid=sum(r['valid'] for r in rows);covered=sum(r['covered'] for r in rows)
    metrics=dict(holdout_frames=len(rows),holdout_coverage=covered/valid,
        holdout_mae_m=sum(r['error_sum'] for r in rows)/covered,
        clipped_mae_with_missing_m=sum(r['clipped_error_sum'] for r in rows)/valid)
    for cm in [2,5,10]:metrics[f'holdout_within_{cm}cm']=sum(r[f'close_{cm}'] for r in rows)/valid
    return metrics,rows


def block_comparison(candidate,base):
    assert [r['timestamp'] for r in candidate]==[r['timestamp'] for r in base]
    delta=np.array([c['close_5']-b['close_5'] for c,b in zip(candidate,base)])
    valid=np.array([c['valid'] for c in candidate]);assert np.array_equal(valid,[r['valid'] for r in base])
    if not len(valid) or valid.sum()==0:
        raise ValueError('Need evaluation observations with valid depth pixels')
    # Up to twelve nonempty temporal blocks; identical to the prior 90-view protocol.
    blocks=np.array_split(np.arange(len(valid)),min(12,len(valid)))
    sums=np.array([[delta[b].sum(),valid[b].sum()] for b in blocks])
    sums=sums[sums[:,1]>0]
    draws=np.random.default_rng(20261207).integers(0,len(sums),size=(4000,len(sums)))
    values=sums[draws].sum(axis=1);boot=100*values[:,0]/values[:,1]
    return dict(delta_pp=float(100*delta.sum()/valid.sum()),
        temporal_block_bootstrap_95_pp=np.quantile(boot,[.025,.975]).tolist(),
        improved_views=int((delta>0).sum()),worse_views=int((delta<0).sum()),
        per_block_delta_pp=(100*sums[:,0]/sums[:,1]).tolist(),
        note='Descriptive paired temporal-block bootstrap, not independent-scene significance.')


def compare_pixels(first,second,frames,intr,stride=4):
    scenes=[]
    for mesh in [first,second]:
        scene=o3d.t.geometry.RaycastingScene(nthreads=6);scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh));scenes.append(scene)
    v,u=np.mgrid[0:intr.height:stride,0:intr.width:stride]
    camera=np.stack(((u-intr.cx)/intr.fx,(v-intr.cy)/intr.fy,np.ones_like(u)),-1).reshape(-1,3)
    counts=dict(valid=0,common=0,new_coverage=0,new_correct=0,lost_coverage=0,good_to_bad=0,bad_to_good=0)
    base_error=new_error=0.
    for f in frames:
        truth=cv2.imread(str(f.depth_path),-1)[::stride,::stride].astype(float).ravel()/5000
        valid=(truth>.05)&(truth<4.)
        direction=camera@f.pose_c2w[:3,:3].T;rays=np.ascontiguousarray(np.c_[np.broadcast_to(f.pose_c2w[:3,3],direction.shape),direction],dtype=np.float32)
        p=[s.cast_rays(o3d.core.Tensor(rays),nthreads=6)['t_hit'].numpy() for s in scenes]
        covered=[valid&np.isfinite(x)&(x>.05) for x in p]
        good=[covered[i]&(np.abs(p[i]-truth)<.05) for i in range(2)]
        common=covered[0]&covered[1];new=covered[1]&~covered[0]
        counts['valid']+=int(valid.sum());counts['common']+=int(common.sum())
        counts['new_coverage']+=int(new.sum());counts['new_correct']+=int((new&good[1]).sum())
        counts['lost_coverage']+=int((covered[0]&~covered[1]).sum())
        counts['good_to_bad']+=int((good[0]&~good[1]).sum());counts['bad_to_good']+=int((~good[0]&good[1]).sum())
        base_error+=float(np.abs(p[0][common]-truth[common]).sum());new_error+=float(np.abs(p[1][common]-truth[common]).sum())
    return dict(**counts,common_mae_baseline_m=base_error/max(counts['common'],1),common_mae_completed_m=new_error/max(counts['common'],1),
        new_coverage_correct_fraction=counts['new_correct']/max(counts['new_coverage'],1),
        note='Common-pixel MAE isolates already observed regions; new coverage correctness explicitly includes completion errors.')



def mesh_proxy_metrics(mesh,reference):
    o3d.utility.random.seed(20261207)
    cloud=mesh.sample_points_uniformly(number_of_points=150000)
    return metrics_dict(compare_point_clouds(cloud,reference))
