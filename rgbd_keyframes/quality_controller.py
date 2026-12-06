"""Input-only quality checks decide whether to keep a costlier reconstruction.

    All probes are unselected candidate inputs, never external evaluation views.
    This deterministic controller needs no trained model or language-model API.
"""
from pathlib import Path
import json
from time import perf_counter
import cv2
import numpy as np
import open3d as o3d
from .reconstruction import reconstruct_tsdf
from .surface_reconstruction import supported_poisson


def probe_indices(frames,selected,count=32):
    excluded={frames[i].depth_path for i in selected};seen=set(excluded);remaining=[]
    for i,f in enumerate(frames):
        if f.depth_path not in seen:remaining.append(i);seen.add(f.depth_path)
    if not remaining:return []
    return [remaining[j] for j in np.rint(np.linspace(0,len(remaining)-1,min(count,len(remaining)))).astype(int)]


def score_probes(mesh,frames,intr,stride=8):
    scene=o3d.t.geometry.RaycastingScene(nthreads=6);scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    v,u=np.mgrid[0:intr.height:stride,0:intr.width:stride]
    camera=np.stack(((u-intr.cx)/intr.fx,(v-intr.cy)/intr.fy,np.ones_like(u)),-1).reshape(-1,3)
    valid_count=covered_count=0;error_sum=0.
    for f in frames:
        truth=cv2.imread(str(f.depth_path),-1)[::stride,::stride].astype(float).ravel()/5000
        valid=(truth>.05)&(truth<4.);direction=camera@f.pose_c2w[:3,:3].T
        rays=np.ascontiguousarray(np.c_[np.broadcast_to(f.pose_c2w[:3,3],direction.shape),direction],dtype=np.float32)
        pred=scene.cast_rays(o3d.core.Tensor(rays),nthreads=6)['t_hit'].numpy()
        covered=valid&np.isfinite(pred)&(pred>.05)
        valid_count+=int(valid.sum());covered_count+=int(covered.sum())
        error_sum+=float(np.minimum(np.abs(pred[covered]-truth[covered]),.10).sum())+.10*int((valid&~covered).sum())
    return dict(loss_m=error_sum/max(valid_count,1),coverage=covered_count/max(valid_count,1),valid_pixels=valid_count)


def decide_stage(baseline,fine,config):
    if fine['loss_m']>baseline['loss_m']-config['minimum_loss_improvement_m']:
        return 'baseline',False
    return 'fine_tsdf',fine['coverage']<config['completion_coverage_threshold']


def reconstruct_controlled(frames,indices,intr,reconstruction_config=None,controller_config=None):
    root=Path(__file__).resolve().parent.parent/'experiments'
    rc=reconstruction_config or json.loads((root/'reconstruction_frozen.json').read_text())
    cc=controller_config or json.loads((root/'controller_frozen.json').read_text())
    probes=probe_indices(frames,indices,cc['input_probe_frames'])
    start=perf_counter();baseline=reconstruct_tsdf(frames,indices,intr,**rc['baseline'])
    if not probes:
        return baseline.mesh,dict(selected_stage='baseline',reason='No unselected input observations for quality checks',total_seconds=perf_counter()-start,probes=[])
    test=[frames[i] for i in probes]
    baseline_score=score_probes(baseline.mesh,test,intr,cc['probe_pixel_stride'])
    fine=reconstruct_tsdf(frames,indices,intr,**rc['fine_tsdf'])
    fine_score=score_probes(fine.mesh,test,intr,cc['probe_pixel_stride'])
    chosen,attempt_completion=decide_stage(baseline_score,fine_score,cc)
    mesh=baseline.mesh if chosen=='baseline' else fine.mesh
    scores={'baseline':baseline_score,'fine_tsdf':fine_score}
    if attempt_completion:
        completed=supported_poisson(fine.point_cloud,depth=rc['surface']['poisson_depth'],support=rc['surface']['max_support_distance_m'])
        score=score_probes(completed,test,intr,cc['probe_pixel_stride']);scores['completed']=score
        if score['loss_m']<=fine_score['loss_m']-cc['minimum_loss_improvement_m']:
            mesh=completed;chosen='completed'
    return mesh,dict(selected_stage=chosen,attempted_completion=attempt_completion,probes=probes,scores=scores,
        total_seconds=perf_counter()-start,policy='All probes are unfused input frames; external holdouts are never read.')
