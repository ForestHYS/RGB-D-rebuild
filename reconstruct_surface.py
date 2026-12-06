"""CPU reconstruction with a fixed frame budget and supported surface completion."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import numpy as np
import open3d as o3d
from rgbd_keyframes.dataset import load_tum_sequence,inspect_sequence
from rgbd_keyframes.selection import SelectionConfig,select_uniform,select_adaptive
from rgbd_keyframes.coverage_selection import select_surface_coverage
from rgbd_keyframes.reconstruction import reconstruct_tsdf
from rgbd_keyframes.surface_reconstruction import supported_poisson
from rgbd_keyframes.quality_controller import reconstruct_controlled
from run_tum_experiments import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--budget-ratio',type=float,default=.15)
    p.add_argument('--max-input-frames',type=int,default=300)
    p.add_argument('--selection',choices=['uniform','adaptive','surface_coverage'],default='uniform')
    p.add_argument('--save-intermediate',action='store_true')
    p.add_argument('--surface-mode',choices=['controlled','fine_tsdf','completed'],default='controlled',
        help='controlled checks unfused input views; fixed modes reproduce the ablation')
    a=p.parse_args()
    if not 0<a.budget_ratio<=1 or a.max_input_frames<2:raise ValueError('Invalid budget or input frame limit')
    frozen=json.loads((Path(__file__).parent/'experiments/reconstruction_frozen.json').read_text())
    all_frames=load_tum_sequence(a.data)
    input_ids=np.rint(np.linspace(0,len(all_frames)-1,min(len(all_frames),a.max_input_frames))).astype(int).tolist()
    frames=[all_frames[i] for i in input_ids];intr=inspect_sequence(a.data,frames);cfg=SelectionConfig(budget_ratio=a.budget_ratio)
    selectors={'uniform':lambda:select_uniform(frames,cfg),'adaptive':lambda:select_adaptive(frames,intr,cfg),
        'surface_coverage':lambda:select_surface_coverage(frames,intr,cfg)}
    t=perf_counter();ids,_=selectors[a.selection]();selection_time=perf_counter()-t
    diagnostics=None
    if a.surface_mode=='controlled':
        mesh,diagnostics=reconstruct_controlled(frames,ids,intr)
        backend_time=diagnostics['total_seconds'];tsdf_time=surface_time=None
    else:
        result=reconstruct_tsdf(frames,ids,intr,**frozen['fine_tsdf'])
        if a.surface_mode=='completed':
            t=perf_counter();mesh=supported_poisson(result.point_cloud,depth=frozen['surface']['poisson_depth'],support=frozen['surface']['max_support_distance_m']);surface_time=perf_counter()-t
        else:mesh=result.mesh;surface_time=0.
        tsdf_time=result.elapsed_seconds;backend_time=tsdf_time+surface_time
    a.output.mkdir(parents=True,exist_ok=True)
    if not o3d.io.write_triangle_mesh(str(a.output/'mesh.ply'),mesh):raise IOError('Mesh export failed')
    o3d.utility.random.seed(20261207)
    cloud=mesh.sample_points_uniformly(number_of_points=150000)
    o3d.io.write_point_cloud(str(a.output/'point_cloud.ply'),cloud)
    if diagnostics is not None:write_json(a.output/'input_quality_checks.json',diagnostics)
    if a.save_intermediate and a.surface_mode!='controlled':
        o3d.io.write_triangle_mesh(str(a.output/'tsdf_mesh.ply'),result.mesh)
        o3d.io.write_point_cloud(str(a.output/'tsdf_point_cloud.ply'),result.point_cloud)
    write_json(a.output/'run.json',dict(data=str(a.data.resolve()),input_frames=len(frames),selected_frames=len(ids),
        input_original_indices=input_ids,selected_input_indices=ids,selected_original_indices=[input_ids[i] for i in ids],
        selection=a.selection,surface_mode=a.surface_mode,selection_config=asdict(cfg),intrinsics=asdict(intr),reconstruction_config=frozen,
        selection_seconds=selection_time,tsdf_seconds=tsdf_time,surface_seconds=surface_time,
        total_seconds=selection_time+backend_time,controller=diagnostics,
        note='No holdout data used. Pipeline quality gains are reconstruction gains; selection-specific benefit must be evaluated separately.'))
    print(f'Saved {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles from {len(ids)}/{len(frames)} input frames to {a.output}',flush=True)

if __name__=='__main__':main()
