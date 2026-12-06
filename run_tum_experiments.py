"""Reproducible real-sequence budget, ablation, holdout and timing experiments."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import open3d as o3d
import psutil

from rgbd_keyframes.dataset import inspect_sequence, load_tum_sequence
from rgbd_keyframes.evaluation import compare_point_clouds, metrics_dict
from rgbd_keyframes.reconstruction import reconstruct_tsdf, save_reconstruction
from rgbd_keyframes.selection import SelectionConfig, scores_to_dicts, select_adaptive, select_motion, select_uniform


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')


def holdout_depth_metrics(mesh, frames, intr, stride=4):
    """Raycast untouched RGB-D views; t_hit is camera Z for unnormalized rays."""
    if not len(mesh.triangles):
        return {'holdout_coverage': 0., 'holdout_within_5cm': 0., 'holdout_mae_m': None}
    scene = o3d.t.geometry.RaycastingScene(nthreads=6)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    v, u = np.mgrid[0:intr.height:stride, 0:intr.width:stride]
    rays_camera = np.stack(((u-intr.cx)/intr.fx, (v-intr.cy)/intr.fy, np.ones_like(u)), -1).reshape(-1,3)
    count_valid = count_covered = count_close = 0
    errors = []
    for frame in frames:
        truth = cv2.imread(str(frame.depth_path), -1)[::stride, ::stride].astype(np.float32).ravel()/5000
        valid = (truth > .05) & (truth < 4.)
        directions = rays_camera @ frame.pose_c2w[:3,:3].T
        origin = np.broadcast_to(frame.pose_c2w[:3,3], directions.shape)
        rays = np.ascontiguousarray(np.c_[origin,directions],dtype=np.float32)
        prediction = scene.cast_rays(o3d.core.Tensor(rays), nthreads=6)['t_hit'].numpy()
        covered = valid & np.isfinite(prediction) & (prediction > .05)
        err = np.abs(prediction[covered]-truth[covered])
        errors.append(err)
        count_valid += int(valid.sum());count_covered += int(covered.sum());count_close += int((err < .05).sum())
    all_errors = np.concatenate(errors)
    return {'holdout_frames':len(frames),'holdout_pixel_stride':stride,'holdout_valid_pixels':count_valid,
            'holdout_coverage':count_covered/max(count_valid,1),
            'holdout_within_5cm':count_close/max(count_valid,1),
            'holdout_mae_m':float(np.mean(all_errors)) if len(all_errors) else None,
            'holdout_median_m':float(np.median(all_errors)) if len(all_errors) else None}


def config_without(cfg, field, remove_gate=False):
    values={f:getattr(cfg,f) for f in ['weight_motion','weight_novelty','weight_quality']}
    values[field]=0.
    total=sum(values.values())
    values={k:v/total for k,v in values.items()}
    if remove_gate:values.update(min_blur=0.,min_valid_depth=0.)
    return replace(cfg,**values)


def load_old_selector(root):
    old_path=root/'tmp'/'selection_before_tum.py'
    old_path.parent.mkdir(exist_ok=True)
    old_path.write_bytes(subprocess.check_output(['git','show','40e586d:rgbd_keyframes/selection.py'],cwd=root))
    name='rgbd_keyframes.selection_before_tum'
    spec=importlib.util.spec_from_file_location(name,old_path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module


def experiment(name, args):
    path=args.data/f'rgbd_dataset_freiburg1_{name}_320'
    frames=load_tum_sequence(path);heldout=load_tum_sequence(path,suffix='_holdout');intr=inspect_sequence(path,frames)
    assert not ({x.depth_path for x in frames}&{x.depth_path for x in heldout}), 'Depth leakage into held-out views'
    out=args.output/name;out.mkdir(parents=True,exist_ok=True)
    config=SelectionConfig(budget_ratio=.15)
    params={'voxel_length':.03,'sdf_trunc':.09,'depth_trunc':4.}
    manifest={'sequence':name,'input_frames':len(frames),'holdout_frames':len(heldout),
              'intrinsics':asdict(intr),'selection':asdict(config),'reconstruction':params,
              'pointcloud_eval_voxel':.03,'reference':'all 300 prepared input frames; proxy, not geometry ground truth',
              'preparation':json.loads((path/'preparation.json').read_text()),
              'environment':{'python':sys.version,'platform':platform.platform(),'processor':platform.processor(),
                 'cpu_logical':psutil.cpu_count(),'memory_gb':psutil.virtual_memory().total/1024**3,
                 'numpy':np.__version__,'open3d':o3d.__version__,'opencv':cv2.__version__,
                 'OMP_NUM_THREADS':os.environ.get('OMP_NUM_THREADS'),'OPENBLAS_NUM_THREADS':os.environ.get('OPENBLAS_NUM_THREADS')},
              'weight_normalization':'remaining scoring weights are renormalized to sum 1 in ablations',
              'holdout_protocol':'40 disjoint depth frames across trajectory, stride 4 rays, observed depth 0.05..4 m; MAE only on covered pixels; coverage and within-5cm use all valid observed pixels'}
    write_json(out/'run_config.json',manifest)
    # Rebuild reference once, then reuse its exact point cloud for every comparison.
    all_result=reconstruct_tsdf(frames,list(range(len(frames))),intr,**params)
    save_reconstruction(all_result,out/'all')
    reference=all_result.point_cloud
    all_row={'sequence':name,'kind':'reference','method':'all','budget':1.,'selected_frames':len(frames),
             'selection_seconds':0.,'reconstruction_seconds':all_result.elapsed_seconds,
             **metrics_dict(compare_point_clouds(reference,reference)),
             **holdout_depth_metrics(all_result.mesh,heldout,intr)}
    write_json(out/'all'/'metrics.json',all_row)
    print(f'{name} all: {len(reference.points)} points, {all_result.elapsed_seconds:.2f}s, holdout={all_row["holdout_within_5cm"]:.3f}',flush=True)
    rows=[]

    def run(method,cfg,kind='budget',seed=None,folder=None):
        start=perf_counter()
        if method=='uniform':indices,records=select_uniform(frames,cfg)
        elif method=='motion':indices,records=select_motion(frames,cfg)
        elif method=='random':
            k=int(np.ceil(len(frames)*cfg.budget_ratio));indices=sorted([0,len(frames)-1]+np.random.default_rng(seed).choice(np.arange(1,len(frames)-1),k-2,replace=False).tolist());records=[]
        else:
            indices,records=select_adaptive(frames,intr,cfg)
            if method=='score_only':
                candidates=[r for r in records if r.index not in [0,len(frames)-1] and r.blur>=cfg.min_blur and r.valid_depth>=cfg.min_valid_depth]
                candidates.sort(key=lambda r:(-r.score,r.index));k=int(np.ceil(len(frames)*cfg.budget_ratio))
                indices=sorted([0,len(frames)-1]+[r.index for r in candidates[:max(0,k-2)]])
        selected_time=perf_counter()-start
        result=reconstruct_tsdf(frames,indices,intr,**params)
        quality=metrics_dict(compare_point_clouds(result.point_cloud,reference))
        extra={f'fscore_{round(thr*100)}cm':compare_point_clouds(result.point_cloud,reference,threshold=thr).fscore_5cm for thr in [.02,.10]}
        row={'sequence':name,'kind':kind,'method':method,'budget':cfg.budget_ratio,'selected_frames':len(indices),
             'selection_seconds':selected_time,'reconstruction_seconds':result.elapsed_seconds,
             'total_seconds':selected_time+result.elapsed_seconds,'rss_delta_mb_not_peak':result.memory_delta_mb,
             **quality,**extra,**holdout_depth_metrics(result.mesh,heldout,intr)}
        if seed is not None:row['seed']=seed
        folder=folder or f'budget_{int(100*cfg.budget_ratio):02d}/{method}'
        save_reconstruction(result,out/folder)
        write_json(out/folder/'selection.json',{'indices':indices,'timestamps':[frames[i].timestamp for i in indices],'scores':scores_to_dicts(records),'config':asdict(cfg)})
        write_json(out/folder/'metrics.json',row)
        rows.append(row);write_json(out/'metrics.json',rows)
        print(f'{name} {kind} {method} {cfg.budget_ratio:.0%}: {len(indices)} frames F5={row["fscore_5cm"]:.4f} F2={row["fscore_2cm"]:.4f} holdout={row["holdout_within_5cm"]:.4f} total={row["total_seconds"]:.2f}s',flush=True)
        return indices,records

    for budget in args.budgets:
        for method in ['uniform','motion','adaptive']:
            run(method,replace(config,budget_ratio=budget))
    variants=[('no_quality',config_without(config,'weight_quality',True)),
              ('no_novelty',config_without(config,'weight_novelty')),
              ('no_motion_score',config_without(config,'weight_motion')),
              ('score_only',config)]
    for name_variant,cfg in variants:
        run(name_variant,cfg,kind='ablation',folder=f'ablation/{name_variant}')
    for seed in [0,1,2,3,4]:run('random',config,kind='random',seed=seed,folder=f'random/seed_{seed}')

    old=load_old_selector(Path(__file__).resolve().parent)
    equivalence=[]
    for budget in args.budgets:
        cfg=replace(config,budget_ratio=budget)
        before,before_scores=old.select_adaptive(frames,intr,cfg)
        after,after_scores=select_adaptive(frames,intr,cfg)
        check={'budget':budget,'same_indices':before==after,'same_scores':[asdict(x) for x in before_scores]==[asdict(x) for x in after_scores]}
        equivalence.append(check);write_json(out/'optimization_equivalence.json',equivalence)
        if not all([check['same_indices'],check['same_scores']]):raise AssertionError(check)
        print(f'{name} old/new equivalence {budget:.0%}: passed',flush=True)
    timing=[]
    selectors={'all':lambda:(list(range(len(frames))),[]),'uniform':lambda:select_uniform(frames,config),
               'motion':lambda:select_motion(frames,config),'adaptive_before':lambda:old.select_adaptive(frames,intr,config),
               'adaptive_after':lambda:select_adaptive(frames,intr,config)}
    for repeat in range(-1,args.repeats):
        order=list(selectors)
        if repeat%2:order.reverse()
        for method in order:
            start=perf_counter();indices,_=selectors[method]();selection_time=perf_counter()-start
            result=reconstruct_tsdf(frames,indices,intr,**params)
            record={'repeat':repeat,'method':method,'selected_frames':len(indices),'selection_seconds':selection_time,
                    'reconstruction_seconds':result.elapsed_seconds,'total_seconds':selection_time+result.elapsed_seconds}
            if repeat>=0:timing.append(record);write_json(out/'timing_runs.json',timing)
            print(f'{name} timing {repeat} {method}: {record["total_seconds"]:.3f}s',flush=True)
    summary=[]
    for method in selectors:
        records=[r for r in timing if r['method']==method]
        summary.append({'method':method,'selected_frames':records[0]['selected_frames'],'repeats':len(records),
                        **{k+'_median':float(np.median([r[k] for r in records])) for k in ['selection_seconds','reconstruction_seconds','total_seconds']},
                        'total_seconds_min':min(r['total_seconds'] for r in records),'total_seconds_max':max(r['total_seconds'] for r in records)})
    write_json(out/'timing_summary.json',summary)
    print(f'{name}: all experiments complete',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('data/tum'))
    parser.add_argument('--output',type=Path,default=Path('output/tum_experiments'))
    parser.add_argument('--sequences',nargs='+',default=['desk','room'],choices=['desk','room'])
    parser.add_argument('--budgets',nargs='+',type=float,default=[.10,.15,.20,.30,.40])
    parser.add_argument('--repeats',type=int,default=5)
    args=parser.parse_args()
    for name in args.sequences:experiment(name,args)


if __name__=='__main__':main()
