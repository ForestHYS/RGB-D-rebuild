"""Explicit development sweep; existing 40-view holdout is NOT a blind test."""
import argparse
from pathlib import Path
from dataclasses import asdict, replace
from time import perf_counter
import numpy as np
import open3d as o3d
from rgbd_keyframes.dataset import load_tum_sequence, inspect_sequence
from rgbd_keyframes.coverage_selection import temporal_cells, select_surface_coverage, select_local_quality
from rgbd_keyframes.selection import SelectionConfig, select_uniform, select_adaptive
from rgbd_keyframes.fusion_selection import FusionConfig, build_features, exchange_optimize
from rgbd_keyframes.reconstruction import reconstruct_tsdf, save_reconstruction
from rgbd_keyframes.evaluation import compare_point_clouds, metrics_dict
from run_tum_experiments import holdout_depth_metrics, write_json

VARIANTS = {
    'voxel08_swap': FusionConfig(representation='voxel',voxel_size=.08,support_weight=True,tau=2.),
    'voxel04_swap': FusionConfig(representation='voxel',voxel_size=.04,tau=2.),
    'voxel04_tau1': FusionConfig(representation='voxel',voxel_size=.04,tau=1.),
    'voxel04_tau4': FusionConfig(representation='voxel',voxel_size=.04,tau=4.),
    'ray_tau1': FusionConfig(tau=1.),
    'ray_tau2': FusionConfig(tau=2.),
    'ray_tau4': FusionConfig(tau=4.),
    'ray_no_gate': FusionConfig(tau=2.,quality_drop=1.),
}
ROUND2 = {
    'ray_tau025': FusionConfig(tau=.25),
    'ray_tau05': FusionConfig(tau=.5),
    'ray_flexible': FusionConfig(tau=1.,window_factor=1.5),
    'voxel08_flexible': FusionConfig(representation='voxel',voxel_size=.08,support_weight=True,window_factor=1.5,tau=2.),
}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene',default='room',choices=['room','desk'])
    p.add_argument('--output',type=Path,default=Path('output/fusion_development'))
    p.add_argument('--round2',action='store_true')
    a=p.parse_args();out=a.output/a.scene
    variants=ROUND2 if a.round2 else VARIANTS
    root=Path(f'data/tum/rgbd_dataset_freiburg1_{a.scene}_320')
    frames=load_tum_sequence(root);intr=inspect_sequence(root,frames)
    heldout=load_tum_sequence(root,suffix='_holdout')
    params=dict(voxel_length=.03,sdf_trunc=.09,depth_trunc=4.)
    reference=o3d.io.read_point_cloud(f'output/tum_experiments/{a.scene}/all/point_cloud.ply')
    write_json(out/'protocol.json',dict(variants={k:asdict(v) for k,v in variants.items()},
        budgets=[.15,.30],policy='Development sweep on previously observed 40 held-out views. All attempts retained. No test claims.',reconstruction=params))
    rows=[];features={}
    for name in ['uniform','adaptive','local_quality','surface_coverage']+list(variants):
        if name in variants:
            fc=variants[name];key=(fc.representation,fc.voxel_size,fc.support_weight,fc.sample_step,fc.depth_tolerance)
            if key not in features:
                t=perf_counter();stats,mat,weights=build_features(frames,intr,fc)
                features[key]=(stats,mat,weights,perf_counter()-t)
            stats,mat,weights,feature_time=features[key]
        for budget in [.15,.30]:
            cfg=SelectionConfig(budget_ratio=budget);t=perf_counter();trace={}
            if name in variants:
                anchors,cells=temporal_cells(len(frames),budget)
                ids,trace=exchange_optimize(mat,cells,anchors,weights,fc.tau,stats,fc.quality_drop,fc.passes,fc.window_factor)
                elapsed=perf_counter()-t+feature_time
            else:
                selectors={'uniform':lambda:select_uniform(frames,cfg),'adaptive':lambda:select_adaptive(frames,intr,cfg),
                    'local_quality':lambda:select_local_quality(frames,intr,cfg),'surface_coverage':lambda:select_surface_coverage(frames,intr,cfg)}
                ids,_=selectors[name]();elapsed=perf_counter()-t
            result=reconstruct_tsdf(frames,ids,intr,**params)
            folder=out/f'budget_{round(100*budget)}'/name
            save_reconstruction(result,folder)
            row=dict(scene=a.scene,method=name,budget=budget,indices=ids,selection_seconds=elapsed,
                reconstruction_seconds=result.elapsed_seconds,total_seconds=elapsed+result.elapsed_seconds,
                **metrics_dict(compare_point_clouds(result.point_cloud,reference)),**holdout_depth_metrics(result.mesh,heldout,intr))
            write_json(folder/'trace.json',trace);write_json(folder/'metrics.json',row)
            rows.append(row);write_json(out/'summary.json',rows)
            print(f'{a.scene} {budget:.0%} {name}: pass={row["holdout_within_5cm"]:.5f} F={row["fscore_5cm"]:.5f} MAE={row["holdout_mae_m"]*1000:.2f} time={row["total_seconds"]:.2f}',flush=True)

if __name__=='__main__':main()
