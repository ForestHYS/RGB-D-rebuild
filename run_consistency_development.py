"""Further development on BOTH scenes; all 160 previously viewed holdouts are development data."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import open3d as o3d
from rgbd_keyframes.dataset import load_tum_sequence,inspect_sequence
from rgbd_keyframes.selection import SelectionConfig,select_uniform
from rgbd_keyframes.consistency_selection import signed_features,select_quality,signed_exchange
from rgbd_keyframes.reconstruction import reconstruct_tsdf,save_reconstruction
from rgbd_keyframes.evaluation import compare_point_clouds,metrics_dict
from run_fusion_audit import per_view_metrics
from run_tum_experiments import write_json

def main():
    out=Path('output/consistency_development');rows=[]
    variants={'signed_tau1_sigma03':(1.,.03),'signed_tau1_sigma05':(1.,.05),'signed_tau3_sigma03':(3.,.03)}
    write_json(out/'protocol.json',dict(scenes=['room','desk'],budgets=[.15,.30],
        methods=['uniform','valid_quality','consistency_quality']+list(variants),signed_variants=variants,
        policy='All 40 original + 120 previously audited observations are now development data. No independent-test claim. One shared configuration must transfer across scenes/budgets.'))
    for scene in ['room','desk']:
        root=Path(f'data/tum/rgbd_dataset_freiburg1_{scene}_320')
        frames=load_tum_sequence(root);intr=inspect_sequence(root,frames)
        heldout=sorted(load_tum_sequence(root,suffix='_holdout')+load_tum_sequence(root,suffix='_audit'),key=lambda f:f.timestamp)
        assert len(heldout)==len({f.depth_path for f in heldout})==160
        reference=o3d.io.read_point_cloud(f'output/tum_experiments/{scene}/all/point_cloud.ply')
        t=perf_counter();stats,quality,weight,error=signed_features(frames,intr);feature_time=perf_counter()-t
        write_json(out/scene/'features.json',dict(stats=stats.tolist(),quality=quality.tolist(),feature_seconds=feature_time,matrix_shape=weight.shape,nonzeros=weight.nnz))
        for budget in [.15,.30]:
            for name in ['uniform','valid_quality','consistency_quality']+list(variants):
                t=perf_counter();trace={}
                if name=='uniform':ids,_=select_uniform(frames,SelectionConfig(budget_ratio=budget));elapsed=perf_counter()-t
                elif name.endswith('quality'):
                    ids=select_quality(stats,quality,budget,'valid' if name=='valid_quality' else 'consistency');elapsed=perf_counter()-t+feature_time
                else:
                    tau,sigma=variants[name];ids,trace=signed_exchange(weight,error,stats,budget,tau,sigma);elapsed=perf_counter()-t+feature_time
                result=reconstruct_tsdf(frames,ids,intr,voxel_length=.03,sdf_trunc=.09,depth_trunc=4.)
                folder=out/scene/f'budget_{round(100*budget)}'/name;save_reconstruction(result,folder)
                metrics,views=per_view_metrics(result.mesh,heldout,intr)
                row=dict(scene=scene,budget=budget,method=name,indices=ids,selection_seconds=elapsed,reconstruction_seconds=result.elapsed_seconds,
                    **metrics,**metrics_dict(compare_point_clouds(result.point_cloud,reference)))
                rows.append(row);write_json(folder/'metrics.json',row);write_json(folder/'per_view.json',views);write_json(folder/'trace.json',trace);write_json(out/'summary.json',rows)
                print(f'{scene} {budget:.0%} {name}: pass={metrics["holdout_within_5cm"]:.5f} MAE={metrics["holdout_mae_m"]*1000:.2f} F={row["fscore_5cm"]:.5f}',flush=True)
        full=o3d.io.read_triangle_mesh(f'output/tum_experiments/{scene}/all/mesh.ply')
        metrics,views=per_view_metrics(full,heldout,intr);write_json(out/scene/'all_reference_metrics.json',metrics)
        print(f'{scene} ALL300: {metrics}',flush=True)

if __name__=='__main__':main()
