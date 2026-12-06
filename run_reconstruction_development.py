"""Fixed uniform selections isolate preprocessing, synchronization and TSDF changes."""
import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import open3d as o3d
from rgbd_keyframes.dataset import load_tum_sequence,inspect_sequence
from rgbd_keyframes.selection import SelectionConfig,select_uniform
from rgbd_keyframes.depth_processing import process_depths,depth_time_poses
from rgbd_keyframes.reconstruction import reconstruct_tsdf,save_reconstruction
from rgbd_keyframes.evaluation import compare_point_clouds,metrics_dict
from run_fusion_audit import per_view_metrics
from run_tum_experiments import write_json

VARIANTS={
    'baseline':dict(),
    'median':dict(filter='median'),
    'bilateral':dict(filter='bilateral'),
    'temporal':dict(filter='temporal'),
    'temporal_median':dict(filter='temporal_median'),
    'voxel02':dict(voxel_length=.02,sdf_trunc=.06),
    'voxel04':dict(voxel_length=.04,sdf_trunc=.12),
    'voxel05':dict(voxel_length=.05,sdf_trunc=.15),
    'trunc06':dict(sdf_trunc=.06),
    'dense_allocation':dict(depth_sampling_stride=1),
    'depth_time_pose':dict(pose='depth'),
    'trunc15':dict(sdf_trunc=.15),
    'trunc24':dict(sdf_trunc=.24),
    'voxel02_trunc12':dict(voxel_length=.02,sdf_trunc=.12),
    'voxel01_trunc09':dict(voxel_length=.01,sdf_trunc=.09),
}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scenes',nargs='+',default=['room','desk']);p.add_argument('--methods',nargs='+',default=list(VARIANTS));p.add_argument('--output',type=Path,default=Path('output/reconstruction_development'));a=p.parse_args()
    out=a.output;rows=[]
    write_json(out/'protocol.json',dict(variants=VARIANTS,scenes=a.scenes,budgets=[.15,.30],
        policy='All 160 viewed holdouts are DEVELOPMENT. Same uniform frame ids. Depth filters use selected frames only. Evaluation remains original poses except separate corrected-pose metrics shared across all variants.'))
    for scene in a.scenes:
        root=Path(f'data/tum/rgbd_dataset_freiburg1_{scene}_320');frames=load_tum_sequence(root);intr=inspect_sequence(root,frames)
        holdout=sorted(load_tum_sequence(root,suffix='_holdout')+load_tum_sequence(root,suffix='_audit'),key=lambda f:f.timestamp)
        gt=Path(f'data/tum/metadata/rgbd_dataset_freiburg1_{scene}/groundtruth.txt')
        corrected_frames=depth_time_poses(frames,gt);corrected_holdout=depth_time_poses(holdout,gt)
        reference=o3d.io.read_point_cloud(f'output/tum_experiments/{scene}/all/point_cloud.ply')
        for budget in [.15,.30]:
            ids,_=select_uniform(frames,SelectionConfig(budget_ratio=budget))
            for name in a.methods:
                spec=VARIANTS[name];selected_frames=corrected_frames if spec.get('pose')=='depth' else frames
                params=dict(voxel_length=.03,sdf_trunc=.09,depth_trunc=4.)
                params.update({k:v for k,v in spec.items() if k not in ['filter','pose']})
                t=perf_counter();depths=process_depths(selected_frames,ids,intr,spec['filter']) if 'filter' in spec else None
                processing=perf_counter()-t
                result=reconstruct_tsdf(selected_frames,ids,intr,depth_images=depths,**params)
                folder=out/scene/f'budget_{round(100*budget)}'/name;save_reconstruction(result,folder)
                metrics,views=per_view_metrics(result.mesh,holdout,intr)
                corrected,corrected_views=per_view_metrics(result.mesh,corrected_holdout,intr)
                row=dict(scene=scene,budget=budget,method=name,indices=ids,params=params,preprocessing_seconds=processing,
                    reconstruction_seconds=result.elapsed_seconds,total_seconds=processing+result.elapsed_seconds,
                    **metrics,corrected_pose_metrics=corrected,**metrics_dict(compare_point_clouds(result.point_cloud,reference)))
                rows.append(row);write_json(folder/'metrics.json',row);write_json(folder/'per_view.json',views);write_json(folder/'corrected_per_view.json',corrected_views);write_json(out/'summary.json',rows)
                print(f'{scene} {budget:.0%} {name}: pass={metrics["holdout_within_5cm"]:.5f} corrected={corrected["holdout_within_5cm"]:.5f} MAE={metrics["holdout_mae_m"]*1000:.2f} F={row["fscore_5cm"]:.5f} time={row["total_seconds"]:.2f}',flush=True)

if __name__=='__main__':main()
