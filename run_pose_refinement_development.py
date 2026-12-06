"""Selected-frame robust ICP refinement, identical frame budget and evaluation."""
from pathlib import Path
from time import perf_counter
import open3d as o3d
from rgbd_keyframes.dataset import load_tum_sequence,inspect_sequence
from rgbd_keyframes.selection import SelectionConfig,select_uniform
from rgbd_keyframes.pose_refinement import refine_selected_poses
from rgbd_keyframes.reconstruction import reconstruct_tsdf,save_reconstruction
from rgbd_keyframes.evaluation import compare_point_clouds,metrics_dict
from run_fusion_audit import per_view_metrics
from run_tum_experiments import write_json

def main():
    out=Path('output/pose_refinement_development');rows=[]
    write_json(out/'protocol.json',dict(strengths=[.5,1.],max_camera_translation_m=.03,max_rotation_deg=1.5,
        target='Initial TSDF from exactly the selected observations',kernel='Tukey 3 cm',
        iterations=20,correspondence_m=.06,policy='160 prior observations per scene are development data; no heldout pose fitting.'))
    for scene in ['room','desk']:
        root=Path(f'data/tum/rgbd_dataset_freiburg1_{scene}_320');frames=load_tum_sequence(root);intr=inspect_sequence(root,frames)
        heldout=sorted(load_tum_sequence(root,suffix='_holdout')+load_tum_sequence(root,suffix='_audit'),key=lambda f:f.timestamp)
        reference=o3d.io.read_point_cloud(f'output/tum_experiments/{scene}/all/point_cloud.ply')
        for budget in [.15,.30]:
            ids,_=select_uniform(frames,SelectionConfig(budget_ratio=budget))
            for strength in [.5,1.]:
                t=perf_counter();refined,diagnostics=refine_selected_poses(frames,ids,intr,strength);elapsed=perf_counter()-t
                result=reconstruct_tsdf(refined,ids,intr,voxel_length=.03,sdf_trunc=.09)
                folder=out/scene/f'budget_{round(100*budget)}'/f'icp_{strength}'
                save_reconstruction(result,folder);metrics,views=per_view_metrics(result.mesh,heldout,intr)
                row=dict(scene=scene,budget=budget,strength=strength,indices=ids,refinement_seconds=elapsed,
                    total_seconds=elapsed+result.elapsed_seconds,**metrics,**metrics_dict(compare_point_clouds(result.point_cloud,reference)))
                rows.append(row);write_json(folder/'metrics.json',row);write_json(folder/'poses.json',diagnostics);write_json(folder/'per_view.json',views);write_json(out/'summary.json',rows)
                print(f'ICP {scene} {budget:.0%} strength={strength}: pass={metrics["holdout_within_5cm"]:.5f} MAE={metrics["holdout_mae_m"]*1000:.2f} F={row["fscore_5cm"]:.5f} time={row["total_seconds"]:.2f}',flush=True)

if __name__=='__main__':main()
