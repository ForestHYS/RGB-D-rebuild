"""Test physical free-space constraints on completion, same configuration in all cases."""
from pathlib import Path
from time import perf_counter
import open3d as o3d
from rgbd_keyframes.dataset import load_tum_sequence,inspect_sequence
from rgbd_keyframes.selection import SelectionConfig,select_uniform
from rgbd_keyframes.surface_reconstruction import prune_free_space
from run_fusion_audit import per_view_metrics
from run_tum_experiments import write_json

def main():
    out=Path('output/surface_visibility');rows=[]
    write_json(out/'protocol.json',dict(source='1 cm TSDF + depth-9 Poisson + 6 cm nearest-input-support cutoff',
        visibility_tolerance_m=.05,criterion='support >= 1 and free-space-conflicts <= supports',
        policy='Only selected input depths constrain the surface. All 160 old views are development data.'))
    for scene in ['room','desk']:
        root=Path(f'data/tum/rgbd_dataset_freiburg1_{scene}_320');frames=load_tum_sequence(root);intr=inspect_sequence(root,frames)
        heldout=sorted(load_tum_sequence(root,suffix='_holdout')+load_tum_sequence(root,suffix='_audit'),key=lambda f:f.timestamp)
        for budget in [.15,.30]:
            ids,_=select_uniform(frames,SelectionConfig(budget_ratio=budget))
            source=Path(f'output/surface_round2/{scene}/budget_{round(100*budget)}/fine_tsdf_poisson9/mesh.ply')
            original=o3d.io.read_triangle_mesh(str(source))
            if not len(original.vertices):raise FileNotFoundError(source)
            t=perf_counter();mesh,diagnostics=prune_free_space(original,frames,ids,intr);elapsed=perf_counter()-t
            folder=out/scene/f'budget_{round(100*budget)}';folder.mkdir(parents=True,exist_ok=True);o3d.io.write_triangle_mesh(str(folder/'mesh.ply'),mesh)
            metrics,views=per_view_metrics(mesh,heldout,intr)
            row=dict(scene=scene,budget=budget,visibility_seconds=elapsed,**diagnostics,**metrics)
            rows.append(row);write_json(folder/'metrics.json',row);write_json(folder/'per_view.json',views);write_json(out/'summary.json',rows)
            print(f'VISIBILITY {scene} {budget:.0%}: pass={metrics["holdout_within_5cm"]:.5f} MAE={metrics["holdout_mae_m"]*1000:.2f} clipped={metrics["clipped_mae_with_missing_m"]*1000:.2f}',flush=True)

if __name__=='__main__':main()
