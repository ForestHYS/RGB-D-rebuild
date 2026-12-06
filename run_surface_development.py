"""Input-only surface regularization with explicit observation-support trimming."""
import copy
from pathlib import Path
from time import perf_counter
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from rgbd_keyframes.dataset import load_tum_sequence,inspect_sequence
from run_fusion_audit import per_view_metrics
from run_tum_experiments import write_json

def main():
    out=Path('output/surface_development');rows=[]
    write_json(out/'protocol.json',dict(methods=['taubin5','poisson_support06','poisson_support12'],
        poisson_depth=8,poisson_scale=1.05,poisson_threads=6,support_distances_m=[.06,.12],
        input='Uniform selected-frame TSDF cloud; no extra frames or heldout observations used',
        policy='160 prior views per scene are DEVELOPMENT. Surface filling is a standard reconstruction method, not a frame-selector contribution.'))
    for scene in ['room','desk']:
        root=Path(f'data/tum/rgbd_dataset_freiburg1_{scene}_320');frames=load_tum_sequence(root);intr=inspect_sequence(root,frames)
        heldout=sorted(load_tum_sequence(root,suffix='_holdout')+load_tum_sequence(root,suffix='_audit'),key=lambda f:f.timestamp)
        for budget in [.15,.30]:
            base=Path(f'output/reconstruction_development/{scene}/budget_{round(100*budget)}/baseline')
            original=o3d.io.read_triangle_mesh(str(base/'mesh.ply'));cloud=o3d.io.read_point_cloud(str(base/'point_cloud.ply'))
            t=perf_counter();smoothed=original.filter_smooth_taubin(number_of_iterations=5);smooth_time=perf_counter()-t
            cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=.08,max_nn=30)) if not cloud.has_normals() else None
            t=perf_counter();poisson,densities=o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud,depth=8,scale=1.05,n_threads=6)
            poisson=poisson.crop(cloud.get_axis_aligned_bounding_box());poisson_time=perf_counter()-t
            distances=cKDTree(np.asarray(cloud.points)).query(np.asarray(poisson.vertices),workers=6)[0]
            models={'taubin5':(smoothed,smooth_time)}
            for distance in [.06,.12]:
                mesh=copy.deepcopy(poisson);mesh.remove_vertices_by_mask(distances>distance);mesh.remove_unreferenced_vertices();mesh.compute_vertex_normals()
                models[f'poisson_support{round(distance*100):02d}']=(mesh,poisson_time)
            for name,(mesh,elapsed) in models.items():
                folder=out/scene/f'budget_{round(100*budget)}'/name;folder.mkdir(parents=True,exist_ok=True)
                o3d.io.write_triangle_mesh(str(folder/'mesh.ply'),mesh)
                metrics,views=per_view_metrics(mesh,heldout,intr)
                row=dict(scene=scene,budget=budget,method=name,postprocessing_seconds=elapsed,vertices=len(mesh.vertices),triangles=len(mesh.triangles),**metrics)
                rows.append(row);write_json(folder/'metrics.json',row);write_json(folder/'per_view.json',views);write_json(out/'summary.json',rows)
                print(f'SURFACE {scene} {budget:.0%} {name}: pass={metrics["holdout_within_5cm"]:.5f} MAE={metrics["holdout_mae_m"]*1000:.2f} coverage={metrics["holdout_coverage"]:.5f} time={elapsed:.2f}',flush=True)

if __name__=='__main__':main()
