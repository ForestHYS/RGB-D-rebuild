"""Compare fine TSDF + supported Poisson and direct oriented-point surfaces."""
from pathlib import Path
from time import perf_counter
import open3d as o3d
from rgbd_keyframes.dataset import load_tum_sequence,inspect_sequence
from rgbd_keyframes.selection import SelectionConfig,select_uniform
from rgbd_keyframes.surface_reconstruction import oriented_input_cloud,supported_poisson
from run_fusion_audit import per_view_metrics
from run_tum_experiments import write_json

def main():
    out=Path('output/surface_round2');rows=[]
    write_json(out/'protocol.json',dict(methods=['fine_tsdf_poisson8','fine_tsdf_poisson9','direct_poisson8','direct_poisson9'],
        fine_tsdf=dict(voxel_length=.01,sdf_trunc=.09),direct_cloud=dict(voxel=.015,pixel_step=2),
        support_m=.06,policy='160 development observations per scene; shared settings in four cases. Only selected input frames are used.'))
    for scene in ['room','desk']:
        root=Path(f'data/tum/rgbd_dataset_freiburg1_{scene}_320');frames=load_tum_sequence(root);intr=inspect_sequence(root,frames)
        heldout=sorted(load_tum_sequence(root,suffix='_holdout')+load_tum_sequence(root,suffix='_audit'),key=lambda f:f.timestamp)
        for budget in [.15,.30]:
            ids,_=select_uniform(frames,SelectionConfig(budget_ratio=budget))
            for source in ['fine_tsdf','direct']:
                t=perf_counter()
                if source=='fine_tsdf':
                    base=Path(f'output/reconstruction_round2/{scene}/budget_{round(100*budget)}/voxel01_trunc09')
                    cloud=o3d.io.read_point_cloud(str(base/'point_cloud.ply'))
                    if not len(cloud.points):raise FileNotFoundError(base)
                else:cloud=oriented_input_cloud(frames,ids,intr)
                cloud_time=perf_counter()-t
                for depth in [8,9]:
                    name=f'{source}_poisson{depth}';t=perf_counter();mesh=supported_poisson(cloud,depth=depth);elapsed=perf_counter()-t
                    folder=out/scene/f'budget_{round(100*budget)}'/name;folder.mkdir(parents=True,exist_ok=True)
                    o3d.io.write_triangle_mesh(str(folder/'mesh.ply'),mesh);o3d.io.write_point_cloud(str(folder/'input_cloud.ply'),cloud)
                    metrics,views=per_view_metrics(mesh,heldout,intr)
                    row=dict(scene=scene,budget=budget,method=name,indices=ids,cloud_seconds=cloud_time,surface_seconds=elapsed,**metrics)
                    rows.append(row);write_json(folder/'metrics.json',row);write_json(folder/'per_view.json',views);write_json(out/'summary.json',rows)
                    print(f'SURFACE2 {scene} {budget:.0%} {name}: pass={metrics["holdout_within_5cm"]:.5f} MAE={metrics["holdout_mae_m"]*1000:.2f} clipped={metrics["clipped_mae_with_missing_m"]*1000:.2f} surface_time={elapsed:.2f}',flush=True)

if __name__=='__main__':main()
