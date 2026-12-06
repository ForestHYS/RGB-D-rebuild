"""Post-validation diagnostics; no tuning or model replacement."""
import json
from pathlib import Path
import open3d as o3d
from rgbd_keyframes.dataset import load_tum_sequence,inspect_sequence
from rgbd_keyframes.reconstruction import reconstruct_tsdf
from run_reconstruction_validation import dataset,mesh_proxy_metrics
from analyze_reconstruction_validation import compare_pixels
from run_tum_experiments import write_json

def main():
    root=Path('output/controller_validation');rows=[]
    for scene in ['room','desk','desk2','pioneer_full']:
        data=dataset(scene) if scene!='desk2' else Path('data/tum/rgbd_dataset_freiburg1_desk2_320')
        inputs=load_tum_sequence(data);intr=inspect_sequence(data,inputs)
        views=load_tum_sequence(data,suffix='_holdout' if scene=='desk2' else '_validation')
        if scene=='desk2':
            reference_result=reconstruct_tsdf(inputs,list(range(300)),intr,voxel_length=.03,sdf_trunc=.09)
            reference=reference_result.point_cloud
        else:reference=o3d.io.read_point_cloud(f'output/reconstruction_validation/{scene}/all300/point_cloud.ply')
        for budget in [.15,.30]:
            folder=root/scene/f'budget_{round(100*budget)}'/'phase_0'
            base=o3d.io.read_triangle_mesh(str(folder/'baseline/mesh.ply'));new=o3d.io.read_triangle_mesh(str(folder/'controlled/mesh.ply'))
            row=dict(scene=scene,budget=budget,**compare_pixels(base,new,views,intr),
                baseline_proxy=mesh_proxy_metrics(base,reference),controlled_proxy=mesh_proxy_metrics(new,reference))
            rows.append(row);write_json(root/'paired_pixel_diagnostics.json',rows)
            print(f'PIXELS {scene} {budget:.0%}: common MAE {row["common_mae_baseline_m"]*1000:.2f} -> {row["common_mae_completed_m"]*1000:.2f} mm',flush=True)

if __name__=='__main__':main()
