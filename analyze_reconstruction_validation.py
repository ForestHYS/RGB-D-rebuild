"""Paired pixel diagnostics without changing or selecting any validated model."""
from pathlib import Path
import cv2
import numpy as np
import open3d as o3d
from rgbd_keyframes.dataset import load_tum_sequence,inspect_sequence
from run_reconstruction_validation import dataset,ROOT
from run_tum_experiments import write_json


def compare_pixels(first,second,frames,intr,stride=4):
    scenes=[]
    for mesh in [first,second]:
        scene=o3d.t.geometry.RaycastingScene(nthreads=6);scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh));scenes.append(scene)
    v,u=np.mgrid[0:intr.height:stride,0:intr.width:stride]
    camera=np.stack(((u-intr.cx)/intr.fx,(v-intr.cy)/intr.fy,np.ones_like(u)),-1).reshape(-1,3)
    counts=dict(valid=0,common=0,new_coverage=0,new_correct=0,lost_coverage=0,good_to_bad=0,bad_to_good=0)
    base_error=new_error=0.
    for f in frames:
        truth=cv2.imread(str(f.depth_path),-1)[::stride,::stride].astype(float).ravel()/5000
        valid=(truth>.05)&(truth<4.)
        direction=camera@f.pose_c2w[:3,:3].T;rays=np.ascontiguousarray(np.c_[np.broadcast_to(f.pose_c2w[:3,3],direction.shape),direction],dtype=np.float32)
        p=[s.cast_rays(o3d.core.Tensor(rays),nthreads=6)['t_hit'].numpy() for s in scenes]
        covered=[valid&np.isfinite(x)&(x>.05) for x in p]
        good=[covered[i]&(np.abs(p[i]-truth)<.05) for i in range(2)]
        common=covered[0]&covered[1];new=covered[1]&~covered[0]
        counts['valid']+=int(valid.sum());counts['common']+=int(common.sum())
        counts['new_coverage']+=int(new.sum());counts['new_correct']+=int((new&good[1]).sum())
        counts['lost_coverage']+=int((covered[0]&~covered[1]).sum())
        counts['good_to_bad']+=int((good[0]&~good[1]).sum());counts['bad_to_good']+=int((~good[0]&good[1]).sum())
        base_error+=float(np.abs(p[0][common]-truth[common]).sum());new_error+=float(np.abs(p[1][common]-truth[common]).sum())
    return dict(**counts,common_mae_baseline_m=base_error/max(counts['common'],1),common_mae_completed_m=new_error/max(counts['common'],1),
        new_coverage_correct_fraction=counts['new_correct']/max(counts['new_coverage'],1),
        note='Common-pixel MAE isolates already observed regions; new coverage correctness explicitly includes completion errors.')


def main():
    rows=[]
    for scene in ['room','desk','pioneer_full']:
        root=dataset(scene);frames=load_tum_sequence(root,suffix='_validation');intr=inspect_sequence(root,frames)
        for budget in [.15,.30]:
            folder=ROOT/scene/f'budget_{round(100*budget)}'/'phase_0'
            first=o3d.io.read_triangle_mesh(str(folder/'baseline/mesh.ply'));second=o3d.io.read_triangle_mesh(str(folder/'completed/mesh.ply'))
            row=dict(scene=scene,budget=budget,**compare_pixels(first,second,frames,intr))
            rows.append(row);write_json(ROOT/'paired_pixel_diagnostics.json',rows)
            print(f'PIXELS {scene} {budget:.0%}: common MAE {row["common_mae_baseline_m"]*1000:.2f} -> {row["common_mae_completed_m"]*1000:.2f} mm; new coverage correct {row["new_coverage_correct_fraction"]:.2%}',flush=True)

if __name__=='__main__':main()
