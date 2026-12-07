"""Add frozen supported Poisson completion to the same adaptive/fine experiment."""
import json,hashlib,gc
from pathlib import Path
from time import perf_counter
import numpy as np
import open3d as o3d
from rgbd_keyframes.dataset import load_tum_sequence,inspect_sequence
from rgbd_keyframes.selection import SelectionConfig
from rgbd_keyframes.fusion_selection import FusionConfig,select_fusion
from rgbd_keyframes.reconstruction import reconstruct_tsdf
from rgbd_keyframes.surface_reconstruction import supported_poisson
from run_fusion_audit import per_view_metrics,block_comparison
from run_reconstruction_validation import mesh_proxy_metrics
from analyze_reconstruction_validation import compare_pixels
from run_tum_experiments import write_json

OUT=Path('output/combined_selection_completed')
OLD=Path('output/combined_selection_fine')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def main():
    rc=read('experiments/reconstruction_frozen.json');frozen=read('experiments/fusion_frozen.json');fc=FusionConfig(**frozen['config'])
    previous=read('experiments/combined_selection_fine_results.json')
    files=[Path(__file__),Path('experiments/fusion_frozen.json'),Path('experiments/reconstruction_frozen.json'),Path('experiments/combined_selection_fine_results.json')]
    files += [Path('rgbd_keyframes')/p for p in ['dataset.py','selection.py','fusion_selection.py','coverage_selection.py','reconstruction.py','surface_reconstruction.py','evaluation.py']]
    files += [Path(p) for p in ['run_fusion_audit.py','run_reconstruction_validation.py','analyze_reconstruction_validation.py']]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    protocol=dict(source_sha256=hashes,selector=frozen,reconstruction=rc,
        policy='Add fixed supported Poisson to same fusion/fine pipeline; all four cases, no external-score-based tuning or scene selection. Native prior300 input320x240, same90 validation views. Prior baseline and fine metrics retained unchanged; new completion timing fresh full selection/fusion/completion; no videos.',
        completion='Poisson depth9 scale1.05 six threads; crop to fine input-cloud AABB, remove mesh vertices >6cm from fine TSDF points and incident triangles. No controller/reversion. Fscore: same150k samples/all300 coarse proxy as prior two-arm experiment.')
    write_json(OUT/'protocol.json',protocol);rows=[];comps={};diagnostics=[];views_archive={}
    for scene in ['room','desk']:
        root=Path(f'data/tum/rgbd_dataset_freiburg1_{scene}_320');frames=load_tum_sequence(root);test=load_tum_sequence(root,suffix='_validation');intr=inspect_sequence(root,frames)
        assert len(frames)==300 and len(test)==90 and not ({f.depth_path for f in frames}&{f.depth_path for f in test})
        full=reconstruct_tsdf(frames,list(range(300)),intr,**rc['baseline']);reference=full.point_cloud;del full
        for budget in [.15,.3]:
            old_folder=OLD/scene/f'budget_{round(100*budget)}';folder=OUT/scene/f'budget_{round(100*budget)}'
            old_fine=read(old_folder/'fusion_fine/metrics.json');old_base=read(old_folder/'uniform_coarse/metrics.json')
            t=perf_counter();ids,_=select_fusion(frames,intr,SelectionConfig(budget_ratio=budget),fc);selection_seconds=perf_counter()-t
            assert ids==old_fine['indices']
            fine=reconstruct_tsdf(frames,ids,intr,**rc['fine_tsdf'])
            # Verify that adding completion is the only geometry change.
            original=o3d.io.read_triangle_mesh(str(old_folder/'fusion_fine/mesh.ply'))
            assert np.asarray(original.vertices).shape==np.asarray(fine.mesh.vertices).shape
            assert np.allclose(np.asarray(original.vertices),np.asarray(fine.mesh.vertices),atol=1e-7)
            del original
            t=perf_counter();mesh=supported_poisson(fine.point_cloud,depth=rc['surface']['poisson_depth'],support=rc['surface']['max_support_distance_m']);completion_seconds=perf_counter()-t
            assert len(mesh.vertices)>0 and np.isfinite(np.asarray(mesh.vertices)).all()
            folder.mkdir(parents=True,exist_ok=True);assert o3d.io.write_triangle_mesh(str(folder/'mesh.ply'),mesh)
            metrics,views=per_view_metrics(mesh,test,intr)
            row=dict(scene=scene,budget=budget,method='fusion_fine_completed',indices=ids,selected_frames=len(ids),selection_seconds=selection_seconds,
                reconstruction_seconds=fine.elapsed_seconds,completion_seconds=completion_seconds,total_seconds=selection_seconds+fine.elapsed_seconds+completion_seconds,
                **metrics,**mesh_proxy_metrics(mesh,reference))
            key=f'{scene}_{round(100*budget)}';rows.append(row);views_archive[key]=views
            base_views=read(old_folder/'uniform_coarse/per_view.json');fine_views=read(old_folder/'fusion_fine/per_view.json')
            comps[key]=dict(vs_uniform_coarse=block_comparison(views,base_views),vs_fusion_fine=block_comparison(views,fine_views))
            base_mesh=o3d.io.read_triangle_mesh(str(old_folder/'uniform_coarse/mesh.ply'))
            diagnostics.append(dict(scene=scene,budget=budget,**compare_pixels(base_mesh,mesh,test,intr)))
            write_json(folder/'metrics.json',row);write_json(folder/'per_view.json',views)
            write_json(OUT/'summary.json',rows);write_json(OUT/'comparisons.json',comps)
            print(f'COMPLETE {scene} {budget:.0%}: baseline={old_base["holdout_within_5cm"]:.5f}; fine={old_fine["holdout_within_5cm"]:.5f}; completed={row["holdout_within_5cm"]:.5f}; delta_base={comps[key]["vs_uniform_coarse"]["delta_pp"]:+.3f}pp; delta_fine={comps[key]["vs_fusion_fine"]["delta_pp"]:+.3f}pp; F={row["fscore_5cm"]:.5f}; MAE={row["holdout_mae_m"]*1000:.2f}mm; total={row["total_seconds"]:.2f}s',flush=True)
            del fine,mesh,base_mesh;gc.collect()
    assert hashes=={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    write_json(OUT/'COMPLETED.json',dict(source_hashes_verified=True,cases=4,videos_created=0))
    write_json(Path('experiments/combined_completion_results.json'),dict(protocol=protocol,prior_metrics=previous['metrics'],metrics=rows,comparisons=comps,paired_pixels=diagnostics,per_view=views_archive))

if __name__=='__main__':main()
