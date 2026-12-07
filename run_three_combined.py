"""Three existing scenes: uniform/coarse versus frozen fusion/fine/supported Poisson."""
import json,hashlib,gc
from pathlib import Path
from time import perf_counter
from dataclasses import asdict
import numpy as np
import open3d as o3d
from rgbd_keyframes.dataset import load_tum_sequence,inspect_sequence
from rgbd_keyframes.selection import SelectionConfig,select_uniform
from rgbd_keyframes.fusion_selection import FusionConfig,select_fusion
from rgbd_keyframes.reconstruction import reconstruct_tsdf
from rgbd_keyframes.surface_reconstruction import supported_poisson
from run_fusion_audit import per_view_metrics,block_comparison
from run_reconstruction_validation import mesh_proxy_metrics
from analyze_reconstruction_validation import compare_pixels
from run_tum_experiments import write_json

OUT=Path('output/three_combined')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def main():
    data_protocol=read('experiments/three_case_protocol.json');rc=read('experiments/reconstruction_frozen.json')
    frozen=read('experiments/fusion_frozen.json');fc=FusionConfig(**frozen['config'])
    files=[Path(__file__)]+[Path('experiments')/p for p in ['three_case_protocol.json','fusion_frozen.json','reconstruction_frozen.json']]
    files += [Path('rgbd_keyframes')/p for p in ['dataset.py','selection.py','fusion_selection.py','coverage_selection.py','reconstruction.py','surface_reconstruction.py','evaluation.py']]
    files += [Path(p) for p in ['run_fusion_audit.py','run_reconstruction_validation.py','analyze_reconstruction_validation.py']]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    protocol=dict(source_sha256=hashes,selector=frozen,reconstruction=rc,data=data_protocol,
        policy='Only two arms on three already-studied recordings: uniform/coarse TSDF versus frozen fusion/fine TSDF/supported Poisson. Same300 inputs320x240,90 heldout depths per scene. Budgets15/30%,main phase,one run each. No per-scene tuning, controller, reversion, or videos.',
        metrics='Depth2/5/10cm pass missing as failure, MAE, clipped missing-aware MAE, coverage, common-covered MAE; F@5cm same150k deterministic mesh samples vs each scene all300 coarse TSDF point cloud proxy, not geometry ground truth.',
        timing='Fresh serial6CPU-thread runs including selection rebuilt every call, TSDF and completion; excludes external evaluation/export. Fixed fusion count, not equal compute.')
    write_json(OUT/'protocol.json',protocol);rows=[];comps={};diagnostics=[];view_archive={};manifests={}
    for scene,spec in data_protocol['scenes'].items():
        root=Path('data/tum')/(spec['sequence']+'_320');frames=load_tum_sequence(root);test=load_tum_sequence(root,suffix='_holdout');intr=inspect_sequence(root,frames)
        assert len(frames)==len({f.depth_path for f in frames})==300
        assert len(test)==len({f.depth_path for f in test})==90
        assert not ({f.depth_path for f in frames}&{f.depth_path for f in test})
        manifests[scene]=read(root/'preparation.json')
        full=reconstruct_tsdf(frames,list(range(300)),intr,**rc['baseline']);reference=full.point_cloud;del full
        for budget in [.15,.3]:
            cfg=SelectionConfig(budget_ratio=budget);folder=OUT/scene/f'budget_{round(100*budget)}';views={};models={}
            for method in ['uniform_coarse','fusion_fine_completed']:
                start=perf_counter()
                ids,records=select_uniform(frames,cfg) if method=='uniform_coarse' else select_fusion(frames,intr,cfg,fc)
                selection_seconds=perf_counter()-start
                assert len(ids)==len(set(ids))==round(300*budget) and ids[0]==0 and ids[-1]==299
                result=reconstruct_tsdf(frames,ids,intr,**rc['baseline' if method=='uniform_coarse' else 'fine_tsdf'])
                completion_seconds=0.;mesh=result.mesh
                if method!='uniform_coarse':
                    start=perf_counter();mesh=supported_poisson(result.point_cloud,depth=rc['surface']['poisson_depth'],support=rc['surface']['max_support_distance_m']);completion_seconds=perf_counter()-start
                assert len(mesh.vertices)>0 and np.isfinite(np.asarray(mesh.vertices)).all()
                target=folder/method;target.mkdir(parents=True,exist_ok=True);assert o3d.io.write_triangle_mesh(str(target/'mesh.ply'),mesh)
                metrics,v=per_view_metrics(mesh,test,intr);views[method]=v;models[method]=mesh
                row=dict(scene=scene,budget=budget,method=method,indices=ids,selected_frames=len(ids),selection_seconds=selection_seconds,
                    reconstruction_seconds=result.elapsed_seconds,completion_seconds=completion_seconds,total_seconds=selection_seconds+result.elapsed_seconds+completion_seconds,
                    **metrics,**mesh_proxy_metrics(mesh,reference))
                rows.append(row);key=f'{scene}_{round(budget*100)}';view_archive[key+'_'+method]=v
                write_json(target/'metrics.json',row);write_json(target/'per_view.json',v);write_json(target/'selection.json',[asdict(r) for r in records]);write_json(OUT/'summary.json',rows)
                print(f'THREE {scene} {budget:.0%} {method}: pass={row["holdout_within_5cm"]:.5f}; F={row["fscore_5cm"]:.5f}; MAE={row["holdout_mae_m"]*1000:.2f}mm; time={row["total_seconds"]:.2f}s',flush=True)
                del result
            key=f'{scene}_{round(budget*100)}';c=block_comparison(views['fusion_fine_completed'],views['uniform_coarse']);comps[key]=c
            diagnostics.append(dict(scene=scene,budget=budget,**compare_pixels(models['uniform_coarse'],models['fusion_fine_completed'],test,intr)))
            write_json(OUT/'comparisons.json',comps);write_json(OUT/'paired_pixels.json',diagnostics)
            print(f'DELTA {key}: {c["delta_pp"]:+.3f}pp CI={c["temporal_block_bootstrap_95_pp"]}',flush=True)
            del models,mesh;gc.collect()
    assert hashes=={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    write_json(OUT/'COMPLETED.json',dict(source_hashes_verified=True,rows=len(rows),comparisons=len(comps),videos_created=0))
    write_json(Path('experiments/three_combined_results.json'),dict(protocol=protocol,manifests=manifests,metrics=rows,comparisons=comps,paired_pixels=diagnostics,per_view=view_archive))

if __name__=='__main__':main()
