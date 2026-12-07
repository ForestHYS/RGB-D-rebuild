"""Requested two-arm comparison: uniform/coarse versus frozen fusion/fine TSDF."""
import json,hashlib,gc
from pathlib import Path
from time import perf_counter
from dataclasses import asdict
import open3d as o3d
from rgbd_keyframes.dataset import load_tum_sequence,inspect_sequence
from rgbd_keyframes.selection import SelectionConfig,select_uniform
from rgbd_keyframes.fusion_selection import FusionConfig,select_fusion
from rgbd_keyframes.reconstruction import reconstruct_tsdf
from run_fusion_audit import per_view_metrics,block_comparison
from run_reconstruction_validation import mesh_proxy_metrics
from analyze_reconstruction_validation import compare_pixels
from run_tum_experiments import write_json

OUT=Path('output/combined_selection_fine')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def main():
    frozen=read('experiments/fusion_frozen.json');rc=read('experiments/reconstruction_frozen.json')
    fc=FusionConfig(**frozen['config'])
    files=[Path(__file__),Path('experiments/fusion_frozen.json'),Path('experiments/reconstruction_frozen.json'),
        Path('run_fusion_audit.py'),Path('run_reconstruction_validation.py'),Path('analyze_reconstruction_validation.py')]
    files += [Path('rgbd_keyframes')/s for s in ['dataset.py','selection.py','fusion_selection.py','coverage_selection.py','reconstruction.py','evaluation.py']]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    protocol=dict(source_sha256=hashes,selector=frozen,reconstruction=rc,
        experiment='Only two arms; room and desk, original 300 input frames, 320x240, budgets 15/30%, main uniform phase only. Frozen fusion selector chosen globally from prior room15 development; no per-scene method selection or tuning. Experimental arm directly uses fine TSDF, no Poisson/controller.',
        evaluation='Existing 90 depth-disjoint validation observations per recording; same fixed rays, stride4. 2/5/10cm pass with missing as failure, MAE, clipped missing-aware MAE, common-pixel errors, F-score against each scene all300 coarse TSDF proxy; deterministic150k mesh samples. Known GT poses, previously studied recordings; not blind validation.',
        timing='Fresh single serial run,6 CPU threads; selector features rebuilt each call; includes selection and reconstruction, external metrics/export excluded. No identical-compute claim.')
    write_json(OUT/'protocol.json',protocol)
    rows=[];comparisons={};diagnostics=[];data={}
    for scene in ['room','desk']:
        root=Path(f'data/tum/rgbd_dataset_freiburg1_{scene}_320')
        frames=load_tum_sequence(root);test=load_tum_sequence(root,suffix='_validation');intr=inspect_sequence(root,frames)
        assert len(frames)==len({f.depth_path for f in frames})==300 and len(test)==90
        assert not ({f.depth_path for f in frames}&{f.depth_path for f in test})
        data[scene]=dict(input_depths=[f.depth_path.name for f in frames],test_depths=[f.depth_path.name for f in test],intrinsics=asdict(intr))
        full=reconstruct_tsdf(frames,list(range(300)),intr,**rc['baseline']);reference=full.point_cloud;del full
        for budget in [.15,.3]:
            cfg=SelectionConfig(budget_ratio=budget);folder=OUT/scene/f'budget_{round(100*budget)}';views={};models={}
            for method,selector,params in [
                ('uniform_coarse',lambda:select_uniform(frames,cfg),rc['baseline']),
                ('fusion_fine',lambda:select_fusion(frames,intr,cfg,fc),rc['fine_tsdf'])]:
                t=perf_counter();indices,records=selector();selection_seconds=perf_counter()-t
                assert len(indices)==len(set(indices))==round(300*budget) and indices[0]==0 and indices[-1]==299
                result=reconstruct_tsdf(frames,indices,intr,**params);models[method]=result.mesh
                target=folder/method;target.mkdir(parents=True,exist_ok=True)
                assert o3d.io.write_triangle_mesh(str(target/'mesh.ply'),result.mesh)
                metrics,v=per_view_metrics(result.mesh,test,intr);views[method]=v
                row=dict(scene=scene,budget=budget,method=method,indices=indices,selected_frames=len(indices),selection_seconds=selection_seconds,
                    reconstruction_seconds=result.elapsed_seconds,total_seconds=selection_seconds+result.elapsed_seconds,
                    **metrics,**mesh_proxy_metrics(result.mesh,reference))
                rows.append(row);write_json(target/'metrics.json',row);write_json(target/'per_view.json',v)
                write_json(target/'selection.json',[asdict(r) for r in records])
                write_json(OUT/'summary.json',rows)
                print(f'COMBINED {scene} {budget:.0%} {method}: pass={row["holdout_within_5cm"]:.5f}, F={row["fscore_5cm"]:.5f}, MAE={1000*row["holdout_mae_m"]:.2f}mm, time={row["total_seconds"]:.2f}s',flush=True)
                del result
            key=f'{scene}_{round(100*budget)}';c=block_comparison(views['fusion_fine'],views['uniform_coarse']);comparisons[key]=c
            diagnostics.append(dict(scene=scene,budget=budget,**compare_pixels(models['uniform_coarse'],models['fusion_fine'],test,intr)))
            write_json(OUT/'comparisons.json',comparisons);write_json(OUT/'paired_pixels.json',diagnostics)
            print(f'DELTA {key}: {c["delta_pp"]:+.3f} pp, CI={c["temporal_block_bootstrap_95_pp"]}',flush=True)
            del models;gc.collect()
    assert hashes=={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    write_json(OUT/'COMPLETED.json',dict(rows=len(rows),comparisons=len(comparisons),source_hashes_verified=True,videos_created=0))
    write_json(Path('experiments/combined_selection_fine_results.json'),dict(protocol=protocol,datasets=data,metrics=rows,comparisons=comparisons,paired_pixels=diagnostics,
        per_view={f'{s}_{round(b*100)}_{m}':read(OUT/s/f'budget_{round(b*100)}'/m/'per_view.json') for s in ['room','desk'] for b in [.15,.3] for m in ['uniform_coarse','fusion_fine']}))

if __name__=='__main__':main()
