"""Frozen additional-sequence evaluation. Writes no videos and preserves old runs."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import open3d as o3d
import psutil
from rgbd_keyframes.dataset import load_tum_sequence,inspect_sequence
from rgbd_keyframes.selection import SelectionConfig
from rgbd_keyframes.reconstruction import reconstruct_tsdf
from rgbd_keyframes.quality_controller import reconstruct_controlled
from run_fusion_audit import phase_uniform,per_view_metrics,block_comparison
from run_reconstruction_validation import mesh_proxy_metrics
from analyze_reconstruction_validation import compare_pixels
from run_tum_experiments import write_json


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('output/three_case_validation'))
    p.add_argument('--resume',action='store_true')
    p.add_argument('--protocol',type=Path,default=Path('experiments/three_case_protocol.json'))
    p.add_argument('--wait-data-seconds',type=float,default=0,help='Allow an ongoing data preparation to finish.')
    args=p.parse_args();out=args.output
    protocol=read(args.protocol)
    cfg=read(Path('experiments/controller_frozen.json'));rc=read(Path('experiments/reconstruction_frozen.json'))
    paths=[Path(__file__),Path('prepare_three_cases.py'),args.protocol,
        Path('experiments/controller_frozen.json'),Path('experiments/reconstruction_frozen.json')]
    paths += [Path('rgbd_keyframes')/name for name in ['dataset.py','selection.py','reconstruction.py','surface_reconstruction.py','quality_controller.py']]
    paths += [Path('run_fusion_audit.py'),Path('analyze_reconstruction_validation.py'),Path('run_reconstruction_validation.py'),Path('rgbd_keyframes/evaluation.py')]
    hashes={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    if args.resume and (out/'protocol.json').exists():
        assert read(out/'protocol.json')['source_sha256']==hashes,'Cannot resume with modified source/configuration'
    manifests={}
    run_protocol=dict(experiment=protocol,controller=cfg,reconstruction=rc,source_sha256=hashes,
        datasets=manifests,role='Additional recordings, evaluated with frozen method and parameters; no result-based sequence replacement.',
        timing='Serial end-to-end CPU run, includes all attempted candidates and input probe checks; excludes external evaluation/export. Single-run timings, not repeated medians.',
        metrics='External 2/5/10 cm pass rates, coverage, covered MAE, 10 cm clipped MAE including missing, paired temporal-block intervals. Phase 0 also common-pixel MAE and mesh-sampled F against all300 coarse proxy.')
    write_json(out/'protocol.json',run_protocol)
    summary=[];comparisons={};paired=[];all_rows=[]
    for key,spec in protocol['scenes'].items():
        root=Path('data/tum')/(spec['sequence']+'_320')
        deadline=time.monotonic()+args.wait_data_seconds
        while not (root/'preparation.json').exists():
            if time.monotonic()>=deadline:raise FileNotFoundError(root/'preparation.json')
            print(f'Waiting for declared data preparation: {key}',flush=True)
            time.sleep(min(30,max(0,deadline-time.monotonic())))
        manifests[key]=read(root/'preparation.json')
        write_json(out/'protocol.json',run_protocol)
        frames=load_tum_sequence(root);test=load_tum_sequence(root,suffix='_holdout');intr=inspect_sequence(root,frames)
        assert len(frames)==len({f.depth_path for f in frames})==300
        assert len(test)==len({f.depth_path for f in test})==90
        assert not ({f.depth_path for f in frames}&{f.depth_path for f in test})
        full=reconstruct_tsdf(frames,list(range(300)),intr,**rc['baseline'])
        reference=full.point_cloud
        full_metrics,_=per_view_metrics(full.mesh,test,intr)
        full_row=dict(scene=key,method='all300_coarse_reference',total_seconds=full.elapsed_seconds,**full_metrics)
        all_rows.append(full_row);write_json(out/'all300_reference.json',all_rows)
        print(f'NEW {key} all300: pass={full_metrics["holdout_within_5cm"]:.5f}, time={full.elapsed_seconds:.2f}s',flush=True)
        del full
        for budget in protocol['budgets']:
            for phase in protocol['phases']:
                folder=out/key/f'budget_{round(100*budget)}'/f'phase_{phase}'
                record_key=f'{key}_{round(100*budget)}_{phase}'
                if args.resume and (folder/'done.json').exists():
                    for method in ['baseline','controlled']:summary.append(read(folder/method/'metrics.json'))
                    comparisons[record_key]=read(folder/'comparison.json')
                    if phase==0:paired.append(read(folder/'paired_pixels.json'))
                    print(f'RESUMED {record_key}',flush=True)
                    continue
                indices,_=phase_uniform(frames,SelectionConfig(budget_ratio=budget),phase)
                assert len(indices)==len(set(indices))==round(300*budget)
                assert indices[0]==0 and indices[-1]==299
                base=reconstruct_tsdf(frames,indices,intr,**rc['baseline'])
                mesh,checks=reconstruct_controlled(frames,indices,intr,rc,cfg)
                assert not ({frames[i].depth_path for i in checks['probes']}&{frames[i].depth_path for i in indices})
                perviews={};case_rows={}
                for method,candidate,elapsed in [('baseline',base.mesh,base.elapsed_seconds),('controlled',mesh,checks['total_seconds'])]:
                    target=folder/method;target.mkdir(parents=True,exist_ok=True)
                    assert len(candidate.vertices)>0 and np.isfinite(np.asarray(candidate.vertices)).all()
                    # Retain main-phase models for later review; no video rendering.
                    if phase==0:assert o3d.io.write_triangle_mesh(str(target/'mesh.ply'),candidate)
                    metrics,views=per_view_metrics(candidate,test,intr);perviews[method]=views
                    row=dict(scene=key,budget=budget,phase=phase,method=method,indices=indices,total_seconds=elapsed,
                        selected_stage=checks['selected_stage'] if method=='controlled' else 'baseline',
                        evaluation_role='frozen-method additional-recording validation',**metrics)
                    if phase==0:row.update(mesh_proxy_metrics(candidate,reference))
                    case_rows[method]=row;summary.append(row)
                    write_json(target/'metrics.json',row);write_json(target/'per_view.json',views)
                write_json(folder/'input_quality_checks.json',checks)
                comp=block_comparison(perviews['controlled'],perviews['baseline'])
                comparisons[record_key]=comp;write_json(folder/'comparison.json',comp)
                if phase==0:
                    diagnostic=dict(scene=key,budget=budget,**compare_pixels(base.mesh,mesh,test,intr))
                    paired.append(diagnostic);write_json(folder/'paired_pixels.json',diagnostic)
                write_json(folder/'done.json',dict(source_sha256=hashes,completed=True))
                write_json(out/'summary.json',summary);write_json(out/'comparisons.json',comparisons);write_json(out/'paired_pixels.json',paired)
                first,second=case_rows['baseline'],case_rows['controlled']
                print(f'NEW {key} {budget:.0%} phase={phase}: {checks["selected_stage"]}; {first["holdout_within_5cm"]:.5f} -> {second["holdout_within_5cm"]:.5f}; delta={comp["delta_pp"]:+.3f} pp; CI={comp["temporal_block_bootstrap_95_pp"]}; MAE={first["holdout_mae_m"]*1000:.2f}->{second["holdout_mae_m"]*1000:.2f} mm; time={checks["total_seconds"]:.2f}s',flush=True)
                del base,mesh
    write_json(out/'summary.json',summary);write_json(out/'comparisons.json',comparisons);write_json(out/'paired_pixels.json',paired)
    assert hashes=={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    memory=psutil.Process().memory_info()
    write_json(out/'COMPLETED.json',dict(source_hashes_verified=True,rows=len(summary),comparisons=len(comparisons),
        videos_created=0,process_peak_working_set_mb=getattr(memory,'peak_wset',memory.rss)/1024**2))

if __name__=='__main__':main()
