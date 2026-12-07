"""Room resolution/input-count control experiment with frozen reconstruction."""
import json,hashlib,argparse,gc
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

ROOT=Path('output/room_scaling')
DATA=Path('data/tum/room_scaling')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--resume',action='store_true');args=p.parse_args()
    rc=read('experiments/reconstruction_frozen.json');cc=read('experiments/controller_frozen.json')
    paths=[Path(__file__),Path('prepare_room_scaling.py'),Path('experiments/room_scaling_protocol.json'),
        Path('experiments/reconstruction_frozen.json'),Path('experiments/controller_frozen.json'),
        Path('run_fusion_audit.py'),Path('run_reconstruction_validation.py'),Path('analyze_reconstruction_validation.py')]
    paths += [Path('rgbd_keyframes')/n for n in ['dataset.py','selection.py','reconstruction.py','quality_controller.py','surface_reconstruction.py','evaluation.py']]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    if args.resume and (ROOT/'protocol.json').exists():assert read(ROOT/'protocol.json')['source_sha256']==hashes
    prep=read(DATA/'preparation.json')
    write_json(ROOT/'protocol.json',dict(experiment=read('experiments/room_scaling_protocol.json'),preparation=prep,source_sha256=hashes,reconstruction=rc,controller=cc))
    test=load_tum_sequence(DATA/'300_320',suffix='_holdout');eval_intr=inspect_sequence(DATA/'300_320',test)
    frames=load_tum_sequence(DATA/'600_640');intr=inspect_sequence(DATA/'600_640',frames)
    result=reconstruct_tsdf(frames,list(range(600)),intr,**rc['baseline']);reference=result.point_cloud
    m,_=per_view_metrics(result.mesh,test,eval_intr)
    write_json(ROOT/'proxy_reference.json',dict(setting='600_640',method='all600_coarse',total_seconds=result.elapsed_seconds,**m))
    print('COMMON reference built',flush=True);del result;gc.collect()
    rows=[];comparisons={};diagnostics=[];references=[]
    for setting in ['300_320','300_640','600_320']:
        root=DATA/setting;frames=load_tum_sequence(root);intr=inspect_sequence(root,frames)
        assert not ({f.depth_path.name for f in frames}&{f.depth_path.name for f in test})
        full=reconstruct_tsdf(frames,list(range(len(frames))),intr,**rc['baseline']);m,_=per_view_metrics(full.mesh,test,eval_intr)
        references.append(dict(setting=setting,total_seconds=full.elapsed_seconds,**m));write_json(ROOT/'all_input.json',references);del full;gc.collect()
        for budget in [.15,.30]:
            for phase in [0,-.25,.25]:
                folder=ROOT/setting/f'budget_{round(100*budget)}'/f'phase_{phase}';key=f'{setting}_{round(100*budget)}_{phase}'
                if args.resume and (folder/'done.json').exists():
                    rows.extend(read(folder/m/'metrics.json') for m in ['baseline','controlled']);comparisons[key]=read(folder/'comparison.json')
                    if phase==0:diagnostics.append(read(folder/'paired_pixels.json'))
                    continue
                indices,_=phase_uniform(frames,SelectionConfig(budget_ratio=budget),phase)
                assert len(indices)==len(set(indices))==round(len(frames)*budget)
                base=reconstruct_tsdf(frames,indices,intr,**rc['baseline'])
                mesh,checks=reconstruct_controlled(frames,indices,intr,rc,cc)
                assert not ({frames[i].depth_path for i in indices}&{frames[i].depth_path for i in checks['probes']})
                views={};pair={}
                for method,model,seconds in [('baseline',base.mesh,base.elapsed_seconds),('controlled',mesh,checks['total_seconds'])]:
                    assert len(model.vertices)>0 and np.isfinite(np.asarray(model.vertices)).all()
                    target=folder/method;target.mkdir(parents=True,exist_ok=True)
                    if phase==0:assert o3d.io.write_triangle_mesh(str(target/'mesh.ply'),model)
                    metrics,v=per_view_metrics(model,test,eval_intr);views[method]=v
                    row=dict(setting=setting,budget=budget,phase=phase,method=method,indices=indices,fused_frames=len(indices),
                        total_seconds=seconds,selected_stage=checks['selected_stage'] if method=='controlled' else 'baseline',**metrics)
                    if phase==0:row.update(mesh_proxy_metrics(model,reference))
                    pair[method]=row;rows.append(row);write_json(target/'metrics.json',row);write_json(target/'per_view.json',v)
                comp=block_comparison(views['controlled'],views['baseline']);comparisons[key]=comp
                write_json(folder/'comparison.json',comp);write_json(folder/'input_quality_checks.json',checks)
                if phase==0:
                    d=dict(setting=setting,budget=budget,**compare_pixels(base.mesh,mesh,test,eval_intr))
                    diagnostics.append(d);write_json(folder/'paired_pixels.json',d)
                write_json(folder/'done.json',dict(completed=True,source_sha256=hashes))
                write_json(ROOT/'summary.json',rows);write_json(ROOT/'comparisons.json',comparisons);write_json(ROOT/'paired_pixels.json',diagnostics)
                a,b=pair['baseline'],pair['controlled']
                print(f'ROOM {setting} {budget:.0%} phase={phase}: {checks["selected_stage"]}; pass {a["holdout_within_5cm"]:.5f}->{b["holdout_within_5cm"]:.5f}; delta {comp["delta_pp"]:+.3f} pp; MAE {1000*a["holdout_mae_m"]:.2f}->{1000*b["holdout_mae_m"]:.2f}; time {seconds:.2f}s',flush=True)
                del base,mesh,model,pair;gc.collect()
    assert hashes=={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    write_json(ROOT/'COMPLETED.json',dict(source_hashes_verified=True,rows=len(rows),comparisons=len(comparisons),videos_created=0,
        peak_working_set_mb=getattr(psutil.Process().memory_info(),'peak_wset',0)/1024**2))

if __name__=='__main__':main()
