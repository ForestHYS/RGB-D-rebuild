"""New-recording validation plus explicitly labelled prior-scene development checks."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import open3d as o3d
from rgbd_keyframes.dataset import load_tum_sequence,inspect_sequence
from rgbd_keyframes.selection import SelectionConfig
from rgbd_keyframes.reconstruction import reconstruct_tsdf
from rgbd_keyframes.quality_controller import reconstruct_controlled
from run_reconstruction_validation import dataset
from run_fusion_audit import phase_uniform,per_view_metrics,block_comparison
from run_tum_experiments import write_json

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scenes',nargs='+',default=['desk2','room','desk','pioneer_full']);a=p.parse_args()
    out=Path('output/controller_validation')
    cfg=json.loads(Path('experiments/controller_frozen.json').read_text());rc=json.loads(Path('experiments/reconstruction_frozen.json').read_text())
    paths=[Path(__file__),Path('experiments/controller_frozen.json'),Path('rgbd_keyframes/quality_controller.py'),Path('rgbd_keyframes/surface_reconstruction.py'),Path('rgbd_keyframes/reconstruction.py')]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    write_json(out/'protocol.json',dict(controller=cfg,reconstruction=rc,source_sha256=hashes,
        policy='desk2 is a new recording evaluated only after freezing. Prior room/desk/pioneer scenes are development checks for the controller, not blind controller tests.',
        timing='Actual fresh end-to-end run including failed candidates and input probe checks, excluding external evaluation/export.'))
    rows=[];comparisons={}
    for scene in a.scenes:
        root=dataset(scene) if scene!='desk2' else Path('data/tum/rgbd_dataset_freiburg1_desk2_320')
        frames=load_tum_sequence(root);intr=inspect_sequence(root,frames)
        validation=load_tum_sequence(root,suffix='_holdout' if scene=='desk2' else '_validation')
        assert len(frames)==300 and len(validation)==90
        assert not ({f.depth_path for f in validation}&{f.depth_path for f in frames})
        for budget in [.15,.30]:
            for phase in ([0,-.25,.25] if scene=='desk2' else [0]):
                ids,_=phase_uniform(frames,SelectionConfig(budget_ratio=budget),phase)
                base=reconstruct_tsdf(frames,ids,intr,**rc['baseline'])
                mesh,diagnostics=reconstruct_controlled(frames,ids,intr,rc,cfg)
                folder=out/scene/f'budget_{round(100*budget)}'/f'phase_{phase}';perviews={}
                assert not ({frames[i].depth_path for i in diagnostics['probes']}&{frames[i].depth_path for i in ids})
                for name,candidate,elapsed in [('baseline',base.mesh,base.elapsed_seconds),('controlled',mesh,diagnostics['total_seconds'])]:
                    target=folder/name;target.mkdir(parents=True,exist_ok=True)
                    o3d.io.write_triangle_mesh(str(target/'mesh.ply'),candidate)
                    metrics,views=per_view_metrics(candidate,validation,intr);perviews[name]=views
                    row=dict(scene=scene,budget=budget,phase=phase,method=name,indices=ids,total_seconds=elapsed,
                        selected_stage=diagnostics['selected_stage'] if name=='controlled' else 'baseline',
                        evaluation_role='new-recording validation' if scene=='desk2' else 'development check',**metrics)
                    rows.append(row);write_json(target/'metrics.json',row);write_json(target/'per_view.json',views);write_json(out/'summary.json',rows)
                write_json(folder/'input_quality_checks.json',diagnostics)
                comparison=block_comparison(perviews['controlled'],perviews['baseline'])
                comparisons[f'{scene}_{round(100*budget)}_{phase}']=comparison;write_json(out/'comparisons.json',comparisons)
                print(f'CONTROLLER {scene} {budget:.0%} phase={phase}: {diagnostics["selected_stage"]}, delta={comparison["delta_pp"]:+.3f} pp, CI={comparison["temporal_block_bootstrap_95_pp"]}, time={diagnostics["total_seconds"]:.2f}',flush=True)
    assert hashes=={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    write_json(out/'COMPLETED.json',dict(source_hashes_verified=True,cases=len(rows),comparisons=len(comparisons)))

if __name__=='__main__':main()
