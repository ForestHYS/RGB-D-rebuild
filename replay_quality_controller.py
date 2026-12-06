"""Development replay on existing candidate meshes; excludes construction cost claims."""
import json
from pathlib import Path
from time import perf_counter
import open3d as o3d
from rgbd_keyframes.dataset import load_tum_sequence,inspect_sequence
from rgbd_keyframes.quality_controller import probe_indices,score_probes,decide_stage
from run_reconstruction_validation import ROOT,dataset
from run_tum_experiments import write_json

def main():
    cfg=json.loads(Path('experiments/controller_frozen.json').read_text());summary=json.loads((ROOT/'summary.json').read_text())
    out=Path('output/controller_development');rows=[]
    for scene in ['room','desk','pioneer_full']:
        frames=load_tum_sequence(dataset(scene));intr=inspect_sequence(dataset(scene),frames)
        for budget in [.15,.30]:
            for phase in [0,-.25,.25]:
                subset={r['method']:r for r in summary if r['scene']==scene and r['budget']==budget and r['phase']==phase}
                ids=subset['baseline']['indices'];probe_ids=probe_indices(frames,ids,cfg['input_probe_frames']);probes=[frames[i] for i in probe_ids]
                folder=ROOT/scene/f'budget_{round(100*budget)}'/f'phase_{phase}'
                scores={};t=perf_counter()
                for name in ['baseline','fine_tsdf']:
                    mesh=o3d.io.read_triangle_mesh(str(folder/name/'mesh.ply'));scores[name]=score_probes(mesh,probes,intr,cfg['probe_pixel_stride'])
                chosen,attempt=decide_stage(scores['baseline'],scores['fine_tsdf'],cfg)
                if attempt:
                    mesh=o3d.io.read_triangle_mesh(str(folder/'completed/mesh.ply'));scores['completed']=score_probes(mesh,probes,intr,cfg['probe_pixel_stride'])
                    if scores['completed']['loss_m']<=scores['fine_tsdf']['loss_m']-cfg['minimum_loss_improvement_m']:chosen='completed'
                row=dict(scene=scene,budget=budget,phase=phase,selected_stage=chosen,attempted_completion=attempt,
                    probes=probe_ids,scores=scores,replay_seconds=perf_counter()-t,
                    external_metrics=subset[chosen],baseline_metrics=subset['baseline'],
                    delta_pp=100*(subset[chosen]['holdout_within_5cm']-subset['baseline']['holdout_within_5cm']))
                rows.append(row);write_json(out/'summary.json',rows)
                print(f'CONTROL replay {scene} {budget:.0%} phase={phase}: {chosen}, delta={row["delta_pp"]:+.3f} pp, scores={scores}',flush=True)

if __name__=='__main__':main()
