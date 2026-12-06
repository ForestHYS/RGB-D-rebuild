"""Frozen reconstruction protocol: untouched views, sampling phases, third trajectory."""
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import open3d as o3d
import psutil
from rgbd_keyframes.dataset import load_tum_sequence,inspect_sequence
from rgbd_keyframes.selection import SelectionConfig
from rgbd_keyframes.reconstruction import reconstruct_tsdf,save_reconstruction
from rgbd_keyframes.surface_reconstruction import supported_poisson
from rgbd_keyframes.evaluation import compare_point_clouds,metrics_dict
from run_fusion_audit import phase_uniform,per_view_metrics,block_comparison
from run_tum_experiments import write_json

ROOT=Path('output/reconstruction_validation')


def dataset(scene):
    if scene=='pioneer_full':return Path('data/tum/rgbd_dataset_freiburg2_pioneer_slam3_full_320')
    return Path(f'data/tum/rgbd_dataset_freiburg1_{scene}_320')


def mesh_proxy_metrics(mesh,reference):
    o3d.utility.random.seed(20261207)
    cloud=mesh.sample_points_uniformly(number_of_points=150000)
    return metrics_dict(compare_point_clouds(cloud,reference))


def main():
    frozen_path=Path('experiments/reconstruction_frozen.json');frozen=json.loads(frozen_path.read_text())
    paths=[frozen_path,Path(__file__),Path('rgbd_keyframes/reconstruction.py'),Path('rgbd_keyframes/surface_reconstruction.py')]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    write_json(ROOT/'protocol.json',dict(frozen=frozen,source_sha256=hashes,phases=[0,-.25,.25],
        fscore='Same deterministic 150k uniform surface samples for each candidate mesh; 300-input coarse TSDF point cloud proxy, not ground truth. Only phase 0 to save evaluation time.',
        timing='Per-run wall time, serial execution; includes input IO, fusion/extraction, Poisson and support trimming. Excludes evaluation/export. No cached reconstruction advertised as zero cost.'))
    summary=[];comparisons={}
    for scene in ['room','desk','pioneer_full']:
        root=dataset(scene);frames=load_tum_sequence(root);intr=inspect_sequence(root,frames)
        validation=load_tum_sequence(root,suffix='_validation')
        assert len(frames)==300 and len(validation)==90
        assert not ({f.depth_path for f in frames}&{f.depth_path for f in validation})
        if scene!='pioneer_full':
            old=load_tum_sequence(root,suffix='_holdout')+load_tum_sequence(root,suffix='_audit')
            assert not ({f.depth_path for f in old}&{f.depth_path for f in validation})
        all_result=reconstruct_tsdf(frames,list(range(300)),intr,**frozen['baseline'])
        reference=all_result.point_cloud
        metrics,views=per_view_metrics(all_result.mesh,validation,intr)
        write_json(ROOT/scene/'all300_metrics.json',dict(**metrics,reconstruction_seconds=all_result.elapsed_seconds))
        save_reconstruction(all_result,ROOT/scene/'all300')
        print(f'FINAL {scene} ALL300: pass={metrics["holdout_within_5cm"]:.5f}',flush=True)
        for budget in [.15,.30]:
            for phase in [0,-.25,.25]:
                ids,_=phase_uniform(frames,SelectionConfig(budget_ratio=budget),phase)
                assert len(ids)==len(set(ids))==round(300*budget) and ids[0]==0 and ids[-1]==299
                folder=ROOT/scene/f'budget_{round(100*budget)}'/f'phase_{phase}'
                base=reconstruct_tsdf(frames,ids,intr,**frozen['baseline'])
                fine=reconstruct_tsdf(frames,ids,intr,**frozen['fine_tsdf'])
                t=perf_counter();completed=supported_poisson(fine.point_cloud,depth=frozen['surface']['poisson_depth'],support=frozen['surface']['max_support_distance_m']);surface_time=perf_counter()-t
                candidates={'baseline':(base.mesh,base.elapsed_seconds),'fine_tsdf':(fine.mesh,fine.elapsed_seconds),
                    'completed':(completed,fine.elapsed_seconds+surface_time)}
                perviews={}
                for name,(mesh,elapsed) in candidates.items():
                    target=folder/name;target.mkdir(parents=True,exist_ok=True)
                    o3d.io.write_triangle_mesh(str(target/'mesh.ply'),mesh)
                    metrics,views=per_view_metrics(mesh,validation,intr);perviews[name]=views
                    row=dict(scene=scene,budget=budget,phase=phase,method=name,indices=ids,total_seconds=elapsed,
                        fine_tsdf_seconds=fine.elapsed_seconds if name=='completed' else None,
                        surface_seconds=surface_time if name=='completed' else None,
                        vertices=len(mesh.vertices),triangles=len(mesh.triangles),**metrics)
                    if phase==0:row.update(mesh_proxy_metrics(mesh,reference))
                    summary.append(row);write_json(target/'metrics.json',row);write_json(target/'per_view.json',views);write_json(ROOT/'summary.json',summary)
                    print(f'FINAL {scene} {budget:.0%} phase={phase} {name}: pass={metrics["holdout_within_5cm"]:.5f} MAE={metrics["holdout_mae_m"]*1000:.2f} clipped={metrics["clipped_mae_with_missing_m"]*1000:.2f} time={elapsed:.2f}',flush=True)
                comp={name:block_comparison(perviews[name],perviews['baseline']) for name in ['fine_tsdf','completed']}
                key=f'{scene}_{round(100*budget)}_{phase}';comparisons[key]=comp
                write_json(folder/'comparisons.json',comp);write_json(ROOT/'comparisons.json',comparisons)
                print(f'DELTA {key}: {comp["completed"]["delta_pp"]:+.3f} pp, interval={comp["completed"]["temporal_block_bootstrap_95_pp"]}',flush=True)
                del base,fine,completed,candidates
    memory=psutil.Process().memory_info()
    write_json(ROOT/'process_memory.json',dict(rss_end_mb=memory.rss/1024**2,
        peak_working_set_mb=getattr(memory,'peak_wset',memory.rss)/1024**2,note='Whole validation process, includes retained reference/model evaluation; not a per-method memory benchmark.'))
    assert hashes=={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    write_json(ROOT/'COMPLETED.json',dict(source_hashes_verified=True,cases=len(summary),comparisons=len(comparisons)))

if __name__=='__main__':main()
