"""Frozen-config audit on new same-trajectory observations and scene transfer."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
import open3d as o3d
from rgbd_keyframes.dataset import load_tum_sequence, inspect_sequence
from rgbd_keyframes.selection import SelectionConfig, select_uniform
from rgbd_keyframes.coverage_selection import select_surface_coverage, select_local_quality
from rgbd_keyframes.fusion_selection import FusionConfig, select_fusion
from rgbd_keyframes.reconstruction import reconstruct_tsdf, save_reconstruction
from rgbd_keyframes.evaluation import compare_point_clouds, metrics_dict
from run_tum_experiments import write_json


def per_view_metrics(mesh,frames,intr,stride=4):
    scene=o3d.t.geometry.RaycastingScene(nthreads=6)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    v,u=np.mgrid[0:intr.height:stride,0:intr.width:stride]
    camera=np.stack(((u-intr.cx)/intr.fx,(v-intr.cy)/intr.fy,np.ones_like(u)),-1).reshape(-1,3)
    rows=[]
    for frame in frames:
        truth=cv2.imread(str(frame.depth_path),-1)[::stride,::stride].astype(np.float32).ravel()/5000
        valid=(truth>.05)&(truth<4.)
        directions=camera@frame.pose_c2w[:3,:3].T
        rays=np.ascontiguousarray(np.c_[np.broadcast_to(frame.pose_c2w[:3,3],directions.shape),directions],dtype=np.float32)
        prediction=scene.cast_rays(o3d.core.Tensor(rays),nthreads=6)['t_hit'].numpy()
        covered=valid&np.isfinite(prediction)&(prediction>.05)
        errors=np.abs(prediction[covered]-truth[covered])
        row=dict(timestamp=frame.timestamp,valid=int(valid.sum()),covered=int(covered.sum()),
            error_sum=float(errors.sum()),clipped_error_sum=float(np.minimum(errors,.10).sum()+.10*(valid.sum()-covered.sum())))
        for cm in [2,5,10]:row[f'close_{cm}']=int((errors<cm/100).sum())
        rows.append(row)
    valid=sum(r['valid'] for r in rows);covered=sum(r['covered'] for r in rows)
    metrics=dict(holdout_frames=len(rows),holdout_coverage=covered/valid,
        holdout_mae_m=sum(r['error_sum'] for r in rows)/covered,
        clipped_mae_with_missing_m=sum(r['clipped_error_sum'] for r in rows)/valid)
    for cm in [2,5,10]:metrics[f'holdout_within_{cm}cm']=sum(r[f'close_{cm}'] for r in rows)/valid
    return metrics,rows


def block_comparison(candidate,base):
    assert [r['timestamp'] for r in candidate]==[r['timestamp'] for r in base]
    delta=np.array([c['close_5']-b['close_5'] for c,b in zip(candidate,base)])
    valid=np.array([c['valid'] for c in candidate]);assert np.array_equal(valid,[r['valid'] for r in base])
    # Twelve contiguous temporal blocks. Resample blocks rather than pixels.
    blocks=np.array_split(np.arange(len(valid)),12)
    sums=np.array([[delta[b].sum(),valid[b].sum()] for b in blocks])
    draws=np.random.default_rng(20261207).integers(0,len(blocks),size=(4000,len(blocks)))
    values=sums[draws].sum(axis=1);boot=100*values[:,0]/values[:,1]
    return dict(delta_pp=float(100*delta.sum()/valid.sum()),
        temporal_block_bootstrap_95_pp=np.quantile(boot,[.025,.975]).tolist(),
        improved_views=int((delta>0).sum()),worse_views=int((delta<0).sum()),
        per_block_delta_pp=(100*sums[:,0]/sums[:,1]).tolist(),
        note='Descriptive paired temporal-block bootstrap, not independent-scene significance.')


def phase_uniform(frames,cfg,offset):
    ids,_=select_uniform(frames,cfg)
    step=(len(frames)-1)/(len(ids)-1)
    ids=np.rint(np.linspace(0,len(frames)-1,len(ids))+offset*step).astype(int)
    ids[0]=0;ids[-1]=len(frames)-1
    return ids.tolist(),[]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scenes',nargs='+',default=['room','desk'])
    p.add_argument('--output',type=Path,default=Path('output/fusion_audit'))
    p.add_argument('--repeats',type=int,default=3)
    a=p.parse_args();frozen_path=Path('experiments/fusion_frozen.json')
    frozen=json.loads(frozen_path.read_text());fc=FusionConfig(**frozen['config'])
    source_paths=[frozen_path,Path('rgbd_keyframes/fusion_selection.py'),Path(__file__)]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    write_json(a.output/'protocol.json',dict(frozen=frozen,source_sha256=hashes,
        timing='One warmup and 3 alternating-order repeats, features rebuilt each invocation; no disk feature cache. CPU only.',
        primary='New-observation pass rate at 5 cm, missing prediction counts as failure.',
        limitation='Same trajectories and known TUM poses; no unseen-scene claim.'))
    summary=[]
    for scene in a.scenes:
        root=Path(f'data/tum/rgbd_dataset_freiburg1_{scene}_320')
        frames=load_tum_sequence(root);audit=load_tum_sequence(root,suffix='_audit');old=load_tum_sequence(root,suffix='_holdout')
        assert len(audit)==120
        assert not ({f.depth_path for f in audit}&{f.depth_path for f in frames+old})
        intr=inspect_sequence(root,frames)
        reference=o3d.io.read_point_cloud(f'output/tum_experiments/{scene}/all/point_cloud.ply')
        params=dict(voxel_length=.03,sdf_trunc=.09,depth_trunc=4.)
        for budget in [.15,.30]:
            cfg=SelectionConfig(budget_ratio=budget)
            selectors=dict(uniform=lambda:select_uniform(frames,cfg),
                uniform_phase_minus=lambda:phase_uniform(frames,cfg,-.25),
                uniform_phase_plus=lambda:phase_uniform(frames,cfg,.25),
                surface_coverage=lambda:select_surface_coverage(frames,intr,cfg),
                local_quality=lambda:select_local_quality(frames,intr,cfg),
                fusion=lambda:select_fusion(frames,intr,cfg,fc))
            perviews={};indices={};rows={}
            for name,selector in selectors.items():
                t=perf_counter();ids,_=selector();elapsed=perf_counter()-t
                assert len(ids)==len(set(ids))==round(len(frames)*budget) and ids[0]==0 and ids[-1]==len(frames)-1
                result=reconstruct_tsdf(frames,ids,intr,**params)
                folder=a.output/scene/f'budget_{round(100*budget)}'/name
                save_reconstruction(result,folder)
                metrics,views=per_view_metrics(result.mesh,audit,intr)
                row=dict(scene=scene,budget=budget,method=name,selected_frames=len(ids),indices=ids,
                    selection_seconds_first=elapsed,reconstruction_seconds_first=result.elapsed_seconds,
                    **metrics,**metrics_dict(compare_point_clouds(result.point_cloud,reference)))
                rows[name]=row;indices[name]=ids;perviews[name]=views
                write_json(folder/'per_view.json',views);write_json(folder/'metrics.json',row)
                summary.append(row);write_json(a.output/'summary.json',summary)
                print(f'AUDIT {scene} {budget:.0%} {name}: pass={row["holdout_within_5cm"]:.5f} F={row["fscore_5cm"]:.5f} MAE={row["holdout_mae_m"]*1000:.2f}',flush=True)
            comparisons={name:block_comparison(perviews[name],perviews['uniform']) for name in selectors if name!='uniform'}
            write_json(a.output/scene/f'budget_{round(100*budget)}'/'comparisons.json',comparisons)
            print(f'Paired comparison: {scene} {budget:.0%} {comparisons["fusion"]}',flush=True)
            timings=[]
            for repeat in range(-1,a.repeats):
                order=['uniform','surface_coverage','fusion']
                if repeat%2:order.reverse()
                for name in order:
                    t=perf_counter();ids,_=selectors[name]();selection=perf_counter()-t
                    assert ids==indices[name]
                    result=reconstruct_tsdf(frames,ids,intr,**params)
                    if repeat>=0:timings.append(dict(method=name,repeat=repeat,selection=selection,reconstruction=result.elapsed_seconds,total=selection+result.elapsed_seconds))
                print(f'{scene} {budget:.0%} timing round {repeat} complete',flush=True)
            write_json(a.output/scene/f'budget_{round(100*budget)}'/'timing.json',timings)
            for name in ['uniform','surface_coverage','fusion']:
                for key in ['selection','reconstruction','total']:
                    rows[name][key+'_seconds_median']=float(np.median([r[key] for r in timings if r['method']==name]))
                write_json(a.output/scene/f'budget_{round(100*budget)}'/name/'metrics.json',rows[name])
            write_json(a.output/'summary.json',summary)
    assert hashes=={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}

if __name__=='__main__':main()
