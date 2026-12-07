"""Compare the retained uniform baseline and full adaptive reconstruction pipeline."""
import argparse
import hashlib
from pathlib import Path
from dataclasses import asdict
import numpy as np
import open3d as o3d
from rgbd_keyframes.dataset import load_tum_sequence,inspect_sequence
from rgbd_keyframes.pipeline import reconstruct,load_config
from rgbd_keyframes.reconstruction import reconstruct_tsdf
from rgbd_keyframes.metrics import per_view_metrics,block_comparison,mesh_proxy_metrics,compare_pixels
from rgbd_keyframes.io import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--methods',nargs='+',choices=['baseline','adaptive'],default=['baseline','adaptive'])
    p.add_argument('--budget-ratio',type=float,default=.15)
    p.add_argument('--max-input-frames',type=int,default=300)
    p.add_argument('--evaluate',action='store_true',help='Compute proxy F-score and available external depth metrics')
    p.add_argument('--holdout-suffix',default=None,help='Default: _validation if available, otherwise _holdout')
    args=p.parse_args()
    if not 0<args.budget_ratio<=1 or args.max_input_frames<2:p.error('Invalid frame budget/limit')
    available=load_tum_sequence(args.data)
    if len(available)<2:p.error('Need at least two synchronized input frames')
    input_ids=np.rint(np.linspace(0,len(available)-1,min(len(available),args.max_input_frames))).astype(int).tolist()
    frames=[available[i] for i in input_ids]
    if len({f.depth_path.resolve() for f in frames})!=len(frames):p.error('Duplicate input depth files; prepare unique input observations first')
    intr=inspect_sequence(args.data,frames);config=load_config();test=[]
    suffix=args.holdout_suffix
    if args.evaluate:
        if suffix is None:
            suffix=next((s for s in ['_validation','_holdout'] if (args.data/f'depth{s}.txt').exists()),None)
        if suffix is not None:
            test=load_tum_sequence(args.data,suffix=suffix)
            if len({f.depth_path.resolve() for f in test})!=len(test):p.error('Duplicate evaluation depth files')
            if {f.depth_path.resolve() for f in frames}&{f.depth_path.resolve() for f in test}:p.error('Input and external evaluation depths overlap')
    write_json(args.output/'protocol.json',dict(data=str(args.data.resolve()),input_original_indices=input_ids,
        input_depths=[str(f.depth_path.resolve()) for f in frames],holdout_suffix=suffix,
        evaluation_depths=[str(f.depth_path.resolve()) for f in test],intrinsics=asdict(intr),config=config,
        budget_ratio=args.budget_ratio,methods=list(dict.fromkeys(args.methods)),
        config_sha256=hashlib.sha256((Path(__file__).parent/'config/pipeline.json').read_bytes()).hexdigest(),
        fscore_reference='All input coarse TSDF point cloud proxy, not geometric ground truth',
        timing='Selection + TSDF + completion; evaluation/export excluded. Single-run wall time.'))
    reference=None
    if args.evaluate:
        full=reconstruct_tsdf(frames,list(range(len(frames))),intr,**config['baseline'])
        reference=full.point_cloud;del full
    rows=[];views={};models={}
    for method in dict.fromkeys(args.methods):
        mesh,row=reconstruct(frames,intr,method,args.budget_ratio,config)
        row['selected_original_indices']=[input_ids[i] for i in row['indices']]
        target=args.output/method;target.mkdir(parents=True,exist_ok=True)
        if not o3d.io.write_triangle_mesh(str(target/'mesh.ply'),mesh):raise IOError('Mesh export failed')
        o3d.utility.random.seed(20261207)
        cloud=mesh.sample_points_uniformly(number_of_points=150000)
        if not o3d.io.write_point_cloud(str(target/'point_cloud.ply'),cloud):raise IOError('Point cloud export failed')
        if args.evaluate:
            row.update(mesh_proxy_metrics(mesh,reference))
            if test:
                metrics,v=per_view_metrics(mesh,test,intr);row.update(metrics);views[method]=v
                write_json(target/'per_view.json',v);models[method]=mesh
        write_json(target/'run.json',row);rows.append(row);write_json(args.output/'summary.json',rows)
        print(f'{method}: {row["selected_frames"]}/{len(frames)} frames, {row["total_seconds"]:.2f}s; saved {target}',flush=True)
    if test and set(views)=={'baseline','adaptive'}:
        write_json(args.output/'comparison.json',dict(depth_pass=block_comparison(views['adaptive'],views['baseline']),
            common_pixels=compare_pixels(models['baseline'],models['adaptive'],test,intr)))

if __name__=='__main__':main()
