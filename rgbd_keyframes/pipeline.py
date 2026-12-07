"""The two retained reconstruction pipelines, with the frozen experiment parameters."""
from pathlib import Path
from dataclasses import asdict
from time import perf_counter
import json
from .selection import SelectionConfig,select_uniform
from .fusion_selection import FusionConfig,select_fusion
from .reconstruction import reconstruct_tsdf
from .surface_reconstruction import supported_poisson

def load_config():
    return json.loads((Path(__file__).resolve().parent.parent/'config/pipeline.json').read_text(encoding='utf8'))

def reconstruct(frames,intr,method,budget_ratio,config=None):
    if method not in ['baseline','adaptive']:raise ValueError('Unknown pipeline')
    cfg=config or load_config();selection=SelectionConfig(budget_ratio)
    start=perf_counter()
    ids,records=(select_uniform(frames,selection) if method=='baseline' else
        select_fusion(frames,intr,selection,FusionConfig(**cfg['selection'])))
    selection_seconds=perf_counter()-start
    result=reconstruct_tsdf(frames,ids,intr,**cfg['baseline' if method=='baseline' else 'fine_tsdf'])
    mesh=result.mesh;surface_seconds=0.
    if method=='adaptive':
        start=perf_counter();mesh=supported_poisson(result.point_cloud,depth=cfg['surface']['poisson_depth'],support=cfg['surface']['max_support_distance_m'])
        surface_seconds=perf_counter()-start
    report=dict(method=method,input_frames=len(frames),selected_frames=len(ids),indices=ids,
        selection_seconds=selection_seconds,reconstruction_seconds=result.elapsed_seconds,completion_seconds=surface_seconds,
        total_seconds=selection_seconds+result.elapsed_seconds+surface_seconds,selection_diagnostics=[asdict(r) for r in records])
    return mesh,report
