"""Input depth quality statistics and temporal quotas used by fusion selection."""
from dataclasses import dataclass
from math import ceil
import cv2
import numpy as np
from scipy.stats import rankdata

@dataclass
class SelectionDiagnostic:
    index: int
    selected: bool
    quality: float
    valid_depth: float
    reliable_depth: float
    blur: float
    temporal_cell: int
    marginal_gain: float = 0.

def temporal_cells(total,ratio):
    if total<2 or not 0<ratio<=1:raise ValueError('Need two frames and budget in (0, 1]')
    count=min(total,max(2,ceil(total*ratio)))
    anchors=np.rint(np.linspace(0,total-1,count)).astype(int)
    return anchors,np.searchsorted((anchors[:-1]+anchors[1:])/2,np.arange(total),side='left')

def observation_stats(frames):
    stats=[]
    for f in frames:
        gray=cv2.imread(str(f.rgb_path),cv2.IMREAD_GRAYSCALE)
        raw=cv2.imread(str(f.depth_path),cv2.IMREAD_UNCHANGED)
        if gray is None or raw is None:raise FileNotFoundError(str(f.depth_path))
        depth=raw.astype(np.float32)/5000
        valid=(depth>.05)&(depth<4.)
        median=cv2.medianBlur(depth,3)
        reliable=valid&(median>.05)&(np.abs(depth-median)<.02+.01*depth)
        stats.append([float(valid.mean()),float(reliable.mean()),float(cv2.Laplacian(gray,cv2.CV_64F).var())])
    return np.asarray(stats)

def local_quality(stats,cells):
    score=.55*stats[:,0]+.30*stats[:,1]
    for cell in np.unique(cells):
        ids=np.flatnonzero(cells==cell)
        score[ids]+=.15*rankdata(stats[ids,2],method='average')/len(ids)
    return score
