"""Depth preprocessing using only the selected observations; no holdouts."""
from dataclasses import replace
import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp


def depth_time_poses(frames,groundtruth_path):
    """Interpolate ground-truth poses at actual depth-file timestamps.

    Raw TUM metadata is required: prepared lists use associated RGB-pose time.
    This is a synchronization correction, not a learned/calibrated time shift.
    """
    gt=np.loadtxt(groundtruth_path);times=gt[:,0];relative=times-times[0]
    query=np.array([float(f.depth_path.stem) for f in frames])-times[0]
    if np.any(query<relative[0]) or np.any(query>relative[-1]):
        raise ValueError('Depth timestamp outside groundtruth; extrapolation forbidden')
    rotations=Slerp(relative,Rotation.from_quat(gt[:,4:8]))(query).as_matrix()
    translations=np.stack([np.interp(query,relative,gt[:,i]) for i in range(1,4)],1)
    result=[]
    for f,r,t,stamp in zip(frames,rotations,translations,query+times[0]):
        pose=np.eye(4);pose[:3,:3]=r;pose[:3,3]=t
        result.append(replace(f,timestamp=float(stamp),pose_c2w=pose))
    return result


def process_depths(frames,indices,intr,mode='bilateral'):
    """Return uint16 depth arrays indexed by the ORIGINAL selected frame ids.

    Temporal mode averages only depth-consistent observations from up to four
    neighbouring selected frames, gated by 10 cm. It does not read unselected
    depth images or fill original missing pixels.
    """
    depths={i:cv2.imread(str(frames[i].depth_path),-1).astype(np.float32)/5000 for i in indices}
    output={}
    v,u=np.mgrid[0:intr.height,0:intr.width]
    ray=np.stack(((u-intr.cx)/intr.fx,(v-intr.cy)/intr.fy,np.ones_like(u)),-1).reshape(-1,3)
    for position,i in enumerate(indices):
        depth=depths[i];valid=(depth>.05)&(depth<4.)
        if mode=='median':
            filtered=cv2.medianBlur(depth,3);filtered[~valid]=0
            filtered[valid&(filtered<=.05)]=depth[valid&(filtered<=.05)]
        elif mode=='bilateral':
            filtered=cv2.bilateralFilter(depth,5,.04,2.);filtered[~valid]=0
        elif mode in ['temporal','temporal_median']:
            ids=np.flatnonzero(valid.ravel());z=depth.ravel()[ids]
            target=frames[i];world=(ray[ids]*z[:,None])@target.pose_c2w[:3,:3].T+target.pose_c2w[:3,3]
            directions=ray[ids]@target.pose_c2w[:3,:3].T
            total=z.copy();weight=np.ones(len(z));candidates=[z]
            for j in indices[max(0,position-2):min(len(indices),position+3)]:
                if j==i:continue
                source=frames[j];p=(world-source.pose_c2w[:3,3])@source.pose_c2w[:3,:3]
                alpha=directions@source.pose_c2w[:3,2];safe=np.maximum(p[:,2],.05)
                x=np.rint(intr.fx*p[:,0]/safe+intr.cx).astype(int);y=np.rint(intr.fy*p[:,1]/safe+intr.cy).astype(int)
                keep=(p[:,2]>.05)&(p[:,2]<4.)&(alpha>.25)&(x>=0)&(x<intr.width)&(y>=0)&(y<intr.height)
                ix=np.flatnonzero(keep);obs=depths[j][y[ix],x[ix]];delta=obs-p[ix,2]
                good=(obs>.05)&(obs<4.)&(np.abs(delta)<.10)
                ix=ix[good];delta=delta[good]
                corrected=z[ix]+delta/alpha[ix]
                w=np.exp(-.5*(delta/.04)**2)
                total[ix]+=w*corrected;weight[ix]+=w
                candidate=np.full(len(z),np.nan);candidate[ix]=corrected;candidates.append(candidate)
            filtered=np.zeros_like(depth)
            filtered.ravel()[ids]=(np.nanmedian(np.stack(candidates),axis=0) if mode=='temporal_median' else total/weight)
        else:raise ValueError(mode)
        output[i]=np.clip(np.rint(filtered*5000),0,65535).astype(np.uint16)
    return output
