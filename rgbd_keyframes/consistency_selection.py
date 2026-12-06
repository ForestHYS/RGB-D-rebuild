"""Experimental input-view consistency and signed fusion-error surrogates."""
import cv2
import numpy as np
from scipy import sparse
from .coverage_selection import observations, CoverageConfig, temporal_cells


def signed_features(frames,intr,step=16,truncation=.09):
    stats,_,_=observations(frames,intr,CoverageConfig(),geometry=False)
    depths=[cv2.imread(str(f.depth_path),-1).astype(np.float32)/5000 for f in frames]
    v,u=np.mgrid[0:intr.height:step,0:intr.width:step]
    points=[];rays=[];owners=[]
    for i,(f,d) in enumerate(zip(frames,depths)):
        z=d[v,u];valid=(z>.05)&(z<4.)
        ray=np.stack(((u[valid]-intr.cx)/intr.fx,(v[valid]-intr.cy)/intr.fy,np.ones(valid.sum())),1)
        points.append((ray*z[valid,None])@f.pose_c2w[:3,:3].T+f.pose_c2w[:3,3])
        rays.append(ray@f.pose_c2w[:3,:3].T);owners.append(np.full(valid.sum(),i))
    points=np.concatenate(points);rays=np.concatenate(rays);owners=np.concatenate(owners)
    indices=[];errors=[];indptr=[0];quality=[]
    for i,(f,d) in enumerate(zip(frames,depths)):
        p=(points-f.pose_c2w[:3,3])@f.pose_c2w[:3,:3];z=p[:,2]
        alpha=rays@f.pose_c2w[:3,2]
        safe=np.maximum(z,.05)
        x=np.rint(intr.fx*p[:,0]/safe+intr.cx).astype(int)
        y=np.rint(intr.fy*p[:,1]/safe+intr.cy).astype(int)
        valid=(z>.05)&(z<4.)&(x>=0)&(x<intr.width)&(y>=0)&(y<intr.height)&(alpha>.25)
        ids=np.flatnonzero(valid);obs=d[y[ids],x[ids]];delta=obs-z[ids]
        present=(obs>.05)&(obs<4.)
        # Local-neighbour agreement normalized by comparable visible pixels;
        # self observations are excluded from this quality estimate.
        nearby=(np.abs(owners[ids]-i)<=4)&(owners[ids]!=i)&present&(np.abs(delta)<.15)
        quality.append(float(np.exp(-np.abs(delta[nearby])/.03).mean()) if nearby.any() else 0.)
        keep=present&(np.abs(delta)<truncation)
        indices.append(ids[keep]);errors.append((delta[keep]/alpha[ids[keep]]).astype(np.float32))
        indptr.append(indptr[-1]+int(keep.sum()))
    indices=np.concatenate(indices);data=np.concatenate(errors)
    shape=(len(frames),len(points))
    weight=sparse.csr_matrix((np.ones(len(data),np.float32),indices,indptr),shape=shape)
    error=sparse.csr_matrix((data,indices,indptr),shape=shape)
    return stats,np.asarray(quality),weight,error


def select_quality(stats,quality,ratio,mode='consistency'):
    anchors,cells=temporal_cells(len(stats),ratio)
    score=stats[:,0] if mode=='valid' else stats[:,0]*(.25+.75*quality)
    selected=anchors.copy()
    for cell in range(1,len(anchors)-1):
        ids=np.flatnonzero(cells==cell)
        selected[cell]=max(ids,key=lambda i:(score[i],-abs(i-anchors[cell]),-i))
    return selected.tolist()


def signed_utility(count,error,tau,sigma):
    mean=np.divide(error,count,out=np.zeros_like(error),where=count>1e-8)
    return -np.expm1(-np.maximum(count,0)/tau)*np.exp(-.5*(mean/sigma)**2)


def signed_exchange(weight,error,stats,ratio,tau=1.,sigma=.03,passes=3):
    """Approximate zero-crossing error: preserve signs when averaging evidence.

    This is a local projective approximation to TSDF, not an exact TSDF model.
    Gains are evaluated exactly for this surrogate; heldout data never enter.
    """
    anchors,cells=temporal_cells(weight.shape[0],ratio);selected=anchors.copy()
    count=np.asarray(weight[selected].sum(axis=0)).ravel().astype(float)
    total=np.asarray(error[selected].sum(axis=0)).ravel().astype(float)
    trace=[float(signed_utility(count,total,tau,sigma).sum())];swaps=[]
    for sweep in range(passes):
        changed=False
        for cell in range(1,len(anchors)-1):
            old=int(selected[cell]);wr=weight.getrow(old);er=error.getrow(old)
            basecount=count.copy();basetotal=total.copy()
            basecount[wr.indices]-=wr.data;basetotal[er.indices]-=er.data
            baseutil=signed_utility(basecount,basetotal,tau,sigma)
            def gain(i):
                w=weight.getrow(i);e=error.getrow(i)
                assert np.array_equal(w.indices,e.indices)
                ix=w.indices
                return float((signed_utility(basecount[ix]+w.data,basetotal[ix]+e.data,tau,sigma)-baseutil[ix]).sum())
            best=old;bestgain=gain(old);oldgain=bestgain
            for i in np.flatnonzero(cells==cell):
                if np.any(stats[i,:2]<stats[anchors[cell],:2]-.03):continue
                value=gain(i)
                if value>bestgain+1e-8:best=int(i);bestgain=value
            if best!=old:
                wr=weight.getrow(best);er=error.getrow(best)
                count=basecount;total=basetotal;count[wr.indices]+=wr.data;total[er.indices]+=er.data
                selected[cell]=best;changed=True
                trace.append(float(signed_utility(count,total,tau,sigma).sum()))
                swaps.append(dict(old=old,new=best,gain=bestgain-oldgain))
        if not changed:break
    return sorted(selected.tolist()),dict(objective=trace,swaps=swaps)
