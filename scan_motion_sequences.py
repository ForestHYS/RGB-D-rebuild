"""Find natural low-motion then high-motion clips using poses only, before evaluation."""
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import requests
from scipy.spatial.transform import Rotation

NAMES = ['freiburg1_'+x for x in ['xyz','rpy','360','floor','desk','desk2','room','plant','teddy']]+['freiburg2_'+x for x in ['xyz','rpy','360_hemisphere','desk','large_no_loop','large_with_loop','pioneer_360','pioneer_slam','pioneer_slam2','pioneer_slam3']]+['freiburg3_long_office_household']
ROOT = Path('data/tum/motion_scan')

def scan(name):
    url=f'https://webshare.cvg.cit.tum.de/g/rgbd/dataset/{name.split("_")[0]}/rgbd_dataset_{name}-groundtruth.txt'
    path=ROOT/(name+'.txt')
    if not path.exists():
        r=requests.get(url,timeout=40);r.raise_for_status();path.write_text(r.text,encoding='utf-8')
    a=np.loadtxt(path);a=a[np.r_[True,np.diff(a[:,0])>.00001]]
    t=a[:,0]-a[0,0]; p=a[:,1:4]; rot=Rotation.from_quat(a[:,4:8]).as_matrix()
    # Evaluate poses at about 10 Hz, not image data or reconstruction scores.
    ids=np.unique(np.searchsorted(t,np.arange(0,t[-1],.1)))
    t,p,rot=t[ids],p[ids],rot[ids]
    rows=[]
    for duration in [10,16,20,30,40]:
        for start in np.arange(0,t[-1]-duration,.5):
            halves=[np.flatnonzero((t>=start+j*duration/2)&(t<start+(j+1)*duration/2)) for j in range(2)]
            if min(map(len,halves))<20:continue
            ds=[];rs=[]
            for h in halves:
                ds.append(float(np.max(np.linalg.norm(p[h]-p[h[0]],axis=1))))
                rs.append(float(np.degrees(Rotation.from_matrix(rot[h[0]].T@rot[h]).magnitude()).max()))
            if ds[0]>.10 or rs[0]>10 or (ds[1]<.4 and rs[1]<35):continue
            score=(ds[1]/.08+rs[1]/8)/(ds[0]/.08+rs[0]/8+.1)
            rows.append(dict(sequence=name,start_s=float(start),duration_s=duration,translation_extent_m=ds,rotation_extent_deg=rs,score=score,origin_timestamp=float(a[0,0]),source_url=url))
    rows.sort(key=lambda r:-r['score'])
    print(name, 'matches',len(rows),'best',rows[:1],flush=True)
    return rows[:10]

if __name__=='__main__':
    ROOT.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows=[r for batch in pool.map(scan,NAMES) for r in batch]
    rows.sort(key=lambda r:-r['score'])
    (ROOT/'candidates.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print('TOP',json.dumps(rows[:5],indent=2),flush=True)
