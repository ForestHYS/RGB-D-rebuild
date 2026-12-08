"""Presentation-only media from archived room15 meshes; does not rerun reconstruction."""
import sys,json,subprocess
from pathlib import Path
import cv2
import numpy as np
import open3d as o3d
from PIL import Image,ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import render_helpers as rendering
from rgbd_keyframes.dataset import load_tum_sequence

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/presentation_final';ASSET=OUT/'assets'
ASSET.mkdir(parents=True,exist_ok=True)
P='#670775';B='#326B9B'

def main():
    rendering.PANEL_W=590;rendering.PANEL_H=590
    paths={'baseline':ROOT/'output/combined_selection_fine/room/budget_15/uniform_coarse/mesh.ply',
        'adaptive':ROOT/'output/combined_selection_completed/room/budget_15/mesh.ply'}
    meshes={k:o3d.io.read_triangle_mesh(str(p)) for k,p in paths.items()}
    frames=load_tum_sequence(ROOT/'data/tum/rgbd_dataset_freiburg1_room_320')
    renderer=rendering.SharedCameraRenderer(meshes,frames[0].pose_c2w)
    fps=15;count=360
    cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1600x900','-r',str(fps),'-i','-','-an','-vf','scale=1280:720','-c:v','libx264','-crf','29','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'room15_同步旋转对比.mp4')]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for i in range(count):
            idx=round(i*(len(frames)-1)/(count-1));f=frames[idx]
            rgb=cv2.cvtColor(cv2.imread(str(f.rgb_path)),cv2.COLOR_BGR2RGB)
            raw=cv2.imread(str(f.depth_path),-1)
            depth=cv2.applyColorMap(np.clip(raw.astype(float)/5000/4*255,0,255).astype(np.uint8),cv2.COLORMAP_VIRIDIS)
            depth[raw==0]=0;depth=cv2.cvtColor(depth,cv2.COLOR_BGR2RGB)
            im=Image.new('RGB',(1600,900),'white');d=ImageDraw.Draw(im)
            d.text((24,14),'TUM room · 15%预算 · 45 / 300帧',font=rendering.font(36),fill=P)
            d.text((24,92),'原始 RGB-D 输入',font=rendering.font(26),fill='#242424')
            d.text((370,92),'Baseline · 均匀＋普通 TSDF',font=rendering.font(27),fill=B)
            d.text((990,92),'Adaptive · 融合选帧＋精细补面',font=rendering.font(27),fill=P)
            im.paste(Image.fromarray(rgb),(24,160));im.paste(Image.fromarray(depth),(24,440))
            ex=renderer.extrinsic(i*360/count)
            for key,x in [('baseline',370),('adaptive',990)]:
                pixels=renderer.render(meshes[key],ex);im.paste(Image.fromarray(pixels),(x,150))
                if i in [0,120,240]:Image.fromarray(pixels).save(ASSET/f'{key}_{i:03d}.png')
            d.text((24,713),f'输入帧 {idx+1:03d} / 300',font=rendering.font(24),fill='#242424')
            d.text((370,778),'深度通过率 74.76%   F-score 80.93%',font=rendering.font(26),fill=B)
            d.text((990,778),'深度通过率 81.85%   F-score 87.04%',font=rendering.font(26),fill=P)
            d.text((370,831),'同一相机、比例和旋转角度',font=rendering.font(24),fill='#242424')
            proc.stdin.write(np.asarray(im).tobytes())
            if i in [0,120,240]:im.resize((1280,720)).save(ASSET/f'room_comparison_{i:03d}.png')
            if i%90==0:print(f'Rendered {i}/{count}',flush=True)
    finally:
        proc.stdin.close();renderer.close()
    if proc.wait()!=0:raise RuntimeError('Video encoding failed')
    (OUT/'demo_camera.json').write_text(json.dumps(dict(**renderer.camera_settings,source_meshes={k:str(v) for k,v in paths.items()},frames=count,fps=fps,seconds=count/fps),indent=2),encoding='utf8')
    for kind in ['rgb','depth']:
        path=frames[150].rgb_path if kind=='rgb' else frames[150].depth_path
        image=cv2.imread(str(path),-1)
        if kind=='depth':
            raw=image;image=cv2.applyColorMap(np.clip(raw.astype(float)/5000/4*255,0,255).astype(np.uint8),cv2.COLORMAP_VIRIDIS);image[raw==0]=0
        cv2.imwrite(str(ASSET/f'room_{kind}.png'),image)
    print('Video and actual-output stills saved.',flush=True)

if __name__=='__main__':main()
