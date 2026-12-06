"""Audit plots, fixed-view depth error maps and synchronized reconstruction video."""
import json
import subprocess
from pathlib import Path
import cv2
import numpy as np
import open3d as o3d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
import make_tum_comparison as rendering
from rgbd_keyframes.dataset import load_tum_sequence, inspect_sequence
from run_tum_experiments import write_json

ROOT=Path('output/fusion_audit')


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def plots():
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    rows=read(ROOT/'summary.json')
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    names=['uniform','uniform_phase_minus','uniform_phase_plus','surface_coverage','local_quality','fusion']
    labels=['均匀','均匀偏移−','均匀偏移+','三维覆盖','局部质量','新融合']
    for ax,(scene,budget) in zip(axes.flat,[('room',.15),('room',.30),('desk',.15),('desk',.30)]):
        subset={r['method']:r for r in rows if r['scene']==scene and r['budget']==budget}
        values=[100*subset[n]['holdout_within_5cm'] for n in names]
        bars=ax.bar(labels,values,color=['#4c78a8']*3+['#888888','#b8a08c','#7952a3'])
        ax.bar_label(bars,fmt='%.2f',padding=2,fontsize=9);ax.set_ylim(0,100)
        ax.set_title(f'{scene} · {budget:.0%} · 新增 120 个观测')
        ax.set_ylabel('深度 5 cm 通过率 (%)');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.savefig(ROOT/'audit_comparison.png',dpi=180);plt.close(fig)
    base=read(ROOT/'room/budget_15/uniform/per_view.json');new=read(ROOT/'room/budget_15/fusion/per_view.json')
    delta=[100*(n['close_5']-b['close_5'])/b['valid'] for b,n in zip(base,new)]
    t=[r['timestamp']-base[0]['timestamp'] for r in base]
    fig,ax=plt.subplots(figsize=(12,3.7),layout='constrained')
    ax.axhline(0,color='gray',lw=1);ax.plot(t,delta,color='#7952a3',lw=1)
    ax.scatter(t,delta,c=['#31966c' if d>0 else '#ce5858' for d in delta],s=10)
    ax.set(xlabel='轨迹时间 (s)',ylabel='新融合 − 均匀 (百分点)',title='room · 15%：全部 120 个新增观测的逐视角差异')
    fig.savefig(ROOT/'room15_per_view_gain.png',dpi=180);plt.close(fig)


def error_maps():
    root=Path('data/tum/rgbd_dataset_freiburg1_room_320');frames=load_tum_sequence(root,suffix='_audit');intr=inspect_sequence(root,frames)
    scenes=[]
    for name in ['uniform','fusion']:
        mesh=o3d.io.read_triangle_mesh(str(ROOT/f'room/budget_15/{name}/mesh.ply'))
        scene=o3d.t.geometry.RaycastingScene(nthreads=6);scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh));scenes.append(scene)
    v,u=np.mgrid[0:intr.height,0:intr.width]
    camera=np.stack(((u-intr.cx)/intr.fx,(v-intr.cy)/intr.fy,np.ones_like(u)),-1).reshape(-1,3)
    fig,axes=plt.subplots(3,4,figsize=(13,8),layout='constrained')
    selected=[12,60,108]  # fixed 10%, 50%, 90% positions, not ranked by improvement
    for row,idx in enumerate(selected):
        frame=frames[idx];depth=cv2.imread(str(frame.depth_path),-1).astype(np.float32)/5000
        valid=(depth>.05)&(depth<4.)
        axes[row,0].imshow(cv2.cvtColor(cv2.imread(str(frame.rgb_path)),cv2.COLOR_BGR2RGB))
        axes[row,0].set_title(f'新增观测 {idx+1}/120 · RGB')
        axes[row,1].imshow(np.ma.masked_where(~valid,depth),vmin=0,vmax=4,cmap='viridis');axes[row,1].set_title('实测深度 (0–4 m)')
        directions=camera@frame.pose_c2w[:3,:3].T
        rays=np.ascontiguousarray(np.c_[np.broadcast_to(frame.pose_c2w[:3,3],directions.shape),directions],dtype=np.float32)
        for col,scene in enumerate(scenes,2):
            pred=scene.cast_rays(o3d.core.Tensor(rays),nthreads=6)['t_hit'].numpy().reshape(depth.shape)
            covered=valid&np.isfinite(pred)&(pred>.05);correct=covered&(np.abs(pred-depth)<.05)
            colors=np.ones((*depth.shape,3),dtype=float)*.94
            colors[valid]=[.20,.20,.20];colors[covered]=[.83,.32,.29];colors[correct]=[.22,.65,.48]
            axes[row,col].imshow(colors);axes[row,col].set_title(['均匀','新融合'][col-2]+' · 深度误差分类')
        for ax in axes[row]:ax.axis('off')
    fig.suptitle('固定轨迹位置的深度检验：绿 <5 cm，红 ≥5 cm，深灰缺失，浅灰无有效实测深度',fontsize=12)
    fig.savefig(ROOT/'room15_error_maps.png',dpi=180);plt.close(fig)
    write_json(ROOT/'visual_protocol.json',dict(error_map_audit_indices=selected,selection_rule='Fixed 10%, 50%, 90% positions, no result-based ranking',pixel_stride=1,metric_stride=4))


def video():
    rendering.PANEL_W=560;rendering.PANEL_H=490
    meshes={'uniform':o3d.io.read_triangle_mesh(str(ROOT/'room/budget_15/uniform/mesh.ply')),
            'adaptive':o3d.io.read_triangle_mesh(str(ROOT/'room/budget_15/fusion/mesh.ply'))}
    frames=load_tum_sequence(Path('data/tum/rgbd_dataset_freiburg1_room_320'))
    renderer=rendering.SharedCameraRenderer(meshes,frames[0].pose_c2w)
    metrics={n:read(ROOT/f'room/budget_15/{n}/metrics.json') for n in ['uniform','fusion']}
    width,height,fps=1200,700,24
    path=ROOT/'room15_fusion_comparison.mp4'
    proc=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}','-r',str(fps),'-i','-','-an','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
    try:
        for i in range(240):
            im=Image.new('RGB',(width,height),'white');draw=ImageDraw.Draw(im)
            draw.text((25,15),'TUM room · 相同 45 / 300 帧预算 · 最终模型同步旋转',font=rendering.font(26),fill='#333333')
            extrinsic=renderer.extrinsic(i*360/240)
            for x,key,name,label in [(25,'uniform','uniform','均匀抽帧'),(615,'adaptive','fusion','新融合：深度一致性覆盖替换')]:
                draw.text((x,62),label,font=rendering.font(23),fill='#333333')
                im.paste(Image.fromarray(renderer.render(meshes[key],extrinsic)),(x,104))
                r=metrics[name]
                draw.text((x,607),f'新增观测通过率 {r["holdout_within_5cm"]:.2%}   代理 F {r["fscore_5cm"]:.4f}',font=rendering.font(20),fill='#444444')
            draw.text((25,654),'同一相机与缩放比例；离线展示。改进主要体现为局部覆盖/深度一致性，不代表外观有巨大差异。',font=rendering.font(19),fill='#666666')
            proc.stdin.write(np.asarray(im).tobytes())
            if i in [0,80,160]:im.save(ROOT/f'room15_models_{i*360//240:03d}.png')
    finally:
        renderer.close();proc.stdin.close()
    if proc.wait()!=0:raise RuntimeError('ffmpeg failed')
    write_json(ROOT/'video_camera.json',renderer.camera_settings)

if __name__=='__main__':
    plots();error_maps();video();print('Fusion figures and 10-second video complete',flush=True)
