"""Show identical selected frames with coarse TSDF, fine TSDF and completed surfaces."""
import json
import subprocess
from pathlib import Path
import cv2
import numpy as np
import open3d as o3d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw
import make_tum_comparison as rendering
from rgbd_keyframes.dataset import load_tum_sequence,inspect_sequence
from run_reconstruction_validation import ROOT,dataset
from run_tum_experiments import write_json


def read(p):return json.loads(p.read_text(encoding='utf-8'))


def plots():
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    rows=read(ROOT/'summary.json');fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    methods=['baseline','fine_tsdf','completed'];labels=['原 TSDF','精细 TSDF','精细＋补面']
    for ax,(scene,budget) in zip(axes.T.flat,[(s,b) for s in ['room','desk','pioneer_full'] for b in [.15,.30]]):
        values=[next(r['holdout_within_5cm']*100 for r in rows if r['scene']==scene and r['budget']==budget and r['phase']==0 and r['method']==m) for m in methods]
        bars=ax.bar(labels,values,color=['#4c78a8','#a0b8bf','#7952a3']);ax.bar_label(bars,fmt='%.2f',padding=3)
        ax.set_ylim(0,100);ax.set_ylabel('新留出深度 5 cm 通过率 (%)');ax.set_title(f'{scene} · {budget:.0%}')
        ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('每场景新增 90 个观测 · 同一选帧预算 · 参数冻结后的验证')
    fig.savefig(ROOT/'validation_comparison.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,4),layout='constrained')
    cases=[(s,b) for s in ['room','desk','pioneer_full'] for b in [.15,.30]]
    for offset,phase,color in [(-.22,-.25,'#7895b2'),(0,0,'#7952a3'),(.22,.25,'#a4b8aa')]:
        values=[]
        for scene,budget in cases:
            sub={r['method']:r for r in rows if r['scene']==scene and r['budget']==budget and r['phase']==phase}
            values.append(100*(sub['completed']['holdout_within_5cm']-sub['baseline']['holdout_within_5cm']))
        bars=ax.bar(np.arange(6)+offset,values,width=.22,color=color,label=f'采样偏移 {phase:+.2f}')
        ax.bar_label(bars,fmt='%.2f',fontsize=8,padding=2)
    ax.axhline(0,color='gray',lw=1);ax.set_xticks(np.arange(6),[f'{s}\n{b:.0%}' for s,b in cases]);ax.set_ylabel('相对同位置原 TSDF 的改善 (百分点)');ax.legend(ncols=3)
    fig.savefig(ROOT/'sampling_phase_gains.png',dpi=180);plt.close(fig)


def error_maps():
    root=dataset('room');frames=load_tum_sequence(root,suffix='_validation');intr=inspect_sequence(root,frames)
    scenes=[]
    for name in ['baseline','completed']:
        mesh=o3d.io.read_triangle_mesh(str(ROOT/f'room/budget_15/phase_0/{name}/mesh.ply'))
        scene=o3d.t.geometry.RaycastingScene(nthreads=6);scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh));scenes.append(scene)
    v,u=np.mgrid[:intr.height,:intr.width];camera=np.stack(((u-intr.cx)/intr.fx,(v-intr.cy)/intr.fy,np.ones_like(u)),-1).reshape(-1,3)
    fig,axes=plt.subplots(3,4,figsize=(13,8),layout='constrained');selected=[9,45,81]
    for row,idx in enumerate(selected):
        frame=frames[idx];depth=cv2.imread(str(frame.depth_path),-1).astype(float)/5000;valid=(depth>.05)&(depth<4.)
        axes[row,0].imshow(cv2.cvtColor(cv2.imread(str(frame.rgb_path)),cv2.COLOR_BGR2RGB));axes[row,0].set_title(f'固定观测 {idx+1}/90')
        axes[row,1].imshow(np.ma.masked_where(~valid,depth),cmap='viridis',vmin=0,vmax=4);axes[row,1].set_title('实测深度 0–4 m')
        direction=camera@frame.pose_c2w[:3,:3].T;rays=np.ascontiguousarray(np.c_[np.broadcast_to(frame.pose_c2w[:3,3],direction.shape),direction],dtype=np.float32)
        for col,scene in enumerate(scenes,2):
            pred=scene.cast_rays(o3d.core.Tensor(rays),nthreads=6)['t_hit'].numpy().reshape(depth.shape)
            covered=valid&np.isfinite(pred)&(pred>.05);good=covered&(np.abs(pred-depth)<.05)
            rgb=np.ones((*depth.shape,3))*.94;rgb[valid]=[.20,.20,.20];rgb[covered]=[.83,.32,.29];rgb[good]=[.22,.65,.48]
            axes[row,col].imshow(rgb);axes[row,col].set_title(['原 TSDF','精细 TSDF＋受限补面'][col-2])
        for ax in axes[row]:ax.axis('off')
    fig.suptitle('room · 15%：绿＝误差 <5 cm，红＝误差 ≥5 cm，深灰＝缺失，浅灰＝无有效实测深度')
    fig.savefig(ROOT/'room15_fixed_error_maps.png',dpi=180);plt.close(fig)
    write_json(ROOT/'visual_protocol.json',dict(error_map_indices=selected,selection_rule='Fixed 10%, 50%, 90% positions, no ranking by outcome',pixel_stride=1,metric_stride=4,video='Same input ids, same camera and scale within each scene/budget.'))


def video():
    rendering.PANEL_W=395;rendering.PANEL_H=460
    width,height,fps=1280,720,20;output=ROOT/'reconstruction_comparison.mp4'
    proc=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}','-r',str(fps),'-i','-','-an','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(output)],stdin=subprocess.PIPE)
    methods=[('uniform','baseline','原 TSDF · 3 cm'),('fine','fine_tsdf','精细 TSDF · 1 cm'),('adaptive','completed','精细 TSDF＋受限补面')]
    try:
        for scene,budget in [('room',.15),('room',.30),('desk',.15),('desk',.30)]:
            folder=ROOT/scene/f'budget_{round(100*budget)}'/'phase_0'
            meshes={key:o3d.io.read_triangle_mesh(str(folder/name/'mesh.ply')) for key,name,label in methods}
            metrics={name:read(folder/name/'metrics.json') for key,name,label in methods}
            frames=load_tum_sequence(dataset(scene));renderer=rendering.SharedCameraRenderer(meshes,frames[0].pose_c2w)
            try:
                for i in range(120):
                    image=Image.new('RGB',(width,height),'white');draw=ImageDraw.Draw(image)
                    draw.text((24,18),f'TUM {scene} · {budget:.0%}预算 · 相同 {round(300*budget)}/300 帧，重建方法对比',font=rendering.font(27),fill='#333333')
                    extrinsic=renderer.extrinsic(i*3)
                    for x,(key,name,label) in zip([25,442,859],methods):
                        draw.text((x,76),label,font=rendering.font(22),fill='#444444')
                        image.paste(Image.fromarray(renderer.render(meshes[key],extrinsic)),(x,118))
                        r=metrics[name]
                        draw.text((x,594),f'新留出通过率 {r["holdout_within_5cm"]:.2%}',font=rendering.font(21),fill='#444444')
                        draw.text((x,629),f'本次重建耗时 {r["total_seconds"]:.1f} s',font=rendering.font(19),fill='#666666')
                    draw.text((24,678),'统一相机、缩放和转角；离线展示，不代表实时速度。收益来自重建改进，三列采用完全相同的均匀选帧。',font=rendering.font(18),fill='#666666')
                    proc.stdin.write(np.asarray(image).tobytes())
                    if i in [0,40,80]:image.save(ROOT/f'{scene}_{round(100*budget)}_models_{i*3:03d}.png')
            finally:renderer.close()
            write_json(folder/'video_camera.json',renderer.camera_settings)
            print(f'Rendered {scene} {budget:.0%}',flush=True)
    finally:proc.stdin.close()
    if proc.wait()!=0:raise RuntimeError('Video encoding failed')

if __name__=='__main__':plots();error_maps();video()
