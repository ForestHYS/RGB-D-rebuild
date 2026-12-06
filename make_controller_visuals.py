"""Final two-panel demo uses the actual quality-controller outputs."""
import json
import subprocess
from pathlib import Path
import numpy as np
import open3d as o3d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw
import make_tum_comparison as rendering
from rgbd_keyframes.dataset import load_tum_sequence
from run_reconstruction_validation import dataset
from run_tum_experiments import write_json

ROOT=Path('output/controller_validation')
LABELS={'baseline':'保留原 TSDF','fine_tsdf':'采用精细 TSDF','completed':'采用精细 TSDF＋受限补面'}


def read(p):return json.loads(p.read_text(encoding='utf-8'))


def plot():
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    rows=read(ROOT/'summary.json');fig,axes=plt.subplots(2,4,figsize=(15,7.8),layout='constrained')
    for col,scene in enumerate(['room','desk','desk2','pioneer_full']):
        for row,budget in enumerate([.15,.30]):
            ax=axes[row,col];sub={r['method']:r for r in rows if r['scene']==scene and r['budget']==budget and r['phase']==0}
            values=[100*sub[m]['holdout_within_5cm'] for m in ['baseline','controlled']]
            bars=ax.bar(['原 TSDF','质量控制方案'],values,color=['#4c78a8','#7952a3']);ax.bar_label(bars,fmt='%.2f',padding=3)
            ax.set_ylim(0,100);ax.set_title(f'{scene} · {budget:.0%}');ax.set_ylabel('5 cm 深度通过率 (%)');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('desk2：冻结后新录制验证；其余：控制器开发检查。均为相同融合帧数预算。',fontsize=13)
    fig.savefig(ROOT/'controller_comparison.png',dpi=180);plt.close(fig)


def video():
    rendering.PANEL_W=590;rendering.PANEL_H=490
    width,height,fps=1280,720,20
    proc=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}','-r',str(fps),'-i','-','-an','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(ROOT/'controlled_reconstruction_demo.mp4')],stdin=subprocess.PIPE)
    try:
        for scene,budget in [(s,b) for s in ['room','desk','desk2','pioneer_full'] for b in [.15,.30]]:
            folder=ROOT/scene/f'budget_{round(100*budget)}'/'phase_0'
            meshes={'uniform':o3d.io.read_triangle_mesh(str(folder/'baseline/mesh.ply')),
                    'adaptive':o3d.io.read_triangle_mesh(str(folder/'controlled/mesh.ply'))}
            results={m:read(folder/m/'metrics.json') for m in ['baseline','controlled']}
            data=dataset(scene) if scene!='desk2' else Path('data/tum/rgbd_dataset_freiburg1_desk2_320')
            frames=load_tum_sequence(data);renderer=rendering.SharedCameraRenderer(meshes,frames[0].pose_c2w)
            try:
                for i in range(120):
                    im=Image.new('RGB',(width,height),'white');draw=ImageDraw.Draw(im)
                    draw.text((24,15),f'{scene} · {budget:.0%}预算 · 同样融合 {round(300*budget)}/300 帧',font=rendering.font(29),fill='#333333')
                    draw.text((24,61),'原 TSDF · 3 cm',font=rendering.font(24),fill='#4c78a8')
                    draw.text((665,61),LABELS[results['controlled']['selected_stage']],font=rendering.font(24),fill='#7952a3')
                    ex=renderer.extrinsic(i*3)
                    for x,key,method in [(24,'uniform','baseline'),(665,'adaptive','controlled')]:
                        im.paste(Image.fromarray(renderer.render(meshes[key],ex)),(x,103))
                        r=results[method]
                        draw.text((x,603),f'外部深度通过率 {r["holdout_within_5cm"]:.2%}    本次耗时 {r["total_seconds"]:.1f} s',font=rendering.font(21),fill='#444444')
                    draw.text((24,650),'同一相机、比例和旋转角度；控制器另用 32 个未融合输入帧检查质量。离线展示，不代表实时速度。',font=rendering.font(18),fill='#666666')
                    role='冻结后新录制验证' if scene=='desk2' else '控制器开发检查（先前已查看该录制）'
                    draw.text((24,682),f'评价角色：{role}；外部留出深度不参与控制器决策。',font=rendering.font(17),fill='#777777')
                    proc.stdin.write(np.asarray(im).tobytes())
                    if i in [0,40,80]:im.save(ROOT/f'{scene}_{round(100*budget)}_comparison_{i*3:03d}.png')
            finally:renderer.close()
            write_json(folder/'video_camera.json',renderer.camera_settings)
            print(f'Rendered controlled {scene} {budget:.0%}',flush=True)
    finally:proc.stdin.close()
    if proc.wait()!=0:raise RuntimeError('Video encoder failed')

if __name__=='__main__':plot();video()
