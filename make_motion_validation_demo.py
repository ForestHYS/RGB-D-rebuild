"""Render the real 10-second RGB clip and common-camera model comparisons."""
import json
import subprocess
from pathlib import Path
import cv2
import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont
from rgbd_keyframes.dataset import load_tum_sequence
from run_motion_validation import DATA, OUT, METHODS, LABELS, COLORS
from make_tum_comparison import SharedCameraRenderer

def font(size):return ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size)

def main():
    frames=load_tum_sequence(DATA);prep=json.loads((DATA/'preparation.json').read_text());rows=json.loads((OUT/'summary.json').read_text())
    times=np.array([f.timestamp-prep['start_timestamp'] for f in frames])
    ids={(b,m):json.loads((OUT/f'budget_{b}'/m/'selection.json').read_text())['indices'] for b in [15,30] for m in METHODS}
    width,height,fps=1280,720,25
    video=OUT/'低运动到高运动_真实片段.mp4'
    proc=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}','-r',str(fps),'-i','-','-an','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE)
    for k in range(10*fps):
        t=k/fps;i=int(np.argmin(abs(times-t)))
        canvas=Image.new('RGB',(width,height),'#F7F8FA');draw=ImageDraw.Draw(canvas)
        draw.text((28,14),'TUM Pioneer SLAM3：真实连续 10 秒片段',font=font(30),fill='#172534')
        image=Image.fromarray(cv2.cvtColor(cv2.imread(str(frames[i].rgb_path)),cv2.COLOR_BGR2RGB)).resize((640,480))
        canvas.paste(image,(28,76));draw.text((28,568),f'片段时间 {t:.2f} s / 10.00 s   |   '+('前半段：低运动' if t<5 else '后半段：移动与转向'),font=font(22),fill='#172534')
        draw.text((704,76),'前 5 秒 → 后 5 秒',font=font(25),fill='#172534')
        motion=json.loads((OUT/'motion.json').read_text())
        draw.text((704,119),f'平移范围 {motion["early"]["translation_extent_m"]*100:.1f} → {motion["late"]["translation_extent_m"]*100:.1f} cm',font=font(21),fill='#384859')
        draw.text((704,154),f'旋转范围 {motion["early"]["rotation_extent_deg"]:.1f}° → {motion["late"]["rotation_extent_deg"]:.1f}°',font=font(21),fill='#384859')
        for bi,b in enumerate([15,30]):
            y=220+bi*175;draw.text((704,y),f'{b}% 预算：选中帧的时间分布',font=font(21),fill='#172534')
            for j,m in enumerate(METHODS):
                yy=y+42+j*29;draw.text((704,yy-12),LABELS[m],font=font(17),fill=COLORS[j])
                x0,x1=820,1235
                draw.line((x0,yy,x1,yy),fill='#CCCCCC',width=1)
                for ix in ids[b,m]:
                    xx=x0+(x1-x0)*times[ix]/10
                    draw.line((xx,yy-6,xx,yy+6),fill=COLORS[j],width=2)
                xx=x0+(x1-x0)*t/10;draw.ellipse((xx-4,yy-4,xx+4,yy+4),fill='#101820')
        draw.text((28,642),'原始时间顺序，无拼接、无重复静止帧；片段按运动特征选取。',font=font(21),fill='#384859')
        draw.text((28,675),'图像按原时间戳播放；展示帧由实验候选帧就近取样。',font=font(18),fill='#596777')
        if k==125:canvas.save(OUT/'video_preview.png')
        proc.stdin.write(np.asarray(canvas).tobytes())
    proc.stdin.close()
    if proc.wait()!=0:raise RuntimeError('ffmpeg failed')
    meshes={f'{b}_{m}':o3d.io.read_triangle_mesh(str(OUT/f'budget_{b}'/m/'mesh.ply')) for b in [15,30] for m in METHODS}
    meshes['adaptive']=meshes['15_adaptive']
    renderer=SharedCameraRenderer(meshes,frames[0].pose_c2w)
    try:
        for angle in [0,90]:
            canvas=Image.new('RGB',(2240,1180),'white');d=ImageDraw.Draw(canvas)
            d.text((24,14),'同一相机、同一尺度：所有方法完整模型对比',font=font(32),fill='#172534')
            ext=renderer.extrinsic(angle)
            for bi,b in enumerate([15,30]):
                for j,m in enumerate(METHODS):
                    x=j*560;y=66+bi*550
                    pixels=renderer.render(meshes[f'{b}_{m}'],ext)
                    canvas.paste(Image.fromarray(pixels).resize((554,500)),(x,y+38))
                    r=next(r for r in rows if r['budget']==b/100 and r['method']==m)
                    d.text((x+12,y),f'{b}% {LABELS[m]} | 留出 {r["holdout_within_5cm"]:.1%}',font=font(23),fill=COLORS[j])
            canvas.save(OUT/f'model_comparison_{angle}.png')
        (OUT/'render_camera.json').write_text(json.dumps(renderer.camera_settings,indent=2))
    finally:renderer.close()
    print('Video and model comparisons complete',flush=True)

if __name__=='__main__':main()
