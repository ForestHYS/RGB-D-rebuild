"""Render videos from actual TUM RGB-D frames and incremental TSDF output."""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont

from rgbd_keyframes.dataset import inspect_sequence, load_tum_sequence
from rgbd_keyframes.reconstruction import to_open3d_intrinsics


class MeshViewer:
    def __init__(self, reference, transform, width=820, height=510):
        self.transform=transform
        self.ref=copy.deepcopy(reference).transform(transform)
        self.vis=o3d.visualization.Visualizer()
        if not self.vis.create_window(width=width,height=height,visible=False):
            raise RuntimeError('Open3D hidden OpenGL window could not be created')
        self.vis.add_geometry(self.ref)
        self.current=self.ref
        options=self.vis.get_render_option();options.background_color=np.asarray([.96,.96,.97])
        options.mesh_show_back_face=True;options.light_on=False
        self.control=self.vis.get_view_control()
        self.control.set_lookat(self.ref.get_axis_aligned_bounding_box().get_center())
        self.control.set_up([0,-1,0]);self.control.set_front([.22,-.25,-1]);self.control.set_zoom(.7)
        self.camera=self.control.convert_to_pinhole_camera_parameters()

    def set_mesh(self, mesh):
        obj=copy.deepcopy(mesh).transform(self.transform)
        obj.compute_vertex_normals()
        self.vis.remove_geometry(self.current,reset_bounding_box=False)
        self.vis.add_geometry(obj,reset_bounding_box=False);self.current=obj
        self.control.convert_from_pinhole_camera_parameters(self.camera,allow_arbitrary=True)

    def frame(self, angle=None):
        if angle is not None:
            a=np.deg2rad(angle)
            self.control.set_front([np.sin(a),-.25,-np.cos(a)])
            self.control.set_up([0,-1,0]);self.control.set_zoom(.7)
        self.vis.poll_events();self.vis.update_renderer()
        im=np.asarray(self.vis.capture_screen_float_buffer(do_render=True))
        return np.clip(im*255,0,255).astype(np.uint8)

    def close(self):self.vis.destroy_window()


def font(size):
    return ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size)


def comparison_panel(name, dest):
    panel=Image.new('RGB',(2460,590),'white');draw=ImageDraw.Draw(panel)
    for i,(key,label) in enumerate([('all','全部 300 输入帧'),('uniform','均匀抽帧 45 帧'),('adaptive','自适应选帧 45 帧')]):
        draw.text((i*820+30,20),f'{name} · {label}',font=font(30),fill=(103,7,117))
        panel.paste(Image.open(dest/f'{name}_{key}.png').convert('RGB'),(i*820,80))
    panel.save(dest/f'{name}_comparison.png')


def canvas(name, color, depth, reconstruction, idx, count, selected_count, is_key, seconds, stage):
    image=Image.new('RGB',(1280,720),'white');d=ImageDraw.Draw(image)
    purple=(103,7,117);gray=(75,75,75)
    d.text((36,23),f'TUM {name}  真实 RGB-D 三维重建',font=font(32),fill=purple)
    d.text((36,79),'RGB 输入',font=font(23),fill=gray)
    image.paste(Image.fromarray(cv2.cvtColor(color,cv2.COLOR_BGR2RGB)),(36,117))
    d.text((36,377),'深度输入',font=font(23),fill=gray)
    depth_m=depth.astype(np.float32)/5000
    scaled=np.clip(depth_m/4*255,0,255).astype(np.uint8)
    colored=cv2.applyColorMap(scaled,cv2.COLORMAP_VIRIDIS);colored[depth==0]=[45,45,45]
    image.paste(Image.fromarray(cv2.cvtColor(colored,cv2.COLOR_BGR2RGB)),(36,415))
    d.text((410,79),stage,font=font(23),fill=gray)
    image.paste(Image.fromarray(reconstruction),(410,117))
    d.text((410,639),f'输入 {idx+1:03d}/{count}   已融合 {selected_count} 帧   原序列 t={seconds:.1f}s',font=font(22),fill=purple)
    d.text((36,677),'离线过程回放，非实时运行速度。相机位姿来自 TUM 真值轨迹。',font=font(18),fill=gray)
    if is_key:d.text((221,79),'选中关键帧',font=font(19),fill=purple)
    return np.asarray(image)


def make_sequence(name,args):
    root=args.data/f'rgbd_dataset_freiburg1_{name}_320';exp=args.experiments/name;dest=args.output;dest.mkdir(parents=True,exist_ok=True)
    frames=load_tum_sequence(root);intr=inspect_sequence(root,frames)
    sample=frames[len(frames)//2]
    cv2.imwrite(str(dest/f'{name}_rgb.png'),cv2.imread(str(sample.rgb_path)))
    sample_depth=cv2.imread(str(sample.depth_path),-1)
    depth_preview=cv2.applyColorMap(np.clip(sample_depth.astype(np.float32)/5000/4*255,0,255).astype(np.uint8),cv2.COLORMAP_VIRIDIS)
    depth_preview[sample_depth==0]=[45,45,45]
    cv2.imwrite(str(dest/f'{name}_depth.png'),depth_preview)
    saved=json.loads((exp/'budget_15'/'adaptive'/'selection.json').read_text())
    selected=set(saved['indices']);config=json.loads((exp/'run_config.json').read_text())['reconstruction']
    reference=o3d.io.read_triangle_mesh(str(exp/'all'/'mesh.ply'))
    transform=np.linalg.inv(frames[0].pose_c2w)
    viewer=MeshViewer(reference,transform)
    # Comparison pictures share fixed bounds, camera and render settings.
    for method in ['all','uniform','adaptive']:
        folder=exp/'all' if method=='all' else exp/'budget_15'/method
        mesh=o3d.io.read_triangle_mesh(str(folder/'mesh.ply'));viewer.set_mesh(mesh)
        Image.fromarray(viewer.frame()).save(dest/f'{name}_{method}.png')
    comparison_panel(name,dest)
    volume=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=config['voxel_length'],sdf_trunc=config['sdf_trunc'],color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    camera=to_open3d_intrinsics(intr)
    path=dest/f'tum_{name}_demo.mp4'
    command=[shutil.which('ffmpeg') or 'ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','25','-i','-','-an','-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
    proc=subprocess.Popen(command,stdin=subprocess.PIPE,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    key_count=0;render=np.full((510,820,3),245,dtype=np.uint8)
    try:
        for idx,f in enumerate(frames):
            color=cv2.imread(str(f.rgb_path));depth=cv2.imread(str(f.depth_path),-1)
            if idx in selected:
                rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.ascontiguousarray(cv2.cvtColor(color,cv2.COLOR_BGR2RGB))),o3d.geometry.Image(depth),depth_scale=5000,depth_trunc=4,convert_rgb_to_intensity=False)
                volume.integrate(rgbd,camera,np.linalg.inv(f.pose_c2w));key_count+=1
                mesh=volume.extract_triangle_mesh()
                if len(mesh.triangles):viewer.set_mesh(mesh);render=viewer.frame()
            im=canvas(name,color,depth,render,idx,len(frames),key_count,idx in selected,f.timestamp-frames[0].timestamp,'自适应选帧 15%  逐步 TSDF 融合')
            proc.stdin.write(im.tobytes())
            if idx==len(frames)-1:Image.fromarray(im).save(dest/f'{name}_poster.png')
        for angle in np.linspace(12,372,100,endpoint=False):
            render=viewer.frame(angle=angle)
            im=canvas(name,color,depth,render,len(frames)-1,len(frames),key_count,False,frames[-1].timestamp-frames[0].timestamp,'最终重建  旋转浏览')
            proc.stdin.write(im.tobytes())
        proc.stdin.close()
        if proc.wait()!=0:raise RuntimeError('ffmpeg failed')
        saved_mesh=o3d.io.read_triangle_mesh(str(exp/'budget_15'/'adaptive'/'mesh.ply'))
        if not (np.array_equal(np.asarray(mesh.triangles),np.asarray(saved_mesh.triangles)) and
                np.allclose(np.asarray(mesh.vertices),np.asarray(saved_mesh.vertices),rtol=0,atol=1e-7)):
            raise AssertionError('Demo final mesh differs from the evaluated experiment output')
    finally:
        viewer.close()
        if proc.poll() is None:proc.kill()
    (dest/f'{name}_demo_metadata.json').write_text(json.dumps({'source':str(root),'selection':str(exp/'budget_15'/'adaptive'/'selection.json'),'input_frames':len(frames),'selected_frames':len(selected),'fps':25,'duration_s':(len(frames)+100)/25,'offline_playback':True,'final_mesh_matches_saved_output':True,'reconstruction':config},indent=2),encoding='utf-8')
    print(f'Video saved: {path}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('data/tum'))
    p.add_argument('--experiments',type=Path,default=Path('output/tum_experiments'))
    p.add_argument('--output',type=Path,default=Path('output/tum_demo'))
    p.add_argument('--sequences',nargs='+',default=['desk','room'])
    a=p.parse_args()
    for name in a.sequences:make_sequence(name,a)
    if a.sequences==['desk','room']:
        manifest=a.output/'concat.txt'
        manifest.write_text("file 'tum_desk_demo.mp4'\nfile 'tum_room_demo.mp4'\n",encoding='utf-8')
        subprocess.run(['ffmpeg','-y','-loglevel','error','-f','concat','-safe','0','-i',str(manifest),'-c','copy','-movflags','+faststart',str(a.output/'TUM真实场景演示.mp4')],check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))


if __name__=='__main__':main()
