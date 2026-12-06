"""Rebuild a TUM budget pair and make a synchronized, common-camera comparison video."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
import subprocess
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont

from rgbd_keyframes.dataset import inspect_sequence, load_tum_sequence
from rgbd_keyframes.evaluation import compare_point_clouds, metrics_dict
from rgbd_keyframes.reconstruction import reconstruct_tsdf, save_reconstruction, to_open3d_intrinsics
from rgbd_keyframes.selection import SelectionConfig, scores_to_dicts, select_adaptive, select_uniform
from run_tum_experiments import holdout_depth_metrics, write_json

METHODS = ['adaptive', 'uniform']
LABELS = {'adaptive': '自适应选帧', 'uniform': '均匀抽帧'}
COLORS = {'adaptive': (103, 7, 117), 'uniform': (45, 98, 153)}
WIDTH, HEIGHT, FPS = 1920, 1080, 25
PANEL_W, PANEL_H = 720, 650
X = {'adaptive': 400, 'uniform': 1160}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def mesh_equal(first, second):
    a, b = np.asarray(first.vertices), np.asarray(second.vertices)
    return (a.shape == b.shape and np.allclose(a, b, rtol=0, atol=1e-7) and
            np.array_equal(np.asarray(first.triangles), np.asarray(second.triangles)) and
            np.allclose(np.asarray(first.vertex_colors), np.asarray(second.vertex_colors), rtol=0, atol=1/255 + 1e-6))


def experiment(args, frames, heldout, intr):
    base = args.experiments / args.sequence
    params = read(base / 'run_config.json')['reconstruction']
    cfg = SelectionConfig(**read(base / f'budget_{round(args.budget*100):02d}' / 'adaptive' / 'selection.json')['config'])
    if cfg.budget_ratio != args.budget:
        raise ValueError('Saved configuration does not match requested budget')
    reference = o3d.io.read_point_cloud(str(base / 'all' / 'point_cloud.ply'))
    rows = []
    for method in METHODS:
        start = perf_counter()
        indices, records = (select_adaptive(frames, intr, cfg) if method == 'adaptive' else select_uniform(frames, cfg))
        elapsed = perf_counter() - start
        expected = round(len(frames) * args.budget)
        if len(indices) != expected:
            raise ValueError(f'{method}: expected {expected} selected frames, got {len(indices)}')
        result = reconstruct_tsdf(frames, indices, intr, **params)
        folder = args.output / method
        save_reconstruction(result, folder)
        write_json(folder / 'selection.json', {'indices': indices, 'timestamps': [frames[i].timestamp for i in indices],
                                              'config': asdict(cfg), 'scores': scores_to_dicts(records)})
        row = {'method': method, 'budget': args.budget, 'selected_frames': len(indices),
               'selection_seconds_single_run': elapsed, 'reconstruction_seconds_single_run': result.elapsed_seconds,
               **metrics_dict(compare_point_clouds(result.point_cloud, reference)),
               **holdout_depth_metrics(result.mesh, heldout, intr)}
        for threshold in [.02, .10]:
            row[f'fscore_{round(threshold*100)}cm'] = compare_point_clouds(result.point_cloud, reference, threshold=threshold).fscore_5cm
        old = base / f'budget_{round(args.budget*100):02d}' / method
        row['same_selection_as_previous_sweep'] = indices == read(old / 'selection.json')['indices']
        row['same_mesh_as_previous_sweep'] = mesh_equal(result.mesh, o3d.io.read_triangle_mesh(str(old / 'mesh.ply')))
        old_metrics = read(old / 'metrics.json')
        row['previous_metric_max_absolute_difference'] = max(abs(row[k]-old_metrics[k]) for k in
            ['fscore_5cm', 'chamfer_m', 'holdout_coverage', 'holdout_within_5cm', 'holdout_mae_m'])
        assert row['same_selection_as_previous_sweep'] and row['same_mesh_as_previous_sweep']
        assert row['previous_metric_max_absolute_difference'] < 1e-7
        write_json(folder / 'metrics.json', row); rows.append(row)
        print(f"{method}: {len(indices)} frames, F5={row['fscore_5cm']:.4f}, holdout={row['holdout_within_5cm']:.4f}, previous output matched", flush=True)
    write_json(args.output / 'experiment.json', {'sequence': args.sequence, 'input_frames': len(frames),
        'holdout_frames': len(heldout), 'budget': args.budget, 'intrinsics': asdict(intr), 'reconstruction': params,
        'input_data': str(args.data), 'reference': str(base / 'all' / 'point_cloud.ply'),
        'reference_type': '300 input-frame proxy, not independent geometry ground truth',
        'timing_note': 'single-run diagnostic, not a warmed timing benchmark', 'results': rows})


class SharedCameraRenderer:
    """One renderer and identical extrinsics for both models; no per-model recentering."""
    def __init__(self, meshes, first_pose):
        self.meshes = {k: copy.deepcopy(v) for k, v in meshes.items()}
        lower = np.min([m.get_min_bound() for m in meshes.values()], axis=0)
        upper = np.max([m.get_max_bound() for m in meshes.values()], axis=0)
        self.center = (lower + upper) / 2
        radius = max(np.linalg.norm(np.asarray(m.vertices) - self.center, axis=1).max() for m in meshes.values())
        self.distance = float(radius / np.sin(np.deg2rad(22.5)) * 1.06)
        delta = first_pose[:3, 3] - self.center
        self.azimuth = float(np.arctan2(delta[1], delta[0]))
        self.elevation = np.deg2rad(32)
        self.vis = o3d.visualization.Visualizer()
        if not self.vis.create_window(width=PANEL_W, height=PANEL_H, visible=False):
            raise RuntimeError('Could not create hidden OpenGL renderer')
        self.current = copy.deepcopy(meshes[METHODS[0]])
        self.vis.add_geometry(self.current)
        opt = self.vis.get_render_option(); opt.background_color = np.array([.91, .93, .95])
        opt.light_on = False; opt.mesh_show_back_face = True
        self.control = self.vis.get_view_control()
        self.parameters = self.control.convert_to_pinhole_camera_parameters()
        focal = (PANEL_H-1) / (2*np.tan(np.deg2rad(22.5)))
        self.parameters.intrinsic = o3d.camera.PinholeCameraIntrinsic(PANEL_W, PANEL_H, focal, focal, (PANEL_W-1)/2, (PANEL_H-1)/2)
        self.camera_settings = {'center_world': self.center.tolist(), 'distance': self.distance,
            'up_world': [0, 0, 1], 'start_azimuth_rad': self.azimuth, 'elevation_deg': 32,
            'vertical_fov_deg': 45, 'viewport': [PANEL_W, PANEL_H], 'bounds': [lower.tolist(), upper.tolist()]}

    def extrinsic(self, degrees):
        a = self.azimuth + np.deg2rad(degrees)
        direction = np.array([np.cos(self.elevation)*np.cos(a), np.cos(self.elevation)*np.sin(a), np.sin(self.elevation)])
        eye = self.center + self.distance * direction
        forward = -direction
        right = np.cross(forward, [0., 0., 1.]); right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        rotation = np.stack([right, down, forward])
        extrinsic = np.eye(4); extrinsic[:3, :3] = rotation; extrinsic[:3, 3] = -rotation @ eye
        return extrinsic

    def render(self, mesh, extrinsic):
        self.vis.remove_geometry(self.current, reset_bounding_box=False)
        self.current = mesh
        self.vis.add_geometry(mesh, reset_bounding_box=False)
        self.parameters.extrinsic = extrinsic
        assert self.control.convert_from_pinhole_camera_parameters(self.parameters, allow_arbitrary=True)
        self.vis.poll_events(); self.vis.update_renderer()
        pixels = np.asarray(self.vis.capture_screen_float_buffer(do_render=True))
        return np.clip(pixels*255, 0, 255).astype(np.uint8)

    def close(self):
        self.vis.destroy_window()


@lru_cache(maxsize=12)
def font(size):
    return ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', size)


def base_canvas(args, results):
    im = Image.new('RGB', (WIDTH, HEIGHT), 'white'); d = ImageDraw.Draw(im)
    purple = COLORS['adaptive']
    d.text((40, 25), f'TUM {args.sequence} · {args.budget:.0%} 关键帧重建对比', fill=purple, font=font(44))
    d.text((40, 94), '相同 RGB-D 输入、相机位姿与 TSDF 参数 · 同步视角比较', fill=(75, 75, 75), font=font(25))
    d.text((40, 155), 'RGB 输入', fill=(65, 65, 65), font=font(28))
    d.text((40, 490), '深度输入', fill=(65, 65, 65), font=font(28))
    for method in METHODS:
        r = results[method]
        d.text((X[method], 153), f"{LABELS[method]} · {r['selected_frames']} / 300 帧", fill=COLORS[method], font=font(32))
        d.text((X[method], 888), f"最终代理 F@5cm  {r['fscore_5cm']:.4f}", fill=COLORS[method], font=font(25))
        d.text((X[method], 928), f"留出深度 5cm 内通过率  {r['holdout_within_5cm']:.2%}", fill=(70, 70, 70), font=font(23))
    d.text((40, 1028), '统一相机、比例与旋转角度；离线过程回放，不代表实时速度。代理 F-score 的参考是 300 帧融合模型。', fill=(85, 85, 85), font=font(22))
    return im


def compose(base, color, depth, renders, idx, total, counts, seconds, stage):
    im = base.copy(); d = ImageDraw.Draw(im)
    im.paste(Image.fromarray(cv2.cvtColor(color, cv2.COLOR_BGR2RGB)), (40, 208))
    depth_preview = cv2.applyColorMap(np.clip(depth.astype(np.float32)/5000/4*255, 0, 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    depth_preview[depth == 0] = [45, 45, 45]
    im.paste(Image.fromarray(cv2.cvtColor(depth_preview, cv2.COLOR_BGR2RGB)), (40, 540))
    d.text((40, 818), f'输入 {idx+1:03d} / {total}', fill=(70, 70, 70), font=font(26))
    d.text((40, 862), f'原序列 t = {seconds:.1f} s', fill=(70, 70, 70), font=font(24))
    for method in METHODS:
        im.paste(Image.fromarray(renders[method]), (X[method], 208))
        d.text((X[method]+16, 222), f'已融合 {counts[method]} 帧', fill=COLORS[method], font=font(22))
    d.text((400, 982), stage, fill=COLORS['adaptive'], font=font(26))
    return im


def write_report(args, measured):
    base = args.experiments / args.sequence
    lines = ['# TUM room：30% 预算复测与同步旋转对比', '',
             '固定原实验的数据、位姿、评分配置与 TSDF 参数；本轮重新运行两种选择器及融合，并核对旧扫描结果。', '',
             '| 预算 | 方法 | 帧数 | 代理 F@5cm | 留出覆盖率 | 留出 5cm 内通过率 | 覆盖像素 MAE / mm |',
             '|---|---|---:|---:|---:|---:|---:|']
    for budget in [15, 30]:
        for method in METHODS:
            r = measured[method] if budget == 30 else read(base / f'budget_{budget}' / method / 'metrics.json')
            lines.append(f"| {budget}% | {LABELS[method]} | {r['selected_frames']} | {r['fscore_5cm']:.4f} | {r['holdout_coverage']:.2%} | {r['holdout_within_5cm']:.2%} | {r['holdout_mae_m']*1000:.2f} |")
    lines += ['', '30% 相比 15% 的覆盖与留出一致性改善，但自适应的留出通过率仍低于均匀。代理 F-score 不代表绝对复原率。', '',
              '视频 1920×1080、25 fps、32 秒：前 12 秒两路逐步融合，2 秒定格，16 秒最终模型同步旋转一周，最后 2 秒定格。',
              '两个模型共享同一世界坐标、相机内外参、旋转中心、距离和角度；显示范围取两个最终模型的联合边界。未做补洞、网格简化或模型各自缩放。',
              '左侧保留实际 RGB / 深度输入；旋转段输入停在最后一帧。使用 TUM 真值位姿，视频为离线过程回放。', '',
              '输入：300 帧、320×240，覆盖同步后完整有效轨迹；留出 40 帧不参与融合；TSDF 体素 3 cm、截断 9 cm、深度上限 4 m。',
              '单轮耗时仅保存为诊断记录，不代替预热复测。视频末端网格与本轮评价网格核对一致。', '',
              '[同步对比视频](TUM_room_30pct_同步旋转对比.mp4) · [最终预览](comparison_poster.png)', '',
              '```powershell', 'python make_tum_comparison.py', '```', '',
              '当前 PPT 未修改。']
    (args.output / 'README.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def make_video(args, frames, intr):
    manifest = read(args.output / 'experiment.json')
    measured = {r['method']: r for r in manifest['results']}
    meshes = {m: o3d.io.read_triangle_mesh(str(args.output / m / 'mesh.ply')) for m in METHODS}
    selected = {m: set(read(args.output / m / 'selection.json')['indices']) for m in METHODS}
    renderer = SharedCameraRenderer(meshes, frames[0].pose_c2w)
    base = base_canvas(args, measured)
    last = frames[-1]; color = cv2.imread(str(last.rgb_path)); depth = cv2.imread(str(last.depth_path), -1)
    counts = {m: len(selected[m]) for m in METHODS}
    camera = renderer.extrinsic(0)
    renders = {m: renderer.render(meshes[m], camera) for m in METHODS}
    preview = compose(base, color, depth, renders, len(frames)-1, len(frames), counts,
                      last.timestamp-frames[0].timestamp, '最终模型 · 统一视角')
    preview.save(args.output / 'comparison_poster.png')
    if args.preview_only:
        renderer.close(); print('Preview saved', flush=True); return
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        renderer.close(); raise RuntimeError('FFmpeg must be on PATH')
    path = args.output / 'TUM_room_30pct_同步旋转对比.mp4'
    command = [ffmpeg, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{WIDTH}x{HEIGHT}',
               '-r', str(FPS), '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '20', '-threads', '6',
               '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)]
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    params = manifest['reconstruction']
    volumes = {m: o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=params['voxel_length'], sdf_trunc=params['sdf_trunc'],
               color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8) for m in METHODS}
    counts = {m: 0 for m in METHODS}; current = {}
    renders = {m: np.full((PANEL_H, PANEL_W, 3), [232, 237, 242], dtype=np.uint8) for m in METHODS}
    pinhole = to_open3d_intrinsics(intr); rendered_frames = 0
    try:
        for idx, frame in enumerate(frames):
            color = cv2.imread(str(frame.rgb_path)); depth = cv2.imread(str(frame.depth_path), -1)
            active = [m for m in METHODS if idx in selected[m]]
            if active:
                rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                    o3d.geometry.Image(np.ascontiguousarray(cv2.cvtColor(color, cv2.COLOR_BGR2RGB))), o3d.geometry.Image(depth),
                    depth_scale=5000, depth_trunc=params['depth_trunc'], convert_rgb_to_intensity=False)
                for method in active:
                    volumes[method].integrate(rgbd, pinhole, np.linalg.inv(frame.pose_c2w))
                    counts[method] += 1; current[method] = volumes[method].extract_triangle_mesh()
                    renders[method] = renderer.render(current[method], camera)
            image = compose(base, color, depth, renders, idx, len(frames), counts, frame.timestamp-frames[0].timestamp, '逐步 TSDF 融合 · 相同输入时刻')
            proc.stdin.write(image.tobytes()); rendered_frames += 1
            if (idx+1) % 100 == 0:
                print(f'Fusion replay: {idx+1}/{len(frames)}', flush=True)
        for method in METHODS:
            assert mesh_equal(current[method], meshes[method]), f'{method}: video model differs from evaluated mesh'
        for _ in range(2*FPS):
            proc.stdin.write(preview.tobytes()); rendered_frames += 1
        for tick, angle in enumerate(np.linspace(0, 360, 16*FPS, endpoint=False)):
            extrinsic = renderer.extrinsic(angle)
            renders = {m: renderer.render(meshes[m], extrinsic) for m in METHODS}
            image = compose(base, color, depth, renders, len(frames)-1, len(frames), counts,
                            last.timestamp-frames[0].timestamp, f'最终模型同步旋转 · {angle:03.0f}° / 360°')
            proc.stdin.write(image.tobytes()); rendered_frames += 1
            if tick % (4*FPS) == 0:
                image.save(args.output / f'rotation_{round(angle):03d}.png')
                print(f'Rotation: {angle:.0f}/360 degrees', flush=True)
        for _ in range(2*FPS):
            proc.stdin.write(preview.tobytes()); rendered_frames += 1
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError('FFmpeg encoding failed')
    finally:
        renderer.close()
        if proc.poll() is None:
            proc.kill(); proc.wait()
    write_json(args.output / 'video_provenance.json', {'file': path.name, 'fps': FPS, 'frames': rendered_frames,
        'duration_seconds': rendered_frames/FPS, 'resolution': [WIDTH, HEIGHT], 'offline_playback': True,
        'same_camera_for_both_methods': True, 'camera': renderer.camera_settings, 'final_mesh_matches_evaluated_models': True,
        'source_frames': len(frames), 'selected_frames': counts, 'model_sha256': {
            m: hashlib.sha256((args.output/m/'mesh.ply').read_bytes()).hexdigest() for m in METHODS}})
    write_report(args, measured)
    print(f'Video complete: {path}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sequence', default='room', choices=['room'])
    p.add_argument('--budget', type=float, default=.30, choices=[.30])
    p.add_argument('--data', type=Path, default=Path('data/tum/rgbd_dataset_freiburg1_room_320'))
    p.add_argument('--experiments', type=Path, default=Path('output/tum_experiments'))
    p.add_argument('--output', type=Path, default=Path('output/tum_room30_comparison'))
    p.add_argument('--reuse-results', action='store_true')
    p.add_argument('--preview-only', action='store_true')
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    frames = load_tum_sequence(args.data); heldout = load_tum_sequence(args.data, suffix='_holdout'); intr = inspect_sequence(args.data, frames)
    assert len(frames) == 300 and len(heldout) == 40 and (intr.width, intr.height) == (320, 240)
    assert not ({f.depth_path for f in frames} & {f.depth_path for f in heldout})
    if not args.reuse_results:
        experiment(args, frames, heldout, intr)
    make_video(args, frames, intr)


if __name__ == '__main__':
    main()
