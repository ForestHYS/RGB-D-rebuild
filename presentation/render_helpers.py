import copy
from functools import lru_cache
import numpy as np
import open3d as o3d
from PIL import ImageFont
METHODS=["baseline","adaptive"]
PANEL_W=600
PANEL_H=490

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


