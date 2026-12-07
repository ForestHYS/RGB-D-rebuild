"""Observation-supported Poisson completion of fine TSDF points."""
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

def supported_poisson(cloud,depth=8,support=.06):
    if not cloud.has_normals():
        raise ValueError('Consistently oriented input normals are required')
    mesh,density=o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud,depth=depth,scale=1.05,n_threads=6)
    mesh=mesh.crop(cloud.get_axis_aligned_bounding_box())
    distances=cKDTree(np.asarray(cloud.points)).query(np.asarray(mesh.vertices),workers=6)[0]
    mesh.remove_vertices_by_mask(distances>support);mesh.remove_unreferenced_vertices();mesh.compute_vertex_normals()
    if mesh.has_vertex_colors():mesh.vertex_colors=o3d.utility.Vector3dVector(np.clip(np.asarray(mesh.vertex_colors),0,1))
    return mesh
