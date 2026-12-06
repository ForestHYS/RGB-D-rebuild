"""Oriented selected-frame points and observation-supported Poisson surfaces."""
import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


def oriented_input_cloud(frames,indices,intr,voxel=.015,step=2):
    v,u=np.mgrid[:intr.height,:intr.width]
    points=[];normals=[];colors=[]
    for i in indices:
        f=frames[i];depth=cv2.imread(str(f.depth_path),-1).astype(np.float32)/5000
        rgb=cv2.cvtColor(cv2.imread(str(f.rgb_path)),cv2.COLOR_BGR2RGB)/255.
        p=np.stack(((u-intr.cx)*depth/intr.fx,(v-intr.cy)*depth/intr.fy,depth),-1)
        horizontal=p[1:-1,2:]-p[1:-1,:-2];vertical=p[2:,1:-1]-p[:-2,1:-1]
        n=np.cross(horizontal,vertical);length=np.linalg.norm(n,axis=2)
        z=depth[1:-1,1:-1]
        valid=(z>.05)&(z<4.)&(length>1e-10)
        for adjacent in [depth[1:-1,2:],depth[1:-1,:-2],depth[2:,1:-1],depth[:-2,1:-1]]:
            valid&=(adjacent>.05)&(np.abs(adjacent-z)<.03+.01*z)
        sample=np.zeros_like(valid);sample[::step,::step]=True;valid&=sample
        pp=p[1:-1,1:-1][valid];nn=n[valid]/length[valid,None]
        nn[np.einsum('ij,ij->i',nn,pp)>0]*=-1
        points.append(pp@f.pose_c2w[:3,:3].T+f.pose_c2w[:3,3]);normals.append(nn@f.pose_c2w[:3,:3].T)
        colors.append(rgb[1:-1,1:-1][valid])
    cloud=o3d.geometry.PointCloud()
    cloud.points=o3d.utility.Vector3dVector(np.concatenate(points));cloud.normals=o3d.utility.Vector3dVector(np.concatenate(normals))
    cloud.colors=o3d.utility.Vector3dVector(np.concatenate(colors))
    cloud=cloud.voxel_down_sample(voxel);cloud.normalize_normals()
    return cloud


def supported_poisson(cloud,depth=8,support=.06):
    if not cloud.has_normals():
        raise ValueError('Consistently oriented input normals are required')
    mesh,density=o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud,depth=depth,scale=1.05,n_threads=6)
    mesh=mesh.crop(cloud.get_axis_aligned_bounding_box())
    distances=cKDTree(np.asarray(cloud.points)).query(np.asarray(mesh.vertices),workers=6)[0]
    mesh.remove_vertices_by_mask(distances>support);mesh.remove_unreferenced_vertices();mesh.compute_vertex_normals()
    if mesh.has_vertex_colors():mesh.vertex_colors=o3d.utility.Vector3dVector(np.clip(np.asarray(mesh.vertex_colors),0,1))
    return mesh


def prune_free_space(mesh,frames,indices,intr,tolerance=.05):
    """Discard completion vertices contradicted by observed free space.

    A point behind a measured surface is occluded, not evidence against it.
    Keep at least one consistent observation and no more free-space conflicts
    than consistent observations. Only selected frame depth images are read.
    """
    import copy
    vertices=np.asarray(mesh.vertices)
    supports=np.zeros(len(vertices),np.int32);conflicts=np.zeros(len(vertices),np.int32)
    for i in indices:
        f=frames[i];depth=cv2.imread(str(f.depth_path),-1).astype(np.float32)/5000
        p=(vertices-f.pose_c2w[:3,3])@f.pose_c2w[:3,:3];z=p[:,2];safe=np.maximum(z,.05)
        x=np.rint(intr.fx*p[:,0]/safe+intr.cx).astype(int);y=np.rint(intr.fy*p[:,1]/safe+intr.cy).astype(int)
        visible=(z>.05)&(z<4.)&(x>=0)&(x<intr.width)&(y>=0)&(y<intr.height)
        ids=np.flatnonzero(visible);observed=depth[y[ids],x[ids]]
        valid=(observed>.05)&(observed<4.);ids=ids[valid];delta=observed[valid]-z[ids]
        supports[ids]+=np.abs(delta)<tolerance
        conflicts[ids]+=delta>tolerance
    remove=(supports==0)|(conflicts>supports)
    result=copy.deepcopy(mesh);result.remove_vertices_by_mask(remove);result.remove_unreferenced_vertices();result.compute_vertex_normals()
    return result,dict(vertices_before=len(vertices),vertices_removed=int(remove.sum()),
        supported_vertices=int((supports>0).sum()),free_space_rejected=int((conflicts>supports).sum()))
