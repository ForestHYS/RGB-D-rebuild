import cv2
import numpy as np
from scipy import sparse
from rgbd_keyframes.fusion_selection import (FusionConfig, exchange_optimize,
    coverage_objective, reprojection_features, select_fusion)
from rgbd_keyframes.dataset import CameraIntrinsics, RGBDFrame, load_tum_sequence, inspect_sequence
from rgbd_keyframes.selection import SelectionConfig
from rgbd_keyframes.coverage_selection import temporal_cells
from generate_demo import generate


def test_exact_exchange_and_anchor_quality_floor():
    matrix=sparse.csr_matrix([[1.,0.],[1.,0.],[0.,1.],[1.,0.]])
    anchors=np.array([0,1,3]);cells=np.array([0,1,1,2]);weights=np.ones(2)
    ids,trace=exchange_optimize(matrix,cells,anchors,weights,2.)
    assert ids==[0,2,3]
    before=coverage_objective(np.array([3.,0.]),weights,2.)
    after=coverage_objective(np.array([2.,1.]),weights,2.)
    assert np.isclose(trace['swaps'][0]['gain'],after-before)
    assert np.all(np.diff(trace['objective_trace'])>0)
    stats=np.ones((4,3));stats[2,0]=.8
    assert exchange_optimize(matrix,cells,anchors,weights,2.,stats,.03)[0]==anchors.tolist()


def test_reprojection_rejects_occluded_surface(tmp_path):
    intr=CameraIntrinsics(8,8,8.,8.,3.5,3.5);frames=[]
    for i,z in enumerate([1.,2.]):
        rgb=tmp_path/f'r{i}.png';depth=tmp_path/f'd{i}.png'
        cv2.imwrite(str(rgb),np.zeros((8,8,3),np.uint8))
        cv2.imwrite(str(depth),np.full((8,8),int(z*5000),np.uint16))
        frames.append(RGBDFrame(float(i),rgb,depth,np.eye(4)))
    _,matrix,_=reprojection_features(frames,intr,FusionConfig(sample_step=4))
    assert np.allclose(matrix.toarray(),[[1,1,1,1,0,0,0,0],[0,0,0,0,1,1,1,1]])


def test_fusion_budget_determinism_and_quotas(tmp_path):
    generate(tmp_path,frames=14,width=80,height=60)
    frames=load_tum_sequence(tmp_path);intr=inspect_sequence(tmp_path,frames)
    for representation in ['voxel','reprojection']:
        for ratio in [.3,1.]:
            cfg=SelectionConfig(budget_ratio=ratio);fc=FusionConfig(representation=representation)
            ids,records=select_fusion(frames,intr,cfg,fc)
            anchors,cells=temporal_cells(len(frames),ratio)
            assert len(ids)==len(anchors) and ids[0]==0 and ids[-1]==13
            assert len(set(cells[ids]))==len(anchors)
            assert sum(r.selected for r in records)==len(ids)
            assert ids==select_fusion(frames,intr,cfg,fc)[0]


def test_relaxed_exchanges_keep_endpoints_budget_and_max_gap():
    rng=np.random.default_rng(7)
    matrix=sparse.csr_matrix(rng.random((30,20)))
    anchors,cells=temporal_cells(30,.3)
    ids,trace=exchange_optimize(matrix,cells,anchors,np.ones(20),2.,window_factor=1.5)
    assert ids[0]==0 and ids[-1]==29 and len(set(ids))==len(anchors)
    assert np.diff(ids).max()<=np.ceil(2*29/(len(anchors)-1))
    assert np.all(np.diff(trace['objective_trace'])>0)
