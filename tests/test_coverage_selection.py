import numpy as np
from scipy import sparse
from generate_demo import generate
from rgbd_keyframes.dataset import load_tum_sequence, inspect_sequence
from rgbd_keyframes.selection import SelectionConfig
from rgbd_keyframes.coverage_selection import temporal_cells, greedy_coverage, select_local_quality, select_surface_coverage


def test_coverage_prefers_unseen_surface_and_enforces_cells():
    # Endpoints already observe voxel 0. Candidate 1 duplicates it, candidate 2 adds voxel 1.
    # Two independent candidate frames corroborate the new surface.
    matrix = sparse.csr_matrix([[1.,0.],[1.,0.],[0.,1.],[0.,1.],[1.,0.]])
    selected, _ = greedy_coverage(matrix, np.array([0,1,1,1,2]), np.array([0,1,4]), 2.)
    assert selected == [0,2,4]


def test_new_selectors_budget_temporal_coverage_and_determinism(tmp_path):
    generate(tmp_path, frames=14, width=80, height=60)
    frames=load_tum_sequence(tmp_path); intr=inspect_sequence(tmp_path,frames)
    for ratio in [.3,1.]:
        cfg=SelectionConfig(budget_ratio=ratio)
        anchors,cells=temporal_cells(len(frames),ratio)
        for selector in [select_local_quality,select_surface_coverage]:
            indices, records=selector(frames,intr,cfg)
            assert indices == selector(frames,intr,cfg)[0]
            assert len(indices)==len(anchors) and indices[0]==0 and indices[-1]==13
            assert len(set(cells[indices]))==len(anchors)
            assert sum(r.selected for r in records)==len(anchors)
