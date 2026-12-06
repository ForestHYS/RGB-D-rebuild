"""Budgeted local quality and confidence-weighted surface coverage selectors.

Only candidate input observations are used; no reference mesh or held-out images.
Coverage borrows the new-voxel idea of Vox-Fusion, with an explicit concave
multi-observation objective and one frame per temporal cell added here.
"""
from dataclasses import dataclass
from math import ceil

import cv2
import numpy as np
from scipy import sparse
from scipy.stats import rankdata


@dataclass(frozen=True)
class CoverageConfig:
    sample_step: int = 8
    voxel_size: float = .08
    repetition_tau: float = 2.0
    depth_trunc: float = 4.0


@dataclass
class SelectionDiagnostic:
    index: int
    selected: bool
    quality: float
    valid_depth: float
    reliable_depth: float
    blur: float
    temporal_cell: int
    marginal_gain: float = 0.0


def temporal_cells(total, ratio):
    if total < 2 or not 0 < ratio <= 1:
        raise ValueError('Need at least two frames and budget in (0,1]')
    k = min(total, max(2, ceil(total * ratio)))
    anchors = np.rint(np.linspace(0, total-1, k)).astype(int)
    boundaries = (anchors[:-1] + anchors[1:]) / 2
    return anchors, np.searchsorted(boundaries, np.arange(total), side='left')


def observations(frames, intr, cfg, geometry=False):
    if cfg.sample_step < 1 or cfg.voxel_size <= 0 or cfg.repetition_tau <= 0:
        raise ValueError('Sampling step, voxel size and repetition tau must be positive')
    stats, voxels, confidences = [], [], []
    v, u = np.mgrid[0:intr.height:cfg.sample_step, 0:intr.width:cfg.sample_step]
    for frame in frames:
        gray = cv2.imread(str(frame.rgb_path), cv2.IMREAD_GRAYSCALE)
        raw = cv2.imread(str(frame.depth_path), cv2.IMREAD_UNCHANGED)
        if gray is None or raw is None:
            raise FileNotFoundError(str(frame.depth_path))
        depth = raw.astype(np.float32) / 5000
        valid = (depth > .05) & (depth < cfg.depth_trunc)
        # Local depth coherence, with a depth-dependent tolerance; no filling.
        median = cv2.medianBlur(depth, 3)
        residual = np.abs(depth-median)
        reliable = valid & (median > .05) & (residual < .02 + .01*depth)
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        stats.append([float(valid.mean()), float(reliable.mean()), blur])
        if geometry:
            z = depth[v, u]; keep = reliable[v, u]
            points = np.stack(((u[keep]-intr.cx)*z[keep]/intr.fx,
                               (v[keep]-intr.cy)*z[keep]/intr.fy, z[keep]), axis=1)
            world = points @ frame.pose_c2w[:3, :3].T + frame.pose_c2w[:3, 3]
            cells = np.floor(world/cfg.voxel_size).astype(np.int32)
            confidence = np.exp(-residual[v, u][keep]/(.02+.01*z[keep])) / (1+(z[keep]/3)**2)
            # One frame contributes at most one observation per voxel.
            unique, inverse = np.unique(cells, axis=0, return_inverse=True)
            q = np.zeros(len(unique), dtype=np.float64)
            np.maximum.at(q, inverse, confidence)
            voxels.append(unique); confidences.append(q)
    return np.asarray(stats), voxels, confidences


def local_quality(stats, cells):
    score = .55*stats[:, 0] + .30*stats[:, 1]
    for cell in np.unique(cells):
        ids = np.flatnonzero(cells == cell)
        # Relative ranks avoid the old blur>=100 saturation; tied frames tie.
        score[ids] += .15 * rankdata(stats[ids, 2], method='average') / len(ids)
    return score


def select_local_quality(frames, intr, config, coverage_config=CoverageConfig()):
    anchors, cells = temporal_cells(len(frames), config.budget_ratio)
    stats, _, _ = observations(frames, intr, coverage_config)
    quality = local_quality(stats, cells)
    chosen = [0, len(frames)-1]
    for cell in range(1, len(anchors)-1):
        ids = np.flatnonzero(cells == cell)
        best = max(ids, key=lambda i: (quality[i], -abs(i-anchors[cell]), -i))
        chosen.append(int(best))
    selected = set(chosen)
    records = [SelectionDiagnostic(i, i in selected, float(quality[i]), *map(float, stats[i]), int(cells[i])) for i in range(len(frames))]
    return sorted(selected), records


def greedy_coverage(matrix, cells, anchors, tau):
    """Maximize sum_v w_v*(1-exp(-sum_i q_iv/tau)) with cell quotas.

    Isolated voxels get lower support weights; endpoints are mandatory.
    This is constrained greedy, not a claim of globally optimal selection.
    """
    if tau <= 0:
        raise ValueError('tau must be positive')
    count = np.asarray(matrix.getnnz(axis=0)).ravel()
    weights = np.minimum(count/3., 1.)
    contribution = matrix.copy(); contribution.data = -np.expm1(-contribution.data/tau)
    selected = [0, matrix.shape[0]-1]; occupied = {int(cells[i]) for i in selected}
    total = np.asarray(matrix[selected].sum(axis=0)).ravel()
    gains = np.zeros(matrix.shape[0])
    while len(selected) < len(anchors):
        values = contribution @ (weights*np.exp(-total/tau))
        allowed = np.array([c not in occupied for c in cells])
        values[~allowed] = -np.inf
        best_value = np.max(values)
        tied = np.flatnonzero(values == best_value)
        best = min(tied, key=lambda i: (abs(i-anchors[cells[i]]), i))
        selected.append(int(best)); occupied.add(int(cells[best])); gains[best] = values[best]
        row = matrix.getrow(best); total[row.indices] += row.data
    return sorted(selected), gains


def select_surface_coverage(frames, intr, config, coverage_config=CoverageConfig()):
    cfg = coverage_config
    anchors, cells = temporal_cells(len(frames), config.budget_ratio)
    stats, voxels, confidence = observations(frames, intr, cfg, geometry=True)
    quality = local_quality(stats, cells)
    lengths = [len(x) for x in voxels]
    all_cells = np.concatenate(voxels)
    _, inverse = np.unique(all_cells, axis=0, return_inverse=True)
    rows = np.repeat(np.arange(len(frames)), lengths)
    values = np.concatenate([q*(.85+.15*quality[i]) for i, q in enumerate(confidence)])
    width = int(inverse.max()+1) if len(inverse) else 0
    matrix = sparse.csr_matrix((values, (rows, inverse)), shape=(len(frames), width))
    chosen, gains = greedy_coverage(matrix, cells, anchors, cfg.repetition_tau)
    selected = set(chosen)
    records = [SelectionDiagnostic(i, i in selected, float(quality[i]), *map(float, stats[i]), int(cells[i]), float(gains[i])) for i in range(len(frames))]
    return chosen, records
