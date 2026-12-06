"""Input-only coverage optimization. No reference or held-out observations.

Two representations: world voxels, or depth-consistent input-view samples.
Coordinate exchanges start from uniform temporal coverage and evaluate the
exact removal-plus-addition gain of a concave coverage objective.
"""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy import sparse
from .coverage_selection import (CoverageConfig, observations, local_quality,
                                 temporal_cells, SelectionDiagnostic)


@dataclass(frozen=True)
class FusionConfig:
    representation: str = 'reprojection'
    sample_step: int = 16
    voxel_size: float = .04
    tau: float = .5
    depth_tolerance: float = .05
    quality_drop: float = .03
    passes: int = 3
    support_weight: bool = False
    window_factor: float = 0.


def voxel_features(frames, intr, cfg):
    stats, voxels, confidence = observations(frames, intr,
        CoverageConfig(sample_step=8, voxel_size=cfg.voxel_size), geometry=True)
    _, inverse = np.unique(np.concatenate(voxels), axis=0, return_inverse=True)
    rows = np.repeat(np.arange(len(frames)), [len(v) for v in voxels])
    width = int(inverse.max()+1) if len(inverse) else 0
    matrix = sparse.csr_matrix((np.concatenate(confidence), (rows, inverse)),
                              shape=(len(frames), width))
    weights = np.minimum(np.asarray(matrix.getnnz(axis=0)).ravel()/3., 1.) if cfg.support_weight else np.ones(width)
    return stats, matrix, weights


def reprojection_features(frames, intr, cfg):
    """Column = one valid depth pixel from an input view, not a world voxel.

    A source frame supports that column if its measured depth agrees with
    the projected 3-D point. Occluded and out-of-view points contribute zero.
    Soft confidence is triangular within the configured depth tolerance.
    All targets are input frames; no mesh is built during selection.
    """
    stats, _, _ = observations(frames, intr, CoverageConfig(), geometry=False)
    depths = [cv2.imread(str(f.depth_path), -1).astype(np.float32)/5000 for f in frames]
    v, u = np.mgrid[0:intr.height:cfg.sample_step, 0:intr.width:cfg.sample_step]
    world = []
    for f, depth in zip(frames, depths):
        z = depth[v, u]; valid = (z > .05) & (z < 4.)
        p = np.stack(((u[valid]-intr.cx)*z[valid]/intr.fx,
                      (v[valid]-intr.cy)*z[valid]/intr.fy, z[valid]), axis=1)
        world.append(p @ f.pose_c2w[:3,:3].T + f.pose_c2w[:3,3])
    world = np.concatenate(world).astype(np.float32)
    indices, data, indptr = [], [], [0]
    for f, depth in zip(frames, depths):
        p = (world-f.pose_c2w[:3,3]) @ f.pose_c2w[:3,:3]
        z = p[:,2]; safe = np.where(z > .05, z, 1.)
        x = np.rint(intr.fx*p[:,0]/safe+intr.cx).astype(np.int32)
        y = np.rint(intr.fy*p[:,1]/safe+intr.cy).astype(np.int32)
        inside = (z > .05) & (z < 4.) & (x >= 0) & (x < intr.width) & (y >= 0) & (y < intr.height)
        ids = np.flatnonzero(inside)
        observed = depth[y[ids], x[ids]]
        delta = np.abs(observed-z[ids])
        keep = (observed > .05) & (observed < 4.) & (delta < cfg.depth_tolerance)
        indices.append(ids[keep]);data.append((1-delta[keep]/cfg.depth_tolerance).astype(np.float32))
        indptr.append(indptr[-1]+int(keep.sum()))
    matrix = sparse.csr_matrix((np.concatenate(data), np.concatenate(indices), indptr),
                              shape=(len(frames), len(world)))
    return stats, matrix, np.ones(len(world), dtype=np.float32)


def coverage_objective(total, weights, tau):
    return float(np.dot(weights, -np.expm1(-total/tau)))


def exchange_optimize(matrix, cells, anchors, weights, tau, stats=None,
                      quality_drop=.03, passes=3, window_factor=0.):
    """Exact coordinate ascent with fixed temporal quotas and endpoints.

    A quality floor is relative to the original uniform anchor, preventing
    cumulative erosion. Only strictly improving exchanges are accepted.
    """
    if tau <= 0 or passes < 0 or quality_drop < 0:
        raise ValueError('Invalid exchange configuration')
    matrix = matrix.astype(np.float64).tocsr()
    selected = np.asarray(anchors).copy()
    total = np.asarray(matrix[selected].sum(axis=0)).ravel()
    trace = [coverage_objective(total, weights, tau)]
    swaps = []
    spacing = (matrix.shape[0]-1)/(len(anchors)-1)
    for sweep in range(passes):
        changed = False
        for cell in range(1, len(anchors)-1):
            old = int(selected[cell]); oldrow = matrix.getrow(old)
            base = total.copy();base[oldrow.indices] -= oldrow.data
            residual = weights*np.exp(-base/tau)
            oldgain = float(np.dot(residual[oldrow.indices], -np.expm1(-oldrow.data/tau)))
            best, bestgain = old, oldgain
            pool = (np.flatnonzero(cells == cell) if window_factor <= 0 else
                    np.flatnonzero(np.abs(np.arange(matrix.shape[0])-anchors[cell]) <= window_factor*spacing))
            for i in pool:
                if i != old and i in selected:continue
                if window_factor > 0:
                    proposal=selected.copy();proposal[cell]=i
                    if np.diff(np.sort(proposal)).max() > np.ceil(2*spacing):continue
                if stats is not None and np.any(stats[i,:2] < stats[anchors[cell],:2]-quality_drop):
                    continue
                row = matrix.getrow(i)
                gain = float(np.dot(residual[row.indices], -np.expm1(-row.data/tau)))
                if gain > bestgain + 1e-9:
                    best, bestgain = int(i), gain
            if best != old:
                row = matrix.getrow(best);total = base;total[row.indices] += row.data
                selected[cell] = best;changed = True
                swaps.append(dict(sweep=sweep, removed=old, added=best, gain=bestgain-oldgain))
                trace.append(coverage_objective(total, weights, tau))
        if not changed:break
    return sorted(selected.tolist()), dict(objective_trace=trace, swaps=swaps)


def build_features(frames, intr, cfg):
    if cfg.sample_step < 1 or cfg.voxel_size <= 0 or cfg.depth_tolerance <= 0:
        raise ValueError('Sampling step, voxel size and tolerance must be positive')
    if cfg.representation == 'reprojection':return reprojection_features(frames, intr, cfg)
    if cfg.representation == 'voxel':return voxel_features(frames, intr, cfg)
    raise ValueError(cfg.representation)


def select_fusion(frames, intr, config, fusion_config=FusionConfig()):
    stats, matrix, weights = build_features(frames, intr, fusion_config)
    anchors, cells = temporal_cells(len(frames), config.budget_ratio)
    indices, trace = exchange_optimize(matrix, cells, anchors, weights, fusion_config.tau,
                                       stats, fusion_config.quality_drop, fusion_config.passes, fusion_config.window_factor)
    quality = local_quality(stats, cells);chosen = set(indices)
    records = [SelectionDiagnostic(i, i in chosen, float(quality[i]), *map(float, stats[i]), int(cells[i])) for i in range(len(frames))]
    return indices, records
