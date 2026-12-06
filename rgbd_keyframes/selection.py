from __future__ import annotations

from dataclasses import asdict, dataclass
from math import ceil
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .dataset import CameraIntrinsics, RGBDFrame


@dataclass
class SelectionConfig:
    budget_ratio: float = 0.30
    uniform_stride: int = 4
    translation_threshold: float = 0.08
    rotation_threshold_deg: float = 8.0
    blur_target: float = 100.0
    min_blur: float = 10.0
    min_valid_depth: float = 0.25
    overlap_depth_tolerance: float = 0.08
    sample_step: int = 12
    min_gap: int = 2
    max_gap: int = 12
    score_threshold: float = 0.48
    weight_motion: float = 0.40
    weight_novelty: float = 0.40
    weight_quality: float = 0.20


@dataclass
class FrameScore:
    index: int
    selected: bool
    score: float
    translation: float
    rotation_deg: float
    overlap: float
    blur: float
    valid_depth: float


def pose_delta(first: np.ndarray, second: np.ndarray) -> Tuple[float, float]:
    return _relative_motion(np.linalg.inv(first) @ second)


def _relative_motion(relative: np.ndarray) -> Tuple[float, float]:
    translation = float(np.linalg.norm(relative[:3, 3]))
    rotation = float(np.degrees(Rotation.from_matrix(relative[:3, :3]).magnitude()))
    return translation, rotation


def _read_gray_depth(frame: RGBDFrame) -> Tuple[np.ndarray, np.ndarray]:
    gray = cv2.imread(str(frame.rgb_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Unable to read RGB image at {frame.rgb_path}")
    return gray, _read_depth(frame)


def _read_depth(frame: RGBDFrame) -> np.ndarray:
    depth = cv2.imread(str(frame.depth_path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise FileNotFoundError(f"Unable to read depth image at {frame.depth_path}")
    return depth.astype(np.float32) / 5000.0


def frame_quality(frame: RGBDFrame, depth_trunc: float = 4.0) -> Tuple[float, float]:
    gray, depth = _read_gray_depth(frame)
    return _quality_from_images(gray, depth, depth_trunc)


def _quality_from_images(
    gray: np.ndarray, depth: np.ndarray, depth_trunc: float = 4.0
) -> Tuple[float, float]:
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    valid = float(np.mean((depth > 0.05) & (depth < depth_trunc)))
    return blur, valid


def estimate_overlap(
    source: RGBDFrame,
    target: RGBDFrame,
    intr: CameraIntrinsics,
    step: int = 12,
    depth_tolerance: float = 0.08,
) -> float:
    """Approximate depth-consistent overlap from source into target."""
    v, u = np.mgrid[0 : intr.height : step, 0 : intr.width : step]
    points = _sample_depth_points(_read_depth(source), intr, v, u)
    return _projected_overlap(
        points, _read_depth(target), np.linalg.inv(target.pose_c2w) @ source.pose_c2w,
        intr, depth_tolerance,
    )


def _sample_depth_points(
    depth: np.ndarray, intr: CameraIntrinsics, v: np.ndarray, u: np.ndarray
) -> np.ndarray:
    z = depth[v, u]
    valid = (z > 0.05) & (z < 4.0)
    u, v, z = u[valid], v[valid], z[valid]
    return np.stack(
        ((u - intr.cx) * z / intr.fx, (v - intr.cy) * z / intr.fy, z, np.ones_like(z)),
        axis=0,
    )


def _projected_overlap(
    points: np.ndarray, target_depth: np.ndarray, target_from_source: np.ndarray,
    intr: CameraIntrinsics, depth_tolerance: float,
) -> float:
    if points.shape[1] < 10:
        return 0.0
    transformed = target_from_source @ points
    positive = transformed[2] > 0.05
    transformed = transformed[:, positive]
    if transformed.shape[1] == 0:
        return 0.0
    px = np.rint(intr.fx * transformed[0] / transformed[2] + intr.cx).astype(int)
    py = np.rint(intr.fy * transformed[1] / transformed[2] + intr.cy).astype(int)
    inside = (px >= 0) & (px < intr.width) & (py >= 0) & (py < intr.height)
    if inside.sum() == 0:
        return 0.0
    observed = target_depth[py[inside], px[inside]]
    predicted = transformed[2, inside]
    consistent = (observed > 0.05) & (np.abs(observed - predicted) < depth_tolerance)
    return float(consistent.sum() / points.shape[1])


def _limit_budget(indices: List[int], scores: Dict[int, float], total: int, ratio: float) -> List[int]:
    budget = max(2, min(total, ceil(total * ratio)))
    if len(indices) <= budget:
        return sorted(set(indices))
    # Preserve both endpoints, then greedily balance utility and temporal coverage.
    selected = {0, total - 1}
    candidates = set(indices) - selected
    while candidates and len(selected) < budget:
        def utility(idx: int) -> float:
            nearest = min(abs(idx - chosen) for chosen in selected) / max(total - 1, 1)
            return scores.get(idx, 0.0) * (0.55 + 0.45 * nearest)

        best = max(candidates, key=utility)
        selected.add(best)
        candidates.remove(best)
    return sorted(selected)


def _limit_adaptive_budget(
    indices: List[int], scores: Dict[int, float], frames: Sequence[RGBDFrame], config: SelectionConfig
) -> List[int]:
    """Budgeted selection balancing informativeness and pose-space coverage."""
    total = len(frames)
    budget = max(2, min(total, ceil(total * config.budget_ratio)))
    selected = {0, total - 1}
    candidates = set(indices) - selected
    if len(selected) >= budget:
        return sorted(selected)
    if len(selected) + len(candidates) <= budget:
        return sorted(selected | candidates)

    nearest_pose = {idx: 1.0 for idx in candidates}
    nearest_time = {idx: total for idx in candidates}

    def update_distances(chosen: int) -> None:
        inverse_pose = np.linalg.inv(frames[chosen].pose_c2w)
        for idx in candidates:
            trans, rot = _relative_motion(inverse_pose @ frames[idx].pose_c2w)
            pose_distance = 0.5 * trans / config.translation_threshold + 0.5 * rot / config.rotation_threshold_deg
            nearest_pose[idx] = min(nearest_pose[idx], pose_distance)
            nearest_time[idx] = min(nearest_time[idx], abs(idx - chosen))

    def utility(idx: int) -> float:
        temporal = nearest_time[idx] / max(total - 1, 1)
        return 0.55 * scores.get(idx, 0.0) + 0.30 * nearest_pose[idx] + 0.15 * temporal

    for endpoint in selected:
        update_distances(endpoint)
    while candidates and len(selected) < budget:
        best = max(candidates, key=utility)
        selected.add(best)
        candidates.remove(best)
        if len(selected) < budget:
            update_distances(best)
    return sorted(selected)


def select_all(frames: Sequence[RGBDFrame], _: SelectionConfig) -> Tuple[List[int], List[FrameScore]]:
    return list(range(len(frames))), []


def select_uniform(frames: Sequence[RGBDFrame], config: SelectionConfig) -> Tuple[List[int], List[FrameScore]]:
    budget = max(2, min(len(frames), ceil(len(frames) * config.budget_ratio)))
    indices = np.rint(np.linspace(0, len(frames) - 1, budget)).astype(int).tolist()
    return sorted(set(indices)), []


def select_motion(frames: Sequence[RGBDFrame], config: SelectionConfig) -> Tuple[List[int], List[FrameScore]]:
    chosen = [0]
    scores = {0: 1.0}
    records: List[FrameScore] = []
    last = 0
    for idx in range(1, len(frames)):
        trans, rot = pose_delta(frames[last].pose_c2w, frames[idx].pose_c2w)
        score = max(trans / config.translation_threshold, rot / config.rotation_threshold_deg)
        take = trans >= config.translation_threshold or rot >= config.rotation_threshold_deg
        records.append(FrameScore(idx, take, score, trans, rot, 1.0, 0.0, 0.0))
        if take:
            chosen.append(idx)
            scores[idx] = score
            last = idx
    if chosen[-1] != len(frames) - 1:
        chosen.append(len(frames) - 1)
        scores[len(frames) - 1] = 1.0
    return _limit_budget(chosen, scores, len(frames), config.budget_ratio), records


def select_adaptive(
    frames: Sequence[RGBDFrame], intr: CameraIntrinsics, config: SelectionConfig
) -> Tuple[List[int], List[FrameScore]]:
    score_map = {0: 1.0, len(frames) - 1: 1.0}
    candidates = [0]
    records: List[FrameScore] = [FrameScore(0, True, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)]
    last = 0
    v, u = np.mgrid[0 : intr.height : config.sample_step, 0 : intr.width : config.sample_step]
    if len(frames) > 1:
        reference_points = _sample_depth_points(_read_depth(frames[0]), intr, v, u)
        reference_pose = frames[0].pose_c2w
        reference_inverse = np.linalg.inv(reference_pose)
    for idx in range(1, len(frames)):
        frame = frames[idx]
        gap = idx - last
        trans, rot = _relative_motion(reference_inverse @ frame.pose_c2w)
        gray, depth = _read_gray_depth(frame)
        blur, valid = _quality_from_images(gray, depth)
        overlap = _projected_overlap(
            reference_points, depth, np.linalg.inv(frame.pose_c2w) @ reference_pose,
            intr, config.overlap_depth_tolerance,
        )
        motion = min(1.0, 0.5 * trans / config.translation_threshold + 0.5 * rot / config.rotation_threshold_deg)
        # Missing/noisy depth can look like novel geometry. Reliability weighting
        # prevents low-validity frames from receiving a falsely high novelty score.
        novelty = (1.0 - np.clip(overlap, 0.0, 1.0)) * min(valid / 0.60, 1.0)
        quality = 0.5 * min(blur / config.blur_target, 1.0) + 0.5 * valid
        score = float(
            config.weight_motion * motion
            + config.weight_novelty * novelty
            + config.weight_quality * quality
        )
        acceptable = blur >= config.min_blur and valid >= config.min_valid_depth
        take = acceptable and gap >= config.min_gap and (
            score >= config.score_threshold or gap >= config.max_gap
        )
        records.append(FrameScore(idx, take, score, trans, rot, overlap, blur, valid))
        if acceptable:
            candidates.append(idx)
            score_map[idx] = score
        if take and idx != len(frames) - 1:
            last = idx
            reference_points = _sample_depth_points(depth, intr, v, u)
            reference_pose = frame.pose_c2w
            reference_inverse = np.linalg.inv(reference_pose)
    if len(frames) - 1 not in candidates:
        candidates.append(len(frames) - 1)
    limited = _limit_adaptive_budget(candidates, score_map, frames, config)
    selected_set = set(limited)
    for record in records:
        record.selected = record.index in selected_set
    return limited, records


def scores_to_dicts(scores: Sequence[FrameScore]) -> List[dict]:
    return [asdict(score) for score in scores]
