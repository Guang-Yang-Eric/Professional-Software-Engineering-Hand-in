from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .config import AbsolutePose, RelativePoseResult


def recover_relative_pose(
    match_result,
    K: np.ndarray,
) -> RelativePoseResult:
    pts_a = np.float32([match_result.keypoints_a[m.queryIdx].pt for m in match_result.inliers])
    pts_b = np.float32([match_result.keypoints_b[m.trainIdx].pt for m in match_result.inliers])

    E, mask = cv2.findEssentialMat(pts_a, pts_b, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    if E is None:
        raise ValueError("Essential matrix estimation failed")

    _, R, t, mask_pose = cv2.recoverPose(E, pts_a, pts_b, K)
    triangulated = int(mask_pose.sum())

    positive_depth_ratio = float(triangulated / max(len(pts_a), 1))

    return RelativePoseResult(
        image_a=match_result.image_a,
        image_b=match_result.image_b,
        R=R.tolist(),
        t=t.flatten().tolist(),
        triangulated_points=triangulated,
        positive_depth_ratio=positive_depth_ratio,
    )


def chain_absolute_poses(relative_poses: list[RelativePoseResult]) -> list[AbsolutePose]:
    if not relative_poses:
        return []

    poses: list[AbsolutePose] = []
    R_current = np.eye(3)
    t_current = np.zeros((3,))

    poses.append(AbsolutePose(image=relative_poses[0].image_a, R=R_current.tolist(), t=t_current.tolist()))

    for rel in relative_poses:
        R_rel = np.array(rel.R)
        t_rel = np.array(rel.t)
        R_current = R_rel @ R_current
        t_current = R_rel @ t_current + t_rel
        poses.append(AbsolutePose(image=rel.image_b, R=R_current.tolist(), t=t_current.tolist()))

    return poses


def camera_centers_from_poses(poses: list[AbsolutePose]) -> dict[str, np.ndarray]:
    centers = {}
    for pose in poses:
        R = np.array(pose.R)
        t = np.array(pose.t)
        center = -R.T @ t
        centers[pose.image.name] = center
    return centers


def poses_from_centers(poses: list[AbsolutePose], centers: dict[str, np.ndarray]) -> list[AbsolutePose]:
    updated = []
    for pose in poses:
        center = centers[pose.image.name]
        R = np.array(pose.R)
        t = -R @ center
        updated.append(AbsolutePose(image=pose.image, R=pose.R, t=t.tolist()))
    return updated
