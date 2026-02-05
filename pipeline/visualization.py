from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from .config import MatchResult


def save_match_visualization(result: MatchResult, output_path: Path) -> None:
    image_a = cv2.imread(str(result.image_a))
    image_b = cv2.imread(str(result.image_b))
    drawn = cv2.drawMatches(
        image_a,
        result.keypoints_a,
        image_b,
        result.keypoints_b,
        result.inliers,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), drawn)


def save_reprojection_hist(errors: list[float], output_path: Path, dpi: int = 150) -> None:
    if not errors:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.hist(errors, bins=20, color="#4C72B0")
    plt.xlabel("Reprojection error")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi)
    plt.close()


def save_keypoint_projection(
    image_ref: np.ndarray,
    observed_points: np.ndarray,
    projected_points: np.ndarray,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas = image_ref.copy()
    for point in observed_points:
        cv2.circle(canvas, tuple(np.round(point).astype(int)), 4, (0, 255, 0), -1)
    for point in projected_points:
        cv2.circle(canvas, tuple(np.round(point).astype(int)), 4, (0, 0, 255), 2)
    cv2.imwrite(str(output_path), canvas)


def save_camera_pose_plot(
    manual_centers: np.ndarray,
    rs_centers: np.ndarray,
    aligned_centers: np.ndarray | None,
    output_path: Path,
    dpi: int = 150,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(manual_centers[:, 0], manual_centers[:, 1], manual_centers[:, 2], label="Manual", color="#4C72B0")
    ax.plot(rs_centers[:, 0], rs_centers[:, 1], rs_centers[:, 2], label="RealityScan", color="#DD8452")
    if aligned_centers is not None:
        ax.plot(
            aligned_centers[:, 0],
            aligned_centers[:, 1],
            aligned_centers[:, 2],
            label="Manual Aligned",
            color="#55A868",
        )
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi)
    plt.close()
