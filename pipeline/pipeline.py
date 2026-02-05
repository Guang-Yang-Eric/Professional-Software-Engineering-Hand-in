from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import numpy as np

from .alignment import umeyama_alignment
from .calibration import calibrate_camera, load_intrinsics
from .config import PipelineConfig, AbsolutePose
from .io_utils import (
    list_images,
    parse_rs_csv,
    save_alignment,
    save_calibration,
    save_poses,
    write_csv,
)
from .matching import match_pair
from .pose import chain_absolute_poses, camera_centers_from_poses, poses_from_centers, recover_relative_pose
from .visualization import save_match_visualization, save_reprojection_hist, save_camera_pose_plot


def _setup_logging(config: PipelineConfig) -> None:
    log_handlers = [logging.StreamHandler()]
    if config.log_path:
        config.log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handlers.append(logging.FileHandler(config.log_path))
    logging.basicConfig(level=logging.INFO, handlers=log_handlers, format="%(asctime)s %(levelname)s %(message)s")


def run_pipeline(config: PipelineConfig) -> None:
    _setup_logging(config)
    config.ensure_output_dirs()
    logging.info("Listing images")
    images = list_images(config.images_dir, config.sort_method)
    if config.max_pairs:
        images = images[: config.max_pairs + 1]

    logging.info("Loading intrinsics")
    if config.intrinsics_path:
        calibration = load_intrinsics(config.intrinsics_path)
    elif config.calibration_dir:
        calibration = calibrate_camera(
            config.calibration_dir,
            config.chessboard_rows,
            config.chessboard_cols,
            config.chessboard_square_size,
        )
    else:
        raise ValueError("Either intrinsics_path or calibration_dir must be provided")

    save_calibration(config.output_dir / "intrinsics.json", calibration)
    save_reprojection_hist(
        calibration.reprojection_errors,
        config.output_dir / "plots" / "reprojection_error.png",
        dpi=config.plot_dpi,
    )

    K = np.array(calibration.K)

    logging.info("Matching image pairs")
    match_results = []
    for idx in range(len(images) - 1):
        result = match_pair(
            images[idx],
            images[idx + 1],
            config.feature_type,
            config.ratio_test,
            config.ransac_threshold,
            config.ransac_confidence,
            config.max_keypoints,
        )
        match_results.append(result)
        if idx < config.match_visualizations:
            output_path = config.output_dir / "matches" / f"match_{idx:03d}.png"
            save_match_visualization(result, output_path)

    logging.info("Estimating relative poses")
    relative_poses = [recover_relative_pose(result, K) for result in match_results]

    logging.info("Chaining absolute poses")
    absolute_poses = chain_absolute_poses(relative_poses)
    save_poses(config.output_dir / "poses_manual.json", absolute_poses)

    if config.rs_csv:
        logging.info("Parsing RealityScan CSV")
        rs_data = parse_rs_csv(config.rs_csv)
        rs_centers = {}
        for image in absolute_poses:
            name = image.image.name
            if name not in rs_data:
                logging.warning("Image %s missing from RealityScan CSV", name)
                continue
            matrix = rs_data[name]
            R = matrix[:3, :3]
            t = matrix[:3, 3]
            center = -R.T @ t
            rs_centers[name] = center

        manual_centers = camera_centers_from_poses(absolute_poses)
        shared = sorted(set(rs_centers.keys()) & set(manual_centers.keys()))
        if len(shared) < 3:
            raise ValueError("Not enough shared camera centers for alignment")

        manual_array = np.stack([manual_centers[name] for name in shared], axis=0)
        rs_array = np.stack([rs_centers[name] for name in shared], axis=0)

        alignment = umeyama_alignment(manual_array, rs_array)
        save_alignment(config.output_dir / "alignment.json", alignment)

        R_align = np.array(alignment.R)
        t_align = np.array(alignment.t)
        scale = alignment.scale

        aligned_centers = {name: scale * (R_align @ manual_centers[name]) + t_align for name in manual_centers}
        aligned_poses = poses_from_centers(absolute_poses, aligned_centers)
        save_poses(config.output_dir / "poses_manual_aligned.json", aligned_poses)

        rs_rows = []
        for name, center in rs_centers.items():
            rs_rows.append({"image": name, "x": center[0], "y": center[1], "z": center[2]})
        write_csv(config.output_dir / "poses_rs.csv", rs_rows)

        save_camera_pose_plot(
            manual_array,
            rs_array,
            np.stack([aligned_centers[name] for name in shared], axis=0),
            config.output_dir / "plots" / "camera_poses_3d.png",
            dpi=config.plot_dpi,
        )
    else:
        centers = camera_centers_from_poses(absolute_poses)
        center_array = np.stack(list(centers.values()), axis=0)
        save_camera_pose_plot(
            center_array,
            center_array,
            None,
            config.output_dir / "plots" / "camera_poses_3d.png",
            dpi=config.plot_dpi,
        )

    logging.info("Pipeline complete")
