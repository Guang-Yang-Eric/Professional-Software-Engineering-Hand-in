from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .config import CalibrationResult
from .io_utils import list_images


def calibrate_camera(
    calibration_dir: Path,
    chessboard_rows: int,
    chessboard_cols: int,
    square_size: float,
) -> CalibrationResult:
    if chessboard_rows <= 0 or chessboard_cols <= 0:
        raise ValueError("Chessboard rows/cols must be positive for calibration")

    images = list_images(calibration_dir)
    if not images:
        raise ValueError("No calibration images found")

    objp = np.zeros((chessboard_rows * chessboard_cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:chessboard_cols, 0:chessboard_rows].T.reshape(-1, 2)
    objp *= square_size

    objpoints: list[np.ndarray] = []
    imgpoints: list[np.ndarray] = []

    for image_path in images:
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, (chessboard_cols, chessboard_rows), None)
        if not found:
            continue
        refined = cv2.cornerSubPix(
            gray,
            corners,
            (11, 11),
            (-1, -1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
        )
        objpoints.append(objp)
        imgpoints.append(refined)

    if not objpoints:
        raise ValueError("Chessboard corners not detected in any calibration image")

    ret, K, distortion, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)
    reprojection_errors = []
    for i, objp_item in enumerate(objpoints):
        imgpoints2, _ = cv2.projectPoints(objp_item, rvecs[i], tvecs[i], K, distortion)
        error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
        reprojection_errors.append(float(error))

    return CalibrationResult(K=K.tolist(), distortion=distortion.flatten().tolist(), reprojection_errors=reprojection_errors)


def load_intrinsics(path: Path) -> CalibrationResult:
    data = path.read_text(encoding="utf-8")
    payload = __import__("json").loads(data)
    return CalibrationResult(
        K=payload["K"],
        distortion=payload.get("distortion", []),
        reprojection_errors=payload.get("reprojection_errors", []),
    )
