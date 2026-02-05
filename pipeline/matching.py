from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .config import MatchResult


def _create_detector(feature_type: str, max_keypoints: int) -> cv2.Feature2D:
    feature_type = feature_type.upper()
    if feature_type == "SIFT":
        return cv2.SIFT_create(nfeatures=max_keypoints)
    if feature_type == "ORB":
        return cv2.ORB_create(nfeatures=max_keypoints)
    raise ValueError(f"Unsupported feature type: {feature_type}")


def match_pair(
    image_a_path: Path,
    image_b_path: Path,
    feature_type: str,
    ratio_test: float,
    ransac_threshold: float,
    ransac_confidence: float,
    max_keypoints: int,
) -> MatchResult:
    image_a = cv2.imread(str(image_a_path), cv2.IMREAD_GRAYSCALE)
    image_b = cv2.imread(str(image_b_path), cv2.IMREAD_GRAYSCALE)
    if image_a is None or image_b is None:
        raise ValueError("Failed to read images for matching")

    detector = _create_detector(feature_type, max_keypoints)
    keypoints_a, descriptors_a = detector.detectAndCompute(image_a, None)
    keypoints_b, descriptors_b = detector.detectAndCompute(image_b, None)
    if descriptors_a is None or descriptors_b is None:
        raise ValueError("No descriptors found for matching")

    if feature_type.upper() == "ORB":
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    else:
        matcher = cv2.BFMatcher(cv2.NORM_L2)

    raw_matches = matcher.knnMatch(descriptors_a, descriptors_b, k=2)
    good_matches = []
    for m, n in raw_matches:
        if m.distance < ratio_test * n.distance:
            good_matches.append(m)

    if len(good_matches) < 8:
        raise ValueError("Not enough good matches to compute fundamental matrix")

    pts_a = np.float32([keypoints_a[m.queryIdx].pt for m in good_matches])
    pts_b = np.float32([keypoints_b[m.trainIdx].pt for m in good_matches])

    F, mask = cv2.findFundamentalMat(pts_a, pts_b, cv2.FM_RANSAC, ransac_threshold, ransac_confidence)
    if F is None:
        raise ValueError("Fundamental matrix estimation failed")

    mask = mask.ravel().tolist()
    inliers = [good_matches[i] for i, val in enumerate(mask) if val]

    return MatchResult(
        image_a=image_a_path,
        image_b=image_b_path,
        keypoints_a=keypoints_a,
        keypoints_b=keypoints_b,
        matches=good_matches,
        inliers=inliers,
        F=F.tolist(),
    )
