from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class PipelineConfig:
    images_dir: Path
    output_dir: Path
    rs_csv: Optional[Path] = None
    calibration_dir: Optional[Path] = None
    chessboard_rows: int = 0
    chessboard_cols: int = 0
    chessboard_square_size: float = 1.0
    feature_type: str = "SIFT"
    ratio_test: float = 0.75
    ransac_threshold: float = 1.0
    ransac_confidence: float = 0.999
    max_pairs: Optional[int] = None
    enable_bundle_adjustment: bool = False
    random_seed: int = 42
    max_keypoints: int = 5000
    match_visualizations: int = 10
    keypoint_projection_visualizations: int = 5
    plot_dpi: int = 150
    log_path: Optional[Path] = None
    sort_method: str = "name"
    intrinsics_path: Optional[Path] = None

    def ensure_output_dirs(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "matches").mkdir(exist_ok=True)
        (self.output_dir / "plots").mkdir(exist_ok=True)


@dataclass
class CalibrationResult:
    K: list[list[float]]
    distortion: list[float]
    reprojection_errors: list[float] = field(default_factory=list)


@dataclass
class MatchResult:
    image_a: Path
    image_b: Path
    keypoints_a: list
    keypoints_b: list
    matches: list
    inliers: list
    F: list[list[float]]


@dataclass
class RelativePoseResult:
    image_a: Path
    image_b: Path
    R: list[list[float]]
    t: list[float]
    triangulated_points: int
    positive_depth_ratio: float


@dataclass
class AbsolutePose:
    image: Path
    R: list[list[float]]
    t: list[float]


@dataclass
class AlignmentResult:
    scale: float
    R: list[list[float]]
    t: list[float]
    rmse: float
    mae: float
    max_error: float
