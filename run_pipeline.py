from __future__ import annotations

import argparse
from pathlib import Path

from pipeline.config import PipelineConfig
from pipeline.pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Photogrammetry validation pipeline")
    parser.add_argument("--images", required=True, type=Path, help="Path to image folder")
    parser.add_argument("--out", required=True, type=Path, help="Output directory")
    parser.add_argument("--rs-csv", type=Path, help="RealityScan registration CSV")
    parser.add_argument("--calibration", type=Path, help="Calibration images directory")
    parser.add_argument("--intrinsics", type=Path, help="Path to intrinsics.json")
    parser.add_argument("--chessboard-rows", type=int, default=0, help="Chessboard rows")
    parser.add_argument("--chessboard-cols", type=int, default=0, help="Chessboard cols")
    parser.add_argument("--square-size", type=float, default=1.0, help="Chessboard square size")
    parser.add_argument("--feature", default="SIFT", help="Feature type: SIFT or ORB")
    parser.add_argument("--ratio-test", type=float, default=0.75, help="Ratio test threshold")
    parser.add_argument("--ransac-threshold", type=float, default=1.0, help="RANSAC threshold")
    parser.add_argument("--ransac-confidence", type=float, default=0.999, help="RANSAC confidence")
    parser.add_argument("--max-pairs", type=int, default=None, help="Limit number of pairs")
    parser.add_argument("--max-keypoints", type=int, default=5000, help="Max keypoints")
    parser.add_argument("--match-visualizations", type=int, default=10)
    parser.add_argument("--plot-dpi", type=int, default=150)
    parser.add_argument("--log-path", type=Path, default=None)
    parser.add_argument("--sort-method", default="name", choices=["name", "mtime"])
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    config = PipelineConfig(
        images_dir=args.images,
        output_dir=args.out,
        rs_csv=args.rs_csv,
        calibration_dir=args.calibration,
        chessboard_rows=args.chessboard_rows,
        chessboard_cols=args.chessboard_cols,
        chessboard_square_size=args.square_size,
        feature_type=args.feature,
        ratio_test=args.ratio_test,
        ransac_threshold=args.ransac_threshold,
        ransac_confidence=args.ransac_confidence,
        max_pairs=args.max_pairs,
        max_keypoints=args.max_keypoints,
        match_visualizations=args.match_visualizations,
        plot_dpi=args.plot_dpi,
        log_path=args.log_path,
        sort_method=args.sort_method,
        intrinsics_path=args.intrinsics,
    )

    run_pipeline(config)


if __name__ == "__main__":
    main()
