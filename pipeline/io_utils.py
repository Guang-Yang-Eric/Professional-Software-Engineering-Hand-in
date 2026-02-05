from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from .config import CalibrationResult, AlignmentResult, AbsolutePose


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def list_images(images_dir: Path, sort_method: str = "name") -> list[Path]:
    images = [p for p in images_dir.iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS]
    if sort_method == "name":
        images.sort(key=lambda p: p.name)
    elif sort_method == "mtime":
        images.sort(key=lambda p: p.stat().st_mtime)
    else:
        raise ValueError(f"Unsupported sort_method: {sort_method}")
    return images


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def save_calibration(path: Path, result: CalibrationResult) -> None:
    save_json(path, asdict(result))


def save_alignment(path: Path, result: AlignmentResult) -> None:
    save_json(path, asdict(result))


def save_poses(path: Path, poses: Iterable[AbsolutePose]) -> None:
    payload = [asdict(pose) for pose in poses]
    save_json(path, payload)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _normalize_headers(headers: Iterable[str]) -> list[str]:
    return [header.strip().lower() for header in headers]


def _try_parse_matrix(row: dict, headers: list[str]) -> Optional[np.ndarray]:
    numeric_values = []
    for header in headers:
        try:
            numeric_values.append(float(row[header]))
        except (ValueError, TypeError):
            continue
    if len(numeric_values) in (12, 16):
        if len(numeric_values) == 12:
            matrix = np.array(numeric_values, dtype=float).reshape(3, 4)
            matrix = np.vstack([matrix, [0, 0, 0, 1]])
        else:
            matrix = np.array(numeric_values, dtype=float).reshape(4, 4)
        return matrix
    return None


def parse_rs_csv(csv_path: Path) -> dict[str, np.ndarray]:
    with csv_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        headers = _normalize_headers(reader.fieldnames or [])
        results: dict[str, np.ndarray] = {}
        for row in reader:
            normalized_row = {header.strip().lower(): value for header, value in row.items()}
            name_key = None
            for candidate in ("image_name", "imagename", "filename", "image"):
                if candidate in headers:
                    name_key = candidate
                    break
            if name_key is None:
                raise ValueError("CSV must contain an image name column")
            image_name = normalized_row[name_key].strip()
            matrix = None
            if all(key in headers for key in ("r00", "r01", "r02", "r10", "r11", "r12", "r20", "r21", "r22")):
                r = np.array(
                    [
                        [float(normalized_row["r00"]), float(normalized_row["r01"]), float(normalized_row["r02"])],
                        [float(normalized_row["r10"]), float(normalized_row["r11"]), float(normalized_row["r12"])],
                        [float(normalized_row["r20"]), float(normalized_row["r21"]), float(normalized_row["r22"])],
                    ],
                    dtype=float,
                )
                t_keys = ["tx", "ty", "tz"]
                if all(key in headers for key in t_keys):
                    t = np.array(
                        [float(normalized_row["tx"]), float(normalized_row["ty"]), float(normalized_row["tz"])],
                        dtype=float,
                    )
                    matrix = np.eye(4)
                    matrix[:3, :3] = r
                    matrix[:3, 3] = t
            if matrix is None:
                matrix = _try_parse_matrix(normalized_row, headers)
            if matrix is None:
                raise ValueError(f"Unable to parse pose matrix for image {image_name}")
            results[image_name] = matrix
    return results
