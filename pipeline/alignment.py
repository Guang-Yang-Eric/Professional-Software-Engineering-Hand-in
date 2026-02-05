from __future__ import annotations

import numpy as np

from .config import AlignmentResult


def umeyama_alignment(source: np.ndarray, target: np.ndarray) -> AlignmentResult:
    if source.shape != target.shape:
        raise ValueError("Source and target must have the same shape")
    if source.shape[0] < 3:
        raise ValueError("At least 3 points required for alignment")

    mu_source = source.mean(axis=0)
    mu_target = target.mean(axis=0)
    src_centered = source - mu_source
    tgt_centered = target - mu_target

    cov = (tgt_centered.T @ src_centered) / source.shape[0]
    U, S, Vt = np.linalg.svd(cov)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = U @ Vt

    var_source = np.mean(np.sum(src_centered ** 2, axis=1))
    scale = float(np.sum(S) / var_source) if var_source > 0 else 1.0

    t = mu_target - scale * (R @ mu_source)

    aligned = scale * (R @ source.T).T + t
    residuals = np.linalg.norm(aligned - target, axis=1)

    return AlignmentResult(
        scale=scale,
        R=R.tolist(),
        t=t.tolist(),
        rmse=float(np.sqrt(np.mean(residuals ** 2))),
        mae=float(np.mean(residuals)),
        max_error=float(np.max(residuals)),
    )
