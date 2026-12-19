"""Pair-level metrics for a source-to-reference rigid transform."""

import numpy as np


def error(pose, truth):
    p = np.asarray(pose, dtype=np.float64)
    g = np.asarray(truth, dtype=np.float32).astype(np.float64)
    for a in (p, g):
        if (
            a.shape != (4, 4)
            or not np.isfinite(a).all()
            or not np.allclose(a[3], [0, 0, 0, 1], atol=1e-6, rtol=0)
        ):
            raise ValueError("Expected a finite homogeneous transform")
        rot = a[:3, :3]
        if np.linalg.det(rot) <= 0 or not np.allclose(
            rot.T @ rot, np.eye(3), atol=1e-4, rtol=0
        ):
            raise ValueError("Invalid rigid rotation")
    cos = ((p[:3, :3] * g[:3, :3]).sum() - 1) * 0.5
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))), float(
        np.linalg.norm(p[:3, 3] - g[:3, 3])
    )


def summarize(measurements, limits):
    e = np.array(measurements, dtype=float)
    if e.ndim != 2 or e.shape[1] != 2 or not np.isfinite(e).all():
        raise ValueError("Expected a nonempty list of RRE and RTE measurements")
    good = (e < np.array(limits)).all(axis=1)
    return dict(
        limits=list(limits),
        n=len(e),
        success=int(good.sum()),
        rr_pct=100 * good.mean(),
        success_rre_deg=e[good, 0].mean() if good.any() else None,
        success_rte_m=e[good, 1].mean() if good.any() else None,
        all_rre_deg=e[:, 0].mean(),
        all_rte_m=e[:, 1].mean(),
    )
