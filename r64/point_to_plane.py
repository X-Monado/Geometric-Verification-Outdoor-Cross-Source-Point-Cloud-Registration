import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import transformed


def anchored_fit(
    tree, ref, normals, confidence, src, initial, radius, penalty, iterations=5
):
    pose = initial.copy()
    original = transformed(src, initial)
    for _ in range(iterations):
        moved = transformed(src, pose)
        dist, ids = tree.query(moved, distance_upper_bound=radius)
        ok = dist < radius
        if ok.sum() < 40:
            break
        x = moved[ok]
        j = ids[ok]
        n = normals[j]
        center = x.mean(axis=0)
        diff = x - ref[j]
        residual = np.einsum("ij,ij->i", diff, n)
        w = confidence[j] / (1 + (residual / (radius * 0.25)) ** 2)
        w *= (1 - (dist[ok] / radius) ** 2) ** 2 / np.sqrt(np.bincount(j)[j])
        if w.sum() < 10:
            break
        jacobian = np.column_stack((np.cross(x - center, n), n))
        left = jacobian.T * w
        # Penalize the displacement from T_fb over the original patch support.
        offset = x - original[ok]
        u = x - center
        covariance = u.T @ u / len(u)
        prior = np.eye(6)
        prior[:3, :3] = np.trace(covariance) * np.eye(3) - covariance
        prior_grad = np.r_[np.cross(u, offset).mean(axis=0), offset.mean(axis=0)]
        weight = penalty * w.sum()
        hessian = left @ jacobian + weight * prior
        if np.linalg.cond(hessian) > 1e7:
            break
        change = np.linalg.solve(hessian, -left @ residual - weight * prior_grad)
        rot = Rotation.from_rotvec(change[:3]).as_matrix()
        pose[:3, :3] = rot @ pose[:3, :3]
        pose[:3, 3] = rot @ (pose[:3, 3] - center) + center + change[3:]
        if np.linalg.norm(change) < 1e-4:
            break
    return pose
