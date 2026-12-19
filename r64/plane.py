import numpy as np


def plane(points, fast=False):
    if len(points) < 128:
        return np.zeros(3), 0.0, 0.0
    rng = np.random.RandomState(54117)
    p = points[rng.randint(len(points), size=768)].astype(np.float64)
    a, b, c = points[rng.randint(len(points), size=(3, 512))].astype(np.float64)
    if fast:
        p = p[:256]
        a, b, c = a[:128], b[:128], c[:128]
    k = np.cross(b - a, c - a)
    scale = np.linalg.norm(k, axis=1)
    k /= np.maximum(scale, 1.0e-8)[:, None]
    d = (p @ k.T) - np.einsum("ij,ij->i", a, k)
    near = (np.abs(d) < 0.18).mean(0)
    sign = (d > 0.25).mean(0) - (d < -0.25).mean(0)
    score = near * (0.25 + np.abs(sign))
    score[scale < 6] = 0
    best = score.argmax()
    normal = k[best] * np.sign(sign[best])
    return normal, float(score[best]), float(np.abs(sign[best]))


def orientation(src, ref, pose):
    r, qr, sr = plane(ref)
    u, qu, su = plane(src)
    return dict(qr=qr, qu=qu, sr=sr, su=su, dot=float(r @ pose[:3, :3] @ u), rv=r, sv=u)


def flipped(info):
    return (
        info["dot"] < -0.90
        and min(info["qr"], info["qu"]) >= 0.10
        and min(info["sr"], info["su"]) >= 0.60
    )
