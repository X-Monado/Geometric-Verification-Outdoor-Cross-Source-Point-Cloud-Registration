"""Rigid-invariant ranking before pose fitting. Metric coordinates for all tolerances."""

import numpy as np
import torch
from geometry71 import Cloud, pairs, polish, score, features, separated, refine, apply


def byscore(x, k):
    return x[np.argsort(-x[:, 6], kind="stable")[:k]]


def merge(native, global_matches):
    # Keep both sources, but count the same geometric edge only once.
    na = byscore(native, 2048)
    gl = byscore(global_matches, 1024)
    a = np.concatenate([gl, na])
    _, idx = np.unique(a[:, :6], axis=0, return_index=True)
    idx.sort()
    return a[idx], len(gl)


def normals(c, x):
    near = c.tree.query(x)[1]
    return c.normals(near)


def direction(x, n, d):
    # Unsigned cosine of local surface normal with the point-pair direction.
    return ((n @ x.T - (n * x).sum(1, keepdim=True)) / d.clamp_min(0.1)).abs()


def affinity(a, b, na, nb):
    da, db = torch.cdist(a, a), torch.cdist(b, b)
    len_score = (1 - ((da - db) / 0.085).square()).clamp_min_(0.0)
    keep = (da > 0.13) & (db > 0.13)
    error = direction(a, na, da) - direction(b, nb, db)
    e = error.square()
    normal = (na @ na.T).abs() - (nb @ nb.T).abs()
    g = (e + e.T + 0.35 * normal.square()) / (2 * 0.19**2)
    return len_score * keep * (0.035 + 0.965 * torch.exp(-g))


def fit(a, b, w):
    w = w / np.maximum(w.sum(1, keepdims=True), 1.0e-10)
    x, y = w @ a, w @ b
    cov = (a.T[None] * w[:, None, :]) @ b - x[:, :, None] * y[:, None, :]
    u, d, vh = np.linalg.svd(cov)
    r = vh.transpose(0, 2, 1) @ u.transpose(0, 2, 1)
    vh[np.linalg.det(r) < 0, 2, :] *= -1
    r = vh.transpose(0, 2, 1) @ u.transpose(0, 2, 1)
    ts = np.broadcast_to(np.eye(4), (len(w), 4, 4)).copy()
    ts[:, :3, :3] = r
    ts[:, :3, 3] = y - (r @ x[:, :, None]).squeeze(-1)
    return ts[d[:, 1] > 1e-5]


def seed_fit(a, b, M, quality):
    n = len(a)
    if n < 6:
        return np.empty((0, 4, 4))
    q = quality * (M.sum(1) + 1)
    # Mixture of popular seeds and seeds distributed across the full list.
    ids = torch.cat(
        (
            torch.argsort(q, descending=True, stable=True)[:96],
            torch.linspace(0, n - 1, min(n, 128), device=M.device).long(),
        )
    ).unique()
    m = M[ids]
    common = (m @ M) * m
    support = common * quality[None]
    # Each seed builds its own local consensus, keeping alternative modes alive.
    y = support / (support.amax(1, keepdim=True) + 1e-6)
    y[torch.arange(len(ids), device=M.device), ids] = 1
    return fit(a, b, y.cpu().numpy().astype(float) ** 1.5)


@torch.no_grad()
def rank_matches(src, ref, native, glob, device="cuda"):
    x, ng = merge(native, glob)
    a, b, _ = pairs(x)
    if len(x) < 6:
        return x, np.empty((0, 4, 4)), np.empty((0, 4, 4))
    tens = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    M = affinity(tens(a), tens(b), tens(normals(src, a)), tens(normals(ref, b)))
    # Use each source's rank, since OT probability and cosine have different units.
    rank = np.r_[
        np.arange(ng) / max(ng, 1), np.arange(len(a) - ng) / max(len(a) - ng, 1)
    ]
    w = tens((1 - 0.65 * rank) ** 0.5)
    w[:ng] *= 1.25
    v = w
    for _ in range(3):
        z = M @ v
        v = w * (z / (z.mean() + 1e-6) + 0.08)
    order = torch.argsort(v, descending=True, stable=True).cpu().numpy()
    j = order[:512]
    jx = torch.as_tensor(j, device=device)
    # The exported pre-pose pool is also an actual input to hypothesis generation.
    ts = seed_fit(a[j], b[j], M[jx][:, jx], w[jx])
    tg = seed_fit(a[:ng], b[:ng], M[:ng, :ng], w[:ng])
    return x[j], ts, tg


def support(ts, corr, device):
    if not len(ts) or not len(corr):
        return np.zeros(len(ts))
    a, b, _ = pairs(corr)
    tt, x, y = [
        torch.as_tensor(z, dtype=torch.float32, device=device) for z in (ts, a, b)
    ]
    q = x @ tt[:, :3, :3].transpose(1, 2) + tt[:, None, :3, 3]
    return (
        (1.0 - (q - y).square().sum(-1) / 0.085**2)
        .clamp_min_(0)
        .square()
        .mean(1)
        .cpu()
        .numpy()
    )


def additional(src, ref, bank, glob, device="cuda"):
    s, r = Cloud(src), Cloud(ref)
    native = bank["nc"]
    top, ts, tg = rank_matches(s, r, native, glob, device)
    all_ts = np.concatenate([ts, tg])
    a = support(all_ts, top, device)
    b = support(all_ts, glob, device)
    mix = np.stack(
        [np.argsort(-a, kind="stable"), np.argsort(-b, kind="stable")], 1
    ).ravel()
    groups = separated(all_ts[mix], 12, src.mean(0), 0.75, 0.10)
    raw = pairs(native)
    c, d = pairs(top), pairs(glob)
    poses = []
    origin = []
    for k in groups:
        j = mix[k]
        poses.append(polish(all_ts[j], c if k % 2 == 0 else d))
        origin.append("graph" if j < len(ts) else "global")
    if not poses:
        return top, []
    rough = score(np.stack([features(x, s, r, [raw], 360) for x in poses]), "balanced")
    out = []
    for j in np.argsort(-rough)[:4]:
        t = refine(poses[j], s, r)
        out.append((t, features(t, s, r, [raw]), origin[j]))
    return top, out
