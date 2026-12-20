"""Alternative pose-independent global retrieval. No pose or projection inputs."""

import torch
import numpy as np


@torch.no_grad()
def retrieve(raw, mode="scaled", limit=2048):
    a, b = [raw[k + "_feats_f"] for k in ("src", "ref")]
    x, y = [raw[k + "_points_f"] for k in ("src", "ref")]
    if mode == "scaled":
        a, b = [torch.nn.functional.normalize(v, dim=1) for v in (a, b)]
        scale = 50.0
    elif mode == "dot":
        scale = 0.0625
    else:
        raise ValueError(mode)
    # Keep a bounded number of proposals per row, but normalize over all points in both directions.
    top = []
    column = None
    for j in range(0, len(a), 1024):
        c = (a[j : j + 1024] @ b.T) * scale
        marginal = c.logsumexp(0)
        column = marginal if column is None else torch.logaddexp(column, marginal)
        v, ind = c.topk(min(5, len(b)), dim=1)
        top.append((2 * v - c.logsumexp(1, keepdim=True), ind))
    h, idx = (torch.cat(z) for z in zip(*top))
    z = h - column[idx]
    s, k = z.flatten().topk(min(z.numel(), limit))
    i = k // z.size(1)
    j = idx.flatten()[k]
    quality = ((s - s[0]) * 0.25).exp().clamp_min(1e-4)
    return torch.cat([x[i], y[j], quality[:, None]], dim=1).cpu().numpy()
