import time

import numpy as np
import torch
from geotransformer.modules.ops import grid_subsample
from geotransformer.utils.data import registration_collate_fn_stack_mode
from scipy.spatial import cKDTree

from .neighbors import extension


def nearest(q, s, nq, ns, radius):
    """Recompute ambiguous float32 ordering with the original radius sort."""
    rows = []
    offset = 0
    for query, support in zip(q.split(nq.tolist()), s.split(ns.tolist())):
        points, memory = query.numpy(), support.numpy()
        d, ids = cKDTree(memory).query(points, k=2)
        index = ids[:, 0].copy()
        # Re-evaluate near-ties and points near the strict radius in the original float kernel.
        uncertain = (d[:, 1] - d[:, 0] <= 1.0e-5 * (1 + d[:, 0])) | (
            np.abs(d[:, 0] - radius) <= 1.0e-5 * (1 + radius)
        )
        index[d[:, 0] >= radius] = len(memory)
        if uncertain.any():
            fallback = extension().neighbors(
                points[uncertain],
                memory,
                [int(uncertain.sum())],
                [len(memory)],
                radius,
                1,
                1,
            )
            index[uncertain] = fallback[:, 0] if fallback.shape[1] else len(memory)
        rows.append(np.where(index < len(memory), index + offset, len(s)))
        offset += len(memory)
    return torch.from_numpy(np.concatenate(rows)).view(-1, 1)


def graph_batch(sample, cfg, limits, threads=2):
    net = cfg.backbone
    if net.num_stages != 5:
        raise ValueError("This graph is specific to the five-stage release decoder.")
    batch = registration_collate_fn_stack_mode(
        [sample],
        net.num_stages,
        net.init_voxel_size,
        net.init_radius,
        limits,
        precompute_data=False,
    )
    points = [batch["points"]]
    lengths = [batch["lengths"]]
    for i in range(1, 5):
        p, n = grid_subsample(points[-1], lengths[-1], net.init_voxel_size * 2**i)
        points.append(p)
        lengths.append(n)

    def edges(i, j):
        result = extension().neighbors(
            points[i].numpy(),
            points[j].numpy(),
            lengths[i].tolist(),
            lengths[j].tolist(),
            net.init_radius * 2**j,
            limits[j],
            threads,
        )
        return torch.from_numpy(result).contiguous()

    # Decoder ends at level 1. nearest_upsample only reads column zero.
    up = [None] + [
        nearest(
            points[i],
            points[i + 1],
            lengths[i],
            lengths[i + 1],
            net.init_radius * 2 ** (i + 1),
        )
        for i in (1, 2, 3)
    ]
    batch.update(
        points=points,
        lengths=lengths,
        neighbors=[edges(i, i) for i in range(5)],
        subsampling=[edges(i + 1, i) for i in range(4)],
        upsampling=up,
    )
    return batch


def now():
    torch.cuda.synchronize()
    return time.perf_counter()
