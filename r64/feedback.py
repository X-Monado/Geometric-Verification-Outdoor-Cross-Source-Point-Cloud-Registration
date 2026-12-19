import numpy as np
import torch
import triton
import triton.language as tl
from scipy.spatial import cKDTree

from outdoor_adaptation import pose_guided_registration as pg

from .feedback_ops import coarse_support, fast_feedback


@triton.jit(do_not_specialize=["n"])
def _closest_three(q, p, distances, indices, ties, n, block: tl.constexpr):
    # One program per query. Only the top three entries and a tie flag leave the block.
    i = tl.program_id(0)
    j = tl.arange(0, block)
    dx = tl.load(p + 3 * j, j < n, float("inf")) - tl.load(q + 3 * i)
    dy = tl.load(p + 3 * j + 1, j < n, 0.0) - tl.load(q + 3 * i + 1)
    dz = tl.load(p + 3 * j + 2, j < n, 0.0) - tl.load(q + 3 * i + 2)
    d = dx * dx + dy * dy + dz * dz
    smallest, idx = tl.min(d, axis=0, return_indices=True)
    tl.store(indices + 3 * i, idx)
    tl.store(distances + 3 * i, tl.sqrt(smallest))
    d = tl.where(j == idx, float("inf"), d)
    second, idx2 = tl.min(d, axis=0, return_indices=True)
    tl.store(indices + 3 * i + 1, idx2)
    tl.store(distances + 3 * i + 1, tl.sqrt(second))
    d = tl.where(j == idx2, float("inf"), d)
    third, idx3 = tl.min(d, axis=0, return_indices=True)
    tl.store(indices + 3 * i + 2, idx3)
    tl.store(distances + 3 * i + 2, tl.sqrt(third))
    fourth = tl.min(tl.where(j == idx3, float("inf"), d), axis=0)
    eps = 1.0e-12 * (1.0 + third)
    tl.store(
        ties + i,
        ((second - smallest) <= eps)
        | ((third - second) <= eps)
        | ((fourth - third) <= eps),
    )


def knn3(moved, points):
    queries = moved.reshape(-1, 3).contiguous()
    distances = queries.new_empty(queries.shape)
    ids = torch.empty_like(queries, dtype=torch.int32)
    ties = torch.empty(len(queries), device=queries.device, dtype=torch.bool)
    width = max(1024, triton.next_power_of_2(len(points)))
    _closest_three[(len(queries),)](
        queries,
        points.contiguous(),
        distances,
        ids,
        ties,
        len(points),
        width,
        num_warps=1 if width <= 512 else 2,
    )
    return distances.view_as(moved), ids.view_as(moved), ties.any()


def fused_coarse(moved, query, memory):
    if not 3 <= len(memory["points"]) <= 4096:
        return coarse_support(moved, query, memory)
    device = moved.device
    ids = query["ids"]
    points = torch.as_tensor(memory["points"], device=device)
    d, index, tied = knn3(moved, points)
    cos = np.stack([(memory["features"] * v).sum(-1) for v in query["features"][ids]])
    lookup = torch.as_tensor(cos, device=device)
    qids = torch.arange(len(ids), device=device)
    cosine = lookup[qids[None, :, None], index].double()
    prob = torch.as_tensor(memory["prob"], device=device)
    weights = (
        torch.as_tensor(query["prob"][ids], device=device)[None, :, None] * prob[index]
    )
    denom = weights.double().sum((1, 2)).clamp_min(1e-8)
    values = []
    for radius in (2.4, 4.8, 9.6):
        near = d[:, :, 0] < radius
        soft = torch.exp(-0.5 * (d / radius) ** 2)
        feat = cosine.clamp_min(0) * soft
        values.extend(
            (
                near.double().mean(1),
                soft[:, :, 0].mean(1),
                (cosine[:, :, 0] * near).sum(1) / near.sum(1).clamp_min(1),
                feat.amax(2).mean(1),
                (feat * weights).sum((1, 2)) / denom,
            )
        )
    return torch.stack(values, 1), tied


def cloud_info(out, coarse, head, seed):
    # Identical overlap and sampling, skipping normalization of unused fine descriptors.
    rng = np.random.RandomState(seed)
    clouds = {}
    for side in ("ref", "src"):
        pc = out[side + "_points_c"].numpy().astype(float)
        pf = out[side + "_points_f"].numpy().astype(float)
        fc = coarse[side + "_features"]
        prob = head(fc).sigmoid().numpy()
        fp = prob[cKDTree(pc).query(pf)[1]]
        weights = (fp + 0.05) / (fp + 0.05).sum()
        fid = rng.choice(len(pf), min(128, len(pf)), replace=False, p=weights)
        cid = np.argsort(-prob, kind="stable")[:64]
        clouds[side] = dict(
            fine=dict(points=pf, ids=fid),
            coarse=dict(points=pc, ids=cid, features=pg.unit(fc.numpy()), prob=prob),
        )
    return clouds


def feedback(model, refiner, native, index, profile, audit=False):
    return fast_feedback(
        refiner,
        native,
        model.optimal_transport,
        model.fine_matching,
        hypothesis_seed=7352 + index * 1009,
        sampling_seed=index + 75001,
        audit=audit,
        profile=profile,
        coarse_fn=fused_coarse,
        cloud_fn=cloud_info,
    )
