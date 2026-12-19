import numpy as np
import torch
import triton
import triton.language as tl

from outdoor_adaptation import pose_guided_registration as pg


@triton.jit
def _nearest_squared(
    queries, reference, out, n, m, query_block: tl.constexpr, ref_block: tl.constexpr
):
    # Only the distance, not the nearest index, enters fine-scale support.
    q = tl.program_id(0) * query_block + tl.arange(0, query_block)
    x = tl.load(queries + 3 * q, q < n, 0.0)
    y = tl.load(queries + 3 * q + 1, q < n, 0.0)
    z = tl.load(queries + 3 * q + 2, q < n, 0.0)
    best = tl.full((query_block,), float("inf"), tl.float64)
    for start in range(0, m, ref_block):
        j = start + tl.arange(0, ref_block)
        rx = tl.load(reference + 3 * j, j < m, float("inf"))
        ry = tl.load(reference + 3 * j + 1, j < m, 0.0)
        rz = tl.load(reference + 3 * j + 2, j < m, 0.0)
        dx = x[:, None] - rx[None, :]
        dy = y[:, None] - ry[None, :]
        dz = z[:, None] - rz[None, :]
        best = tl.minimum(best, tl.min(dx * dx + dy * dy + dz * dz, axis=1))
    tl.store(out + q, best, q < n)


def fine_support(moved, memory):
    queries = moved.reshape(-1, 3).contiguous()
    points = torch.as_tensor(memory["points"], device=moved.device).contiguous()
    d2 = moved.new_empty(len(queries))
    _nearest_squared[(triton.cdiv(len(queries), 32),)](
        queries, points, d2, len(queries), len(points), 32, 128, num_warps=4
    )
    d2 = d2.view(moved.shape[:2])
    values = []
    for radius in (0.3, 0.6, 1.2, 2.4):
        values.extend(
            [
                (d2 < radius**2).double().mean(1),
                torch.exp(-0.5 * d2 / radius**2).mean(1),
            ]
        )
    return torch.stack(values, 1)


def coarse_support(moved, query, memory):
    device = moved.device
    ids = query["ids"]
    points = torch.as_tensor(memory["points"], device=device)
    k = min(3, len(points))
    # Evaluate the same float32 descriptor dot product only once per point pair.
    f = query["features"][ids]
    raw = memory["features"]
    cos = np.stack([(raw * v).sum(-1) for v in f])
    lookup = torch.as_tensor(cos, device=device)
    prob = torch.as_tensor(memory["prob"], device=device)
    qprob = torch.as_tensor(query["prob"][ids], device=device)
    qids = torch.arange(len(ids), device=device)
    chunks = []
    tied = []
    # Bound the temporary distance matrix independently of the proposal count.
    block = max(1, min(1024, 8_000_000 // (len(ids) * len(points))))
    for region in moved.split(block):
        distances = torch.cdist(
            region.flatten(0, 1), points, compute_mode="donot_use_mm_for_euclid_dist"
        )
        nearest, index = distances.topk(
            min(k + 1, len(points)), largest=False, sorted=True
        )
        tied.append((nearest[:, 1:] == nearest[:, :-1]).any())
        d = nearest[:, :k].reshape(len(region), len(ids), k)
        index = index[:, :k].reshape_as(d)
        cosine = lookup[qids[None, :, None], index].double()
        weights = qprob[None, :, None] * prob[index]
        denom = weights.double().sum((1, 2)).clamp_min(1e-8)
        values = []
        for radius in (2.4, 4.8, 9.6):
            near = d[:, :, 0] < radius
            soft = torch.exp(-0.5 * (d / radius) ** 2)
            feat = cosine.clamp_min(0) * soft
            values.extend(
                [
                    near.double().mean(1),
                    soft[:, :, 0].mean(1),
                    (cosine[:, :, 0] * near).sum(1) / near.sum(1).clamp_min(1),
                    feat.amax(2).mean(1),
                    (feat * weights).sum((1, 2)) / denom,
                ]
            )
        chunks.append(torch.stack(values, 1))
    return torch.cat(chunks), torch.stack(tied).any()


def correspondence_support(out, rot, trans):
    src = out["src_corr_points"].double()
    ref = out["ref_corr_points"].double()
    weights = out["corr_scores"].double()
    denom = weights.sum().clamp_min(1e-8)
    chunks = []
    for r, t in zip(rot.split(256), trans.split(256)):
        delta = src @ r.transpose(1, 2) + t[:, None] - ref
        squared = delta.square().sum(-1)
        values = []
        for radius in (0.3, 0.6, 1.2, 2.4):
            good = squared < radius**2
            values.extend([good.double().mean(1), (good * weights).sum(1) / denom])
        chunks.append(torch.stack(values, 1))
    return torch.cat(chunks)


def active_features(out, clouds, poses, coarse_fn=coarse_support):
    matrix = poses.double()
    r = matrix[:, :3, :3]
    t = matrix[:, :3, 3]
    inv = r.transpose(1, 2)
    reverse = -(inv @ t.unsqueeze(-1)).squeeze(-1)
    # Keep original column positions for the frozen normalization and index buffers.
    features = poses.new_zeros(len(poses), 83)
    ties = []
    for direction, (a, b, rot, trans) in enumerate(
        [("src", "ref", r, t), ("ref", "src", inv, reverse)]
    ):
        for level in ["fine", "coarse"]:
            query, memory = clouds[a][level], clouds[b][level]
            points = torch.as_tensor(query["points"][query["ids"]], device=poses.device)
            moved = points @ rot.transpose(1, 2) + trans[:, None]
            if level == "fine":
                offset = 20 * direction
                features[:, offset : offset + 20].view(len(poses), 4, 5)[:, :, :2] = (
                    fine_support(moved, memory).reshape(-1, 4, 2)
                )
            else:
                offset = 40 + 15 * direction
                values, tied = coarse_fn(moved, query, memory)
                features[:, offset : offset + 15] = values
                ties.append(tied)
    features[:, 70:78] = correspondence_support(out, r, t)
    context = []
    for side in ("ref", "src"):
        prob = clouds[side]["coarse"]["prob"]
        context.extend([float(prob.mean()), float(prob.std())])
    context.append(
        np.log(
            len(clouds["src"]["fine"]["points"]) / len(clouds["ref"]["fine"]["points"])
        )
    )
    features[:, 78:] = poses.new_tensor(context)
    return features, torch.stack(ties).any()


@torch.no_grad()
def fast_feedback(
    refiner,
    out,
    optimal_transport,
    matcher,
    *,
    hypothesis_seed,
    sampling_seed,
    audit=False,
    profile=None,
    coarse_fn=coarse_support,
    cloud_fn=pg.cloud_info,
):
    if matcher.use_global_score:
        raise ValueError("The direct feedback head requires local matching scores.")
    poses, stats = pg.hypotheses(
        out["ref_corr_points"],
        out["src_corr_points"],
        out["estimated_transform"],
        hypothesis_seed,
    )
    keys = ["ref_corr_points", "src_corr_points", "corr_scores"]
    keys.extend(
        side + "_" + name
        for side in ("ref", "src")
        for name in ("points_f", "points_c", "feats_c", "feats_f")
    )
    cpu = {k: out[k].detach().cpu() for k in keys}
    coarse = {side + "_features": cpu[side + "_feats_c"] for side in ("ref", "src")}
    indices = refiner.verifier.indices
    expected = [i for i in range(83) if i >= 40 or i % 5 < 2]
    if indices.tolist() != expected:
        raise ValueError("Incompatible verifier feature subset")
    clouds = cloud_fn(cpu, coarse, refiner.overlap, sampling_seed)
    features, tied = active_features(out, clouds, poses, coarse_fn)
    scores = refiner.verifier(features)
    top = scores.topk(min(2, len(scores)))
    # Equal coarse distances can produce different neighbour orders. Use the
    # original CPU path for these and for close or non-finite ranking decisions.
    margin = float(top.values[0] - top.values[1]) if len(scores) > 1 else 1.0
    fallback = bool(tied) or not np.isfinite(margin) or margin < 1e-4
    if profile is not None:
        profile.update(proposals=len(poses), cpu_fallback=fallback, tied=bool(tied))
    if fallback or audit:
        reference = pg.features_for_poses(
            cpu, coarse, refiner.overlap, poses, sampling_seed
        ).to(poses.device)
        original = refiner.verifier(reference)
        if audit:
            profile.update(
                feature_delta=float(
                    (reference[:, indices] - features[:, indices]).abs().max()
                ),
                score_delta=float((original - scores).abs().max()),
                same_top=bool(original.argmax() == scores.argmax()),
            )
        if fallback:
            scores = original
    prior = poses[scores.argmax().view(1)]
    # The network already emitted the exact patches used by its transport layer.
    data = {
        short + suffix: out[side + "_node_corr_knn_" + field]
        for short, side in [("r", "ref"), ("s", "src")]
        for suffix, field in [("p", "points"), ("m", "masks")]
    }
    raw = out["interaction_logits"]
    logits = raw + refiner.feedback_weight * pg.spatial_bias(
        raw, data, prior, refiner.sigma_m
    )
    log = optimal_transport(logits, data["rm"], data["sm"])
    ref, src, confidence, pose = matcher(
        data["rp"],
        data["sp"],
        data["rm"],
        data["sm"],
        log[:, :-1, :-1],
        log.new_ones(len(log)),
    )
    return dict(
        estimated_transform=pose,
        ref_corr_points=ref,
        src_corr_points=src,
        corr_scores=confidence,
        pose_prior=prior[0],
        hypothesis_stats=stats,
    )
