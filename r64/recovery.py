import numpy as np
import torch

from outdoor_adaptation import pose_guided_registration as pg

from .feedback import cloud_info, fused_coarse
from .feedback_ops import active_features
from .geometry import transformed
from .plane import flipped
from .surfaces import surface_fit


def fit_local(src, ref, score, prior):
    pose = prior.copy()
    for radius in [2.4, 1.8, 1.2, 1.2]:
        d = np.linalg.norm(transformed(src, pose) - ref, axis=1)
        mask = d < radius
        if mask.sum() < 12:
            break
        w = np.maximum(score[mask], 1.0e-8) * (1 - (d[mask] / radius) ** 2) ** 2
        w = w / w.sum()
        x, y = src[mask], ref[mask]
        cx, cy = w @ x, w @ y
        u, s, v = np.linalg.svd(((x - cx) * w[:, None]).T @ (y - cy))
        if s[1] < 1.0e-4:
            break
        r = v.T @ np.diag([1.0, 1.0, np.linalg.det(v.T @ u.T)]) @ u.T
        pose[:3, :3] = r
        pose[:3, 3] = cy - r @ cx
    return pose


@torch.no_grad()
def recover(native, model, head, i, info, src, ref, anchor):
    """Rank the surviving original proposals and reapply spatial matching once."""
    assert flipped(info)
    a, b = native["ref_corr_points"], native["src_corr_points"]
    poses, _ = pg.hypotheses(a, b, native["estimated_transform"], 7352 + 1009 * i)
    r, u = info["rv"], info["sv"]
    allowed = np.einsum("i,bij,j->b", r, poses[:, :3, :3].cpu().numpy(), u) > 0.90
    stats = {"remaining": int(allowed.sum()), "recovery": "none"}
    if not allowed.any():
        return anchor, stats
    poses = poses[torch.as_tensor(allowed, device=poses.device)]
    keys = ["ref_corr_points", "src_corr_points", "corr_scores"]
    keys.extend(
        side + "_" + name
        for side in ("ref", "src")
        for name in ("points_f", "points_c", "feats_c", "feats_f")
    )
    cache = {k: native[k].detach().cpu() for k in keys}
    coarse = {s + "_features": cache[s + "_feats_c"] for s in ("ref", "src")}
    clouds = cloud_info(cache, coarse, head.overlap, i + 75001)
    features, tie = active_features(native, clouds, poses, fused_coarse)
    scores = head.verifier(features)
    top = scores.topk(min(2, len(scores))).values
    if (
        tie
        or not torch.isfinite(top).all()
        or (len(top) > 1 and top[0] - top[1] < 1.0e-4)
    ):
        whole = pg.features_for_poses(cache, coarse, head.overlap, poses, i + 75001)
        scores = head.verifier(whole.to(poses.device))
    if not torch.isfinite(scores).all():
        return anchor, stats
    prior = poses[scores.argmax().view(1)]
    patches = {
        side[0] + suffix: native[side + "_node_corr_knn_" + field]
        for side in ("ref", "src")
        for suffix, field in [("p", "points"), ("m", "masks")]
    }
    raw = native["interaction_logits"]
    bias = pg.spatial_bias(raw, patches, prior, head.sigma_m)
    log = model.optimal_transport(
        raw + head.feedback_weight * bias, patches["rm"], patches["sm"]
    )
    dst, source, confidence, next_pose = model.fine_matching(
        patches["rp"],
        patches["sp"],
        patches["rm"],
        patches["sm"],
        log[:, :-1, :-1],
        log.new_ones(len(log)),
    )
    guess = prior[0].cpu().numpy().astype(float)
    candidate = next_pose.cpu().numpy().astype(float)
    stats["recovery"] = "feedback"
    deviation = np.median(
        np.linalg.norm(transformed(src, candidate) - transformed(src, guess), axis=1)
    )
    if not np.isfinite(deviation) or r @ candidate[:3, :3] @ u < 0.9 or deviation > 2.4:
        candidate = fit_local(
            b.cpu().numpy().astype(float),
            a.cpu().numpy().astype(float),
            native["corr_scores"].cpu().numpy().astype(float).reshape(-1),
            guess,
        )
        stats["recovery"] = "constrained_fit"
    if r @ candidate[:3, :3] @ u < 0.9:
        candidate = guess
        stats["recovery"] = "proposal"
    final = surface_fit(ref, src, candidate)
    if not np.isfinite(final).all() or r @ final[:3, :3] @ u < 0.9:
        return anchor, dict(remaining=stats["remaining"], recovery="none")
    return final, stats
