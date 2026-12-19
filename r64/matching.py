from types import MethodType

import torch
from scipy.spatial import cKDTree

from . import refinement
from .graph import now
from .point_to_plane import anchored_fit
from .surfaces import _Normals


class ParallelTree(cKDTree):
    def __init__(self, ref, workers):
        super().__init__(ref)
        self.nworkers = workers

    def query(self, x, **kwargs):
        n = len(x)
        return super().query(x, workers=self.nworkers if n > 3800 else 1, **kwargs)


def surface(ref, src, fb, workers):
    if len(ref) < 12 or len(src) < 40:
        return fb.copy()
    tree = ParallelTree(ref, workers)
    normals = _Normals(tree, ref)
    return anchored_fit(tree, ref, normals, normals.confidence, src, fb, 0.6, 0.05, 5)


def corr(self, scores, ref_mask, src_mask):
    # topk indices along one axis are unique, including in the presence of ties.
    a, ia = scores.topk(k=self.k, dim=2)
    b, ib = scores.topk(k=self.k, dim=1)
    u = torch.zeros_like(scores).scatter_(2, ia, a) > self.confidence_threshold
    v = torch.zeros_like(scores).scatter_(1, ib, b) > self.confidence_threshold
    return (
        ((u & v) if self.mutual else (u | v))
        & ref_mask.unsqueeze(2)
        & src_mask.unsqueeze(1)
    )


def rigid(self, src, ref, weights):
    # Retain the original CPU SVD (including small singular values) and GPU reductions.
    single = src.ndim == 2
    if single:
        src, ref, weights = src[None], ref[None], weights[None]
    w = torch.where(weights < self.weight_thresh, torch.zeros_like(weights), weights)
    w = (w / (w.sum(1, keepdim=True) + self.eps)).unsqueeze(2)
    cs = (src * w).sum(1, keepdim=True)
    cr = (ref * w).sum(1, keepdim=True)
    H = (src - cs).permute(0, 2, 1) @ (w * (ref - cr))
    u, _, v = torch.svd(H.cpu())
    ut = u.transpose(1, 2).to(src.device, non_blocking=True)
    v = v.to(src.device, non_blocking=True)
    eye = torch.eye(3, device=src.device).unsqueeze(0).repeat(len(src), 1, 1)
    eye[:, -1, -1] = torch.sign(torch.det(v @ ut))
    R = v @ eye @ ut
    t = cr.permute(0, 2, 1) - R @ cs.permute(0, 2, 1)
    pose = torch.eye(4, device=src.device)[None].repeat(len(src), 1, 1)
    pose[:, :3, :3] = R
    pose[:, :3, 3] = t.squeeze(2)
    return pose[0] if single else pose


def transport(self, scores, row, col):
    # Same padded marginals, log-domain reductions and dustbin as the checkpoint.
    b, m, n = scores.shape
    mr = torch.nn.functional.pad(~row, (0, 1), value=False)
    mc = torch.nn.functional.pad(~col, (0, 1), value=False)
    s = torch.cat(
        (
            torch.cat((scores, self.alpha.expand(b, m, 1)), dim=2),
            self.alpha.expand(b, 1, n + 1),
        ),
        dim=1,
    )
    s.masked_fill_(mr[:, :, None] | mc[:, None, :], -self.inf)
    nr = row.float().sum(1)
    nc = col.float().sum(1)
    norm = -torch.log(nr + nc)
    mu = norm[:, None].expand(-1, m + 1).clone()
    nu = norm[:, None].expand(-1, n + 1).clone()
    mu[:, -1] = torch.log(nc) + norm
    nu[:, -1] = torch.log(nr) + norm
    mu.masked_fill_(mr, -self.inf)
    nu.masked_fill_(mc, -self.inf)
    return self.log_sinkhorn_normalization(s, mu, nu) - norm[:, None, None]


class Captured:
    """Batch-one sequential evaluation only. Never replay one pair's outputs for another."""

    def __init__(self, ot):
        self.ot = ot
        self.graph = None
        self.shape = (256, 128, 128)

    def __call__(self, x, r, c):
        if x.shape != self.shape or not x.is_cuda or x.dtype != torch.float32:
            return transport(self.ot, x, r, c)
        if self.graph is None:
            self.buffers = [u.contiguous().clone() for u in (x, r, c)]
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                transport(self.ot, *self.buffers)
            torch.cuda.current_stream().wait_stream(s)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=s):
                self.y = transport(self.ot, *self.buffers)
        else:
            for dst, src in zip(self.buffers, (x, r, c)):
                dst.copy_(src)
        self.graph.replay()
        return self.y.clone()


def accelerate(net, capture=True):
    # Only modify this model instance. The caller must keep a separate baseline.
    model, cfg, limits, head = net
    if model.training or model.fine_matching.use_dustbin:
        raise ValueError("Requires the frozen joint model in evaluation mode")
    lgr = model.fine_matching
    assert lgr.procrustes.return_transform
    lgr.compute_correspondence_matrix = MethodType(corr, lgr)
    lgr.procrustes.forward = MethodType(rigid, lgr.procrustes)
    ot = model.optimal_transport
    ot.forward = Captured(ot) if capture else MethodType(transport, ot)
    return net


@torch.no_grad()
def register(
    sample,
    net,
    config,
    raw=None,
    workers=6,
    profile=None,
    prepared=None,
    background=None,
):
    model, cfg, limits, head = net
    if not 1 <= workers <= 12:
        raise ValueError("invalid CPU worker count")
    i = int(sample["metadata_index"])
    obs = {k: sample[k] for k in ("src_points", "ref_points", "src_feats", "ref_feats")}
    src, ref = [obs[k + "_points"].astype(float) for k in ("src", "ref")]
    t0 = now() if profile is not None else 0
    batch = refinement.cuda(
        refinement.graph_batch(obs, cfg, limits, threads=workers)
        if prepared is None
        else prepared
    )
    t1 = now() if profile is not None else 0
    out = model(batch)
    t2 = now() if profile is not None else 0
    info = {}
    fb = (
        refinement.feedback(model, head, out, i, info)["estimated_transform"]
        .cpu()
        .numpy()
        .astype(float)
    )
    native = out["estimated_transform"].cpu().numpy().astype(float)
    t3 = now() if profile is not None else 0
    if background is not None:
        return background.submit(finish_cpu, src, ref, native, fb, config, workers)
    base = surface(ref, src, fb, workers)
    t4 = now() if profile is not None else 0
    plane = refinement.orientation(src, ref, base)
    active = False
    if refinement.flipped(plane):
        alt, _ = refinement.recover(out, model, head, i, plane, src, ref, base)
        if refinement.verify_switch(src, ref, base, alt)[0]:
            base = alt
        pose = base
    else:
        pose, active = refinement.adjust(src, ref, native, fb, base, plane, config)
    reason = "off"
    if profile is not None:
        profile.update(
            graph=t1 - t0,
            native=t2 - t1,
            feedback=t3 - t2,
            surface=t4 - t3,
            other=now() - t4,
            patches=out["interaction_logits"].shape[0],
            **info
        )
    return dict(source_to_reference=pose.tolist(), fan=bool(active), sparse=reason)


def finish_cpu(src, ref, native, fb, config, workers):
    base = surface(ref, src, fb, workers)
    plane = refinement.orientation(src, ref, base)
    if refinement.flipped(plane):
        return None  # Rerun in the foreground to keep the recovery network single-threaded.
    pose, active = refinement.adjust(src, ref, native, fb, base, plane, config)
    return dict(source_to_reference=pose.tolist(), fan=bool(active), sparse="off")
