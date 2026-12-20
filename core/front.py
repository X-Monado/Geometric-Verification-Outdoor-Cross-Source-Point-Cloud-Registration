"""Label-free common-prefix replay for large-module inference ablations."""

import time, os, sys, hashlib, json, argparse, copy
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import numpy as np
import torch
from crossreg.runtime import settings, dataset, check_digest, metadata_path, cuda
from outdoor_adaptation import pose_guided_registration as pg
from outdoor_registration.data import voxelize
from r64 import refinement, matching, feedback_ops, feedback, model
from r64.sampling import sample
from r64.plane import orientation, flipped
from r64.model import ROOT
import fast

A = Path(__file__).resolve().parent
P = A.parents[1]


def xyz_digest(x):
    h = hashlib.sha256()
    for k in ("src_points", "ref_points"):
        h.update(str(x[k].shape).encode())
        h.update(x[k].tobytes())
    return h.hexdigest()


def zoom(ds, i, x):
    raw = refinement.raw_for(ds, i, x)
    if raw is None:
        return
    a, b = [voxelize(v, 0.15) for v in raw]
    if len(b) > 30000:
        rng = np.random.RandomState(7351 + i + 100000)
        b = b[np.sort(rng.choice(len(b), 30000, replace=False))]
    return sample(a * 2.0, b * 2.0, i)


def collate(x, net, threads):
    obs = {k: x[k] for k in ("src_points", "ref_points", "src_feats", "ref_feats")}
    return refinement.graph_batch(obs, net[1], net[2], threads=threads)


def npcpu(x):
    return x.detach().cpu().numpy()


def pose(out):
    return npcpu(out["estimated_transform"])


def corr(out):
    return np.column_stack(
        [npcpu(out[k]) for k in ("src_corr_points", "ref_corr_points", "corr_scores")]
    )


def rematch(m, raw, logits):
    args = [
        raw[s + "_node_corr_knn_" + key]
        for key in ("points", "masks")
        for s in ("ref", "src")
    ]
    log = m.optimal_transport(logits, *args[2:])
    r, s, c, T = m.fine_matching(*args, log[:, :-1, :-1], log.new_ones(len(log)))
    return dict(
        estimated_transform=T,
        ref_corr_points=r,
        src_corr_points=s,
        corr_scores=c,
        interaction_logits=logits,
    )


def from_prior(m, h, raw, p):
    data = {
        k + suffix: raw[s + "_node_corr_knn_" + field]
        for k, s in [("r", "ref"), ("s", "src")]
        for suffix, field in [("p", "points"), ("m", "masks")]
    }
    v = raw["interaction_logits"]
    return rematch(
        m, raw, v + h.feedback_weight * pg.spatial_bias(v, data, p[None], h.sigma_m)
    )


def predict(m, h, raw, i):
    # Collect scores for offline diagnostics without changing verification.
    store = []
    hook = h.verifier.register_forward_hook(
        lambda mod, inp, out: store.append((inp[0][:, 72].clone(), out.clone()))
    )
    try:
        info = {}
        y = feedback.feedback(m, h, raw, i, info)
    finally:
        hook.remove()
    support, score = store[-1]
    return y, info, support, score


def native_outputs(batch, m):
    before = []

    def capture(module, args):
        if m._active:
            before.append(args[0])

    hook = m.optimal_transport.register_forward_pre_hook(capture, prepend=True)
    try:
        raw = m(cuda(batch))
    finally:
        hook.remove()
    assert len(before) == 1
    # The model hook replaces these original 256-D dot products with residual interaction logits.
    alt = dict(raw)
    alt.update(rematch(m, raw, before[0]))
    return raw, alt


def gen(raw, i):
    return pg.hypotheses(
        raw["ref_corr_points"],
        raw["src_corr_points"],
        raw["estimated_transform"],
        7352 + i * 1009,
    )[0]

class Neutral(torch.nn.Module):
    def forward(self, x):
        return x.new_zeros(len(x))


class Geometry(torch.nn.Module):
    def forward(self, x):
        return x[:, 72]  # fraction of original matches with residual < 0.6 m


def variant(head, name):
    h = copy.copy(head)
    if name == "neutral":
        h.overlap = Neutral()
    elif name == "count":
        h.verifier = Geometry()
    elif name == "native":
        h.feedback_weight = 0.0
    return h
