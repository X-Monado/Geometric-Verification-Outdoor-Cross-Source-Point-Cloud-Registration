import torch

from crossreg.runtime import cuda

from .feedback import feedback
from .graph import graph_batch
from .plane import flipped, orientation
from .recovery import recover
from .surfaces import surface_fit
from .verification import verify_switch


@torch.no_grad()
def register(sample, net, calibration=None):
    base_model, cfg, limits, head = net
    obs = {k: sample[k] for k in ("ref_points", "src_points", "ref_feats", "src_feats")}
    i = int(sample["metadata_index"])
    raw = base_model(cuda(graph_batch(obs, cfg, limits, threads=2)))
    result = feedback(base_model, head, raw, i, {})
    src, ref = [obs[k + "_points"].astype(float) for k in ("src", "ref")]

    fb = result["estimated_transform"].cpu().numpy().astype(float)
    base = surface_fit(ref, src, fb)
    plane = orientation(src, ref, base)
    if flipped(plane):
        alt, _ = recover(raw, base_model, head, i, plane, src, ref, base)
        if verify_switch(src, ref, base, alt)[0]:
            base = alt
    return dict(safe=base.tolist())
