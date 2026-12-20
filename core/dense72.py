"""Full-fragment, mutual nearest neighbours. No pose or GT as an input."""

import torch
import numpy as np


@torch.no_grad()
def dense(raw):
    s, r = [raw[k + "_feats_f"] for k in ("src", "ref")]
    src, ref = [raw[k + "_points_f"] for k in ("src", "ref")]
    # Bounded memory. Mutual best matches under cosine similarity.
    s, r = [torch.nn.functional.normalize(x, dim=1) for x in (s, r)]
    best, ind, inv, opp = [], [], None, None
    for start in range(0, len(s), 2048):
        corr = s[start : start + 2048] @ r.T
        v, j = corr.max(1)
        w, k = corr.max(0)
        if inv is None:
            inv, opp = k, w
        else:
            inv = torch.where(w > opp, k + start, inv)
            opp = torch.maximum(w, opp)
        best.append(v)
        ind.append(j)
    a, b = torch.cat(best), torch.cat(ind)
    i = torch.nonzero(inv[b] == torch.arange(len(b), device=b.device), as_tuple=True)[0]
    return torch.cat([src[i], ref[b[i]], a[i, None]], dim=1).cpu().numpy()
