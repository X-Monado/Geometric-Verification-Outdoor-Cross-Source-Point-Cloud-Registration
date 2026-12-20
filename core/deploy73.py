from unittest.mock import patch
import numpy as np
import torch
import deploy72 as p
import front as f
import geometry71 as g
import consensus72 as co
import geometry73 as a
from retrieve73 import retrieve
class ReuseFirst:
    """Return the native output once. A sparse retry at another scale uses the real model."""

    def __init__(self, model, raw):
        self.model, self.raw = model, raw

    def __getattr__(self, key):
        return getattr(self.model, key)

    def __call__(self, arg):
        if self.raw is None:
            return self.model(arg)
        y, self.raw = self.raw, None
        return y


def original(x, net, raw, glob, s, r):
    # R72 used the exact same observation and seed to regenerate its bank three times.
    first = ReuseFirst(net[0], raw)
    cache = []
    generate = f.pg.hypotheses

    def generate_once(ref, src, t, seed):
        if (
            ref is not raw["ref_corr_points"]
            or src is not raw["src_corr_points"]
            or t is not raw["estimated_transform"]
            or seed != 7352 + int(x["metadata_index"]) * 1009
        ):
            return generate(ref, src, t, seed)
        if not cache:
            cache.append(generate(ref, src, t, seed))
        return cache[0]

    # The first model invocation is already complete; no duplicate graph transfer.
    with patch.object(f.pg, "hypotheses", generate_once):
        bank = p.b.forward(x, x, {}, (first, *net[1:]), "main")
    assert first.raw is None
    # Each of the two original geometry checks consumes the same source and reference.
    it = iter([s, r, s, r])

    def shared(x):
        c = next(it)
        assert np.array_equal(c.x, x)
        return c

    with patch.object(g, "Cloud", shared), patch.object(co, "Cloud", shared):
        z = p.select(x, bank, glob, True)
    assert next(it, None) is None
    return z
