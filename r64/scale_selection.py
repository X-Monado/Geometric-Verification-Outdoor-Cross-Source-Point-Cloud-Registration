import numpy as np

from .sparse_gate import choose


def features(sc):
    f, b, m, u, v, n = sc.T
    return np.column_stack(
        [
            sc,
            np.sqrt(b),
            np.sqrt(v),
            m / (f + 0.02),
            n / (u + 0.02),
            f / (u + 0.02),
            m / (n + 0.02),
            b / (v + 0.0005),
            u - f,
            n - m,
            np.sqrt(f * m),
            np.sqrt(n * u),
        ]
    )


def quality(x, d):
    return ((features(x) - d["center"]) / d["scale"]) @ d["weight"] + d["bias"]


def decide(sc, scores, rule):
    old = np.array([int(v[0, 0] < 0.25 and choose(v, "mutual")) for v in sc])
    if rule is None:
        return old
    limit, margin, mode = rule
    diff = scores[:, 1] - scores[:, 0]
    ok = sc[:, 0, 0] < limit
    best = np.where((diff > margin) & ok, 1, old) if mode != "protect" else old.copy()
    if mode != "recover":
        best[(diff < -margin) & ok] = 0
    return best
