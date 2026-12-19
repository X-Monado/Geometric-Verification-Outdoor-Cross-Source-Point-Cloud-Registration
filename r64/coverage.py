import numpy as np


def support(x):
    # three point subsets, four radii, four observables
    g = (
        x[..., 10:]
        .reshape(*x.shape[:-1], 3, 20)[..., :16]
        .reshape(*x.shape[:-1], 3, 4, 4)
    )
    return (g[..., 0] + g[..., 1] + 1 - g[..., 2] + g[..., 3]).mean((-1, -2)) * 0.25


def check(x, pick):
    a = support(x)
    delta = a[np.arange(len(pick)), pick] - a[:, 0]
    return np.where(delta > 0, pick, 0), delta
