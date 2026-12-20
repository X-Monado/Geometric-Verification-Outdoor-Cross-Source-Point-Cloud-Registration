"""Pairwise routing from unlabeled geometry. Evaluated before opening any test labels."""

import numpy as np

RANK = ("learned", "geometry", "near", "near_gap", "supported", "trusted", "compatible")
REG = ("fixed", "free", "stable", "strong")
BASE = "learned_fixed"


def move(src, a, b):
    delta = src @ (a[:3, :3] - b[:3, :3]).T + (a[:3, 3] - b[:3, 3])
    return float(np.sqrt(np.mean(np.einsum("ij,ij->i", delta, delta))))


def rank(z, src):
    il = int(z["score"].argmax())
    ig = int(z["support"].argmax())
    u = float(z["support"][il])
    v = float(z["support"][ig])
    r = move(src, z["bank"][il].astype(float), z["bank"][ig].astype(float))
    return dict(
        s_learned=u,
        s_geometry=v,
        gap=v - u,
        disagreement=r,
        index_learned=il,
        index_geometry=ig,
    )


def choose(state, rule):
    g = state["gap"]
    s = state["s_geometry"]
    r = state["disagreement"]
    use = {
        "learned": False,
        "geometry": True,
        "near": r <= 1.2,
        "near_gap": r <= 1.2 and g >= 0.005,
        "supported": s >= 0.10 and g >= 0.005,
        "trusted": s >= 0.10 and r <= 1.2,
        "compatible": (s >= 0.10 and r <= 2.4) or r <= 0.6,
    }
    return "count" if use[rule] else "full"


def quality(z, src, tag, free):
    fb = z[tag].astype(float)
    c = z[tag + "_corr"].astype(float)
    residual = np.linalg.norm(c[:, :3] @ fb[:3, :3].T + fb[:3, 3] - c[:, 3:6], axis=1)
    return dict(
        local_support=float((residual < 0.6).mean()) if len(c) else 0.0,
        shift=move(src, fb, free),
    )


def relax(state, mode):
    return {
        "fixed": False,
        "free": True,
        "stable": state["local_support"] >= 0.05 and state["shift"] <= 0.3,
        "strong": state["local_support"] >= 0.10 and state["shift"] <= 0.6,
    }[mode]


def route(row, rank_mode, fit_mode):
    tag = choose(row["feature"], rank_mode)
    return tag + ("_free" if relax(row["quality"][tag], fit_mode) else "_fixed")


def grid():
    return [(r, w) for r in RANK for w in REG]
