"""No labels or benchmark identifiers are required to compute the score and dispatch a second pass."""

import numpy as np
from geometry71 import score

names = [
    "baseline",
    "native",
    "feedback",
    "refine_baseline",
    "refine_native",
    "refine_feedback",
    "other_hypothesis",
]


def route(rec, variant, mode, threshold=None):
    if variant == "base":
        return 0, False
    f = rec["feat"]
    sc = score(f, mode)
    if variant == "two":
        allowed = np.where(rec["sources"][: len(f)] <= 1)[0]
        return int(allowed[np.argmax(sc[allowed])]), False
    if variant == "refine":
        allowed = np.where(rec["sources"][: len(f)] < 6)[0]
        return int(allowed[np.argmax(sc[allowed])]), False
    top = int(sc.argmax())
    quality = float(score(f, "balanced")[top])
    if variant == "single" or (variant == "auto" and quality >= threshold):
        return top, False
    if variant not in ("dual", "auto"):
        raise ValueError(variant)
    if len(rec["combined"]) == len(f):
        return None, True
    return int(score(rec["combined"], mode).argmax()), True


def from_pool(rec, i):
    return int(rec["view"][i]), int(rec["sources"][i] in [1, 4, 6])
