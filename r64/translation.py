import numpy as np


def update(y, mode):
    # Keep the previous rotation. Back off on small estimated shifts.
    raw = y[..., :3]
    robust = y[..., 3:6]
    v = 0.7 * raw + 0.3 * robust
    if mode == "forward":
        v = v * np.array([1.0, 0.0, 0.0])
    elif mode == "confidence":
        v = v * np.array([1.0, 0.45, 0.45])
        v = v * np.clip((0.9 - y[..., 6:7]) / 0.6, 0.0, 1.0)
    elif mode == "conservative":
        v = v * np.array([1.0, 0.0, 0.0])
        v = v * np.clip((0.8 - y[..., 6:7]) / 0.5, 0.0, 1.0)
    elif mode != "full":
        raise ValueError(mode)
    return v / np.maximum(1.0, np.linalg.norm(v, axis=-1, keepdims=True) / 0.90)
