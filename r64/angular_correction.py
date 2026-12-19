import numpy as np


def supported(x):
    # Direction concentration, visible angular width (rad), near field limits (m).
    return (
        (x[..., 0] > 0.85)
        & (x[..., 2] > 0.8)
        & (x[..., 2] < 1.8)
        & (x[..., 43] > -0.5)
        & (x[..., 45] < 5)
    )


def limit(v, deg):
    return v / np.maximum(1.0, np.linalg.norm(v, axis=-1, keepdims=True) / deg)


def correction(x, prior, forecast, rule):
    initial = np.broadcast_to(prior, x.shape[:-1] + (3,)).copy()
    initial[..., 2] = 0
    if rule == "pitch":
        initial[..., 0] = 0
    elif rule == "tilt":
        pass
    elif rule in ("adaptive_tilt", "adaptive_heading"):
        initial[..., :2] = 0.5 * (initial[..., :2] + forecast[..., :2])
    else:
        raise ValueError(rule)
    initial = limit(initial, 0.55)
    if rule == "adaptive_heading":
        # Leave heading alone if the current pose is probably accurate.
        raw = forecast[..., 2]
        initial[..., 2] = np.where(
            (forecast[..., 3] < 0.5) & (np.abs(raw) > 0.5),
            np.clip(0.5 * raw, -0.75, 0.75),
            0.0,
        )
    return np.where(supported(x)[..., None], initial, 0.0)
