import numpy as np

from .forest import arrays, predict

COLS = [0, 1, 3, 4, 5, 6, 7]


def scores(X, model):
    return predict(X[..., COLS, :], model) @ np.array([0.28, 0.24, 0.32, 0.16])


def decisions(q, dev, rule):
    peak = q[:, 1:].argmax(1) + 1
    change = q[np.arange(len(q)), peak] - q[:, 0]
    ok = (dev > rule["gate"]) & (change > rule["margin"])
    return np.where(ok, np.array(COLS)[peak], 0)


def flags(e):
    r, t = e.T
    return (r < 5) & (t < 2), (r < 2) & (t < 0.5)


def fit(z, mask):
    from sklearn.ensemble import ExtraTreesRegressor

    x = z["X"][mask][:, COLS].reshape(-1, 70)
    e = z["E"][mask][:, COLS].reshape(-1, 2)
    r, t = e.T
    y = np.column_stack([np.exp(-r / 4 - t / 0.9), np.exp(-r / 20 - t / 3), *flags(e)])
    seq = z["sequence"][z["ids"]][mask]
    w = np.repeat(1 / np.sqrt(np.bincount(seq)[seq]), len(COLS))
    reg = ExtraTreesRegressor(
        n_estimators=128,
        max_depth=12,
        min_samples_leaf=2,
        max_features=0.60,
        random_state=6419,
        n_jobs=3,
    )
    reg.fit(x, y, sample_weight=w)
    a = arrays(reg)
    np.testing.assert_allclose(predict(x, a), reg.predict(x), atol=1e-8)
    return a
