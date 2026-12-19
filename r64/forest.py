import numpy as np


def arrays(forest):
    trees = [m.tree_ for m in forest.estimators_]
    starts = np.cumsum([0] + [t.node_count for t in trees][:-1], dtype=np.int32)

    def children(key):
        parts = []
        for t, start in zip(trees, starts):
            c = getattr(t, key)
            parts.append(np.where(c < 0, np.arange(t.node_count), c) + start)
        return np.concatenate(parts).astype(np.int32)

    return dict(
        root=starts,
        feature=np.concatenate([np.maximum(0, t.feature) for t in trees]).astype(
            np.int32
        ),
        threshold=np.concatenate([t.threshold for t in trees]),
        left=children("children_left"),
        right=children("children_right"),
        values=np.concatenate([t.value[:, :, 0] for t in trees]),
        depth=max(t.max_depth for t in trees),
    )


def predict(features, model):
    x = np.asarray(features, dtype=np.float32)
    shape = x.shape[:-1]
    x = x.reshape(-1, x.shape[-1])
    results = []
    for start in range(0, len(x), 256):
        batch = x[start : start + 256]
        pos = np.tile(model["root"], (len(batch), 1))
        ix = np.arange(len(batch))[:, None]
        for _ in range(int(model["depth"])):
            right = batch[ix, model["feature"][pos]] > model["threshold"][pos]
            pos = np.where(right, model["right"][pos], model["left"][pos])
        results.append(model["values"][pos].mean(axis=1))
    return np.concatenate(results).reshape(*shape, -1)
