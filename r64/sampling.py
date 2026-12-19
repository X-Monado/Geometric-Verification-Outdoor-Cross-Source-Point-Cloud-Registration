import numpy as np


def sample(src, ref, index):
    return dict(
        src_points=src,
        ref_points=ref,
        src_feats=np.ones((len(src), 1), np.float32),
        ref_feats=np.ones((len(ref), 1), np.float32),
        metadata_index=index,
    )
