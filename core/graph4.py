"""Four-level version of the local r64 graph builder."""

from r64.graph import *


def graph_batch(sample, cfg, limits, threads=2):
    net = cfg.backbone
    if net.num_stages != 4:
        raise ValueError("This graph is specific to the four-stage release decoder.")
    batch = registration_collate_fn_stack_mode(
        [sample],
        net.num_stages,
        net.init_voxel_size,
        net.init_radius,
        limits,
        precompute_data=False,
    )
    points = [batch["points"]]
    lengths = [batch["lengths"]]
    for i in range(1, 4):
        p, n = grid_subsample(points[-1], lengths[-1], net.init_voxel_size * 2**i)
        points.append(p)
        lengths.append(n)

    def edges(i, j):
        result = extension().neighbors(
            points[i].numpy(),
            points[j].numpy(),
            lengths[i].tolist(),
            lengths[j].tolist(),
            net.init_radius * 2**j,
            limits[j],
            threads,
        )
        return torch.from_numpy(result).contiguous()

    # Decoder ends at level 1. nearest_upsample only reads column zero.
    up = [None] + [
        nearest(
            points[i],
            points[i + 1],
            lengths[i],
            lengths[i + 1],
            net.init_radius * 2 ** (i + 1),
        )
        for i in (1, 2)
    ]
    batch.update(
        points=points,
        lengths=lengths,
        neighbors=[edges(i, i) for i in range(4)],
        subsampling=[edges(i + 1, i) for i in range(3)],
        upsampling=up,
    )
    return batch
