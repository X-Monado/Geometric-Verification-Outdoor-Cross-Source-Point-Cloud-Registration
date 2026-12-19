from functools import lru_cache
from pathlib import Path

import geotransformer
from torch.utils.cpp_extension import load


@lru_cache(maxsize=1)
def extension():
    return load(
        name="crossreg_neighbors",
        sources=[str(Path(__file__).with_name("crossreg_neighbors.cpp"))],
        extra_include_paths=[str(Path(geotransformer.__file__).parent / "extensions")],
        extra_cflags=["-O3", "-fopenmp"],
        extra_ldflags=["-fopenmp"],
        with_cuda=False,
    )
