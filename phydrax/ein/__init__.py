#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Einstein-style contractions and static JAX axis transformations."""

from ._contract import contract, contract_path_shapes, get_symbol
from ._transform import rearrange, reduce, repeat


__all__ = [
    "contract",
    "contract_path_shapes",
    "get_symbol",
    "rearrange",
    "reduce",
    "repeat",
]
