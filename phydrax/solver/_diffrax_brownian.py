#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Provider path protocol, imported only when executing an optional Diffrax SDE."""

from typing import final

import diffrax as dfx
from jax import Array
from jax.typing import ArrayLike

from ..stochastic._brownian_tree import (
    SpaceTimeLevyArea,
    SpaceTimeTimeLevyArea,
    VirtualBrownianTree,
)


@final
class DiffraxBrownianPath(dfx.AbstractBrownianPath):
    tree: VirtualBrownianTree
    levy_area: type[dfx.AbstractBrownianIncrement]

    @property
    def t0(self) -> Array:
        return self.tree.t0

    @property
    def t1(self) -> Array:
        return self.tree.t1

    def evaluate(
        self,
        t0: ArrayLike,
        t1: ArrayLike | None = None,
        left: bool = True,
        use_levy: bool = False,
    ) -> Array | dfx.AbstractBrownianIncrement:
        del left  # Wiener paths are continuous; support was checked at solve entry.
        inc = self.tree._evaluate_unchecked(t0, t1)
        if not use_levy:
            return inc.W
        if isinstance(inc, SpaceTimeTimeLevyArea):
            return dfx.SpaceTimeTimeLevyArea(dt=inc.dt, W=inc.W, H=inc.H, K=inc.K)
        if isinstance(inc, SpaceTimeLevyArea):
            return dfx.SpaceTimeLevyArea(dt=inc.dt, W=inc.W, H=inc.H)
        return dfx.BrownianIncrement(dt=inc.dt, W=inc.W)
