#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

import phydrax as phx
from phydrax.enforcement._ansatz import _enforcement_weight_fn
from tests._support.mesh_primitives import box_mesh


def test_enforcement_weight_fn_mesh_normals_jittable() -> None:
    vertices, faces = box_mesh((1.0, 1.0, 1.0))
    geom = phx.domain.GeometryDomain(
        phx.geometry.mesh_region_from_source((vertices, faces)).compile()
    )

    def where(point: Any) -> Any:
        return point[0] > 0.0

    w_fn = _enforcement_weight_fn(
        geom,
        where,
        num_reference=2_000,
        sampler="uniform",
        key=jr.key(0),
    )

    points = jnp.array(
        [
            [0.6, 0.0, 0.0],
            [-0.6, 0.0, 0.0],
            [0.0, 0.6, 0.0],
            [0.0, 0.0, -0.6],
            [0.2, 0.3, 0.4],
        ],
        dtype="float64",
    )
    # ty: ignore[invalid-argument-type]
    values = jax.jit(jax.vmap(w_fn))(points)
    assert values.shape == (points.shape[0],)
    assert np.all(np.isfinite(np.asarray(values)))
