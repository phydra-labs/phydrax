from __future__ import annotations

from importlib import import_module

import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax.geometry.brep import brep_box
from phydrax.meshing import NativeMeshingProvider


def test_native_brep_volume_is_usable_by_finite_elements() -> None:
    model = brep_box(
        (0.0, 0.0, 0.0),
        (2.0, 1.0, 1.0),
        coordinate_contract=phx.SpatialCoordinateContract.si(),
    )
    boundary = phx.meshing.MeshingScope.whole(model, 2)
    specification = phx.meshing.VolumeMeshingSpec(
        phx.meshing.CellMeshingTarget(
            3, 3, phx.meshing.CellFamilyPolicy(required=("tetrahedron",))
        ),
        boundary,
        phx.meshing.VolumeFillStrategy.SIMPLEX,
        size_controls=(phx.meshing.UniformSizeControl(boundary, 0.35),),
        maximum_deviation=0.02,
    )
    provider = NativeMeshingProvider()
    result = provider.plan(model, specification).execute(prove=True)
    assert result.provider.provider_id == provider.info().provider_id
    assert result.audit.passed and result.compliance.passed
    assert result.certification is not None and result.certification.passed
    assert result.region_boundary_evidence
    assert any(
        association.source_id == model.source_id
        and association.source_revision == model.source_revision
        for association in result.associations
    )

    field = phx.discretization.FiniteElementFieldSpec(
        "u", phx.discretization.lagrange_element("tetrahedron", 1)
    )
    space = phx.discretization.FiniteElementPlan(
        result.mesh, field, coordinate_spec=result.geometry
    ).prepare()
    mass, stiffness = space.assemble_field_operators("u", space.default_runtime)
    constant = jnp.ones(space.dof_maps[0].dof_coordinates.shape[0], dtype=jnp.float64)
    np.testing.assert_allclose(jnp.vdot(constant, mass.mv(constant)), 2.0, rtol=1e-10)
    np.testing.assert_allclose(stiffness.mv(constant), 0.0, atol=1e-10)


@pytest.mark.parametrize(
    ("module_name", "retired"),
    (
        (
            "phydrax.interchange",
            (
                "import_occt_shape",
                "persist_occt_shape",
                "prepare_occt_projection",
                "PreparedOcctProjection",
                "read_occt_shape",
            ),
        ),
        (
            "phydrax.meshing",
            (
                "AbstractMeshingSession",
                "BackgroundMetricControl",
                "FTetWildProvider",
                "GmshProvider",
                "ManifoldProvider",
                "MeshingSourceDescriptor",
                "MmgProvider",
                "OmegaHProvider",
                "OpenVDBProvider",
                "PoissonProvider",
                "ProviderSupportReport",
                "SurfaceReconstructionControl",
                "SurfaceRemeshingSpec",
                "TiogaProvider",
                "VoroCrustProvider",
            ),
        ),
        (
            "phydrax.meshing.providers",
            (
                "FTetWildProvider",
                "GmshProvider",
                "ManifoldProvider",
                "MmgProvider",
                "OmegaHProvider",
                "OpenVDBProvider",
                "PoissonProvider",
                "TiogaProvider",
                "VoroCrustProvider",
                "native_provider_source_path",
            ),
        ),
    ),
)
def test_retired_cad_and_meshing_providers_are_not_exported(
    module_name: str,
    retired: tuple[str, ...],
) -> None:
    module = import_module(module_name)
    advertised = set(dir(module)) | set(module.__all__)
    assert not advertised.intersection(retired)
    for name in retired:
        with pytest.raises(AttributeError, match=name):
            getattr(module, name)
