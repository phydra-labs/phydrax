#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import numpy as np
import pytest

import phydrax as phx


_EMBEDDING = phx.geometry.PlanarEmbedding(
    (0.0, 0.0, 0.0),
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)
_COORDINATES = phx.SpatialCoordinateContract(phx.units.MILLIMETER)


def _rectangle(x0: Any, x1: Any, *, feature_id: Any) -> Any:
    return phx.geometry.PlanarMeshRegion(
        np.asarray(((x0, 0.0), (x1, 0.0), (x1, 1.0), (x0, 1.0))),
        ((0, 1, 2, 3),),
        feature_id=feature_id,
    )


def _partition(widths: Any = (1.0, 1.0)) -> Any:
    cursor = 0.0
    operands = []
    names = []
    for index, width in enumerate(widths):
        name = f"region-{index}"
        names.append(name)
        operands.append(
            phx.geometry.PlanarPartitionOperand(
                name,
                _rectangle(cursor, cursor + width, feature_id=name),
                phx.geometry.BRepPartitionRole.REGION,
            )
        )
        cursor += width
    return phx.geometry.partition_planar(
        phx.geometry.PlanarPartitionPlan(
            _COORDINATES,
            _EMBEDDING,
            tuple(operands),
            phx.geometry.BRepPartitionPolicy(tuple(names)),
        )
    )


def _interface(partition: Any, first: Any, second: Any) -> Any:
    adjacent = tuple(sorted((first, second)))
    return next(
        patch
        for patch in partition.patches
        if tuple(sorted(patch.adjacent_region_ids)) == adjacent
    )


def test_planar_band_partition_retains_regions_and_exact_named_fronts() -> None:
    source = _partition()
    interface = _interface(source, "region-0", "region-1")

    schedule = phx.meshing.LayerSchedule((0.05, 0.1))
    plan = phx.meshing.PlanarBandPlan(
        source,
        _EMBEDDING,
        (
            phx.meshing.PlanarBandControl(
                interface.name,
                {"region-0": schedule, "region-1": schedule},
                0.2,
            ),
        ),
    )

    result = phx.meshing.prepare_planar_bands(plan)

    assert {region.name for region in result.partition.regions} == {
        "region-0",
        "region-1",
    }
    assert len(result.layer_partitions) == 4
    assert result.partition.model.topology.num_faces == (
        source.model.topology.num_faces + 4
    )
    assert all(
        result.partition.patch(layer.front_patch_name).entity_ids
        for layer in result.layer_partitions
    )
    coverage = result.partition.association_graph.transaction.coverage
    assert coverage.source_exhaustive and coverage.target_exhaustive


def test_planar_band_rejects_insufficient_clearance() -> None:
    source = _partition()
    interface = _interface(source, "region-0", "region-1")
    plan = phx.meshing.PlanarBandPlan(
        source,
        _EMBEDDING,
        (
            phx.meshing.PlanarBandControl(
                interface.name,
                {
                    "region-0": phx.meshing.LayerSchedule((1.1,)),
                    "region-1": phx.meshing.LayerSchedule((0.1,)),
                },
                0.2,
            ),
        ),
    )

    with pytest.raises(ValueError, match="clearance"):
        phx.meshing.prepare_planar_bands(plan)


def test_planar_band_rejects_colliding_straight_strips() -> None:
    source = _partition(widths=(1.0, 0.5, 1.0))
    left = _interface(source, "region-0", "region-1")
    right = _interface(source, "region-1", "region-2")
    controls = (
        phx.meshing.PlanarBandControl(
            left.name,
            {
                "region-0": phx.meshing.LayerSchedule((0.1,)),
                "region-1": phx.meshing.LayerSchedule((0.3,)),
            },
            0.2,
        ),
        phx.meshing.PlanarBandControl(
            right.name,
            {
                "region-1": phx.meshing.LayerSchedule((0.3,)),
                "region-2": phx.meshing.LayerSchedule((0.1,)),
            },
            0.2,
        ),
    )

    with pytest.raises(ValueError, match="collide"):
        phx.meshing.prepare_planar_bands(
            phx.meshing.PlanarBandPlan(source, _EMBEDDING, controls)
        )
