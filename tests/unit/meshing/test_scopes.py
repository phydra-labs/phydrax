from typing import Any

import numpy as np
import pytest

import phydrax as phx


def _scope(ids: Any, *, revision: Any = "r1") -> Any:
    return phx.meshing.MeshingScope(
        "mesh",
        revision,
        phx.meshing.MeshingEntityKind.MESH,
        2,
        "faces",
        np.asarray(ids, dtype=np.int64),
    )


def test_meshing_scope_set_operations_and_binding_validation() -> None:
    first = _scope([1, 2, 3])
    second = _scope([3, 4])

    np.testing.assert_array_equal(first.union(second).entity_ids, [1, 2, 3, 4])
    np.testing.assert_array_equal(first.intersection(second).entity_ids, [3])
    np.testing.assert_array_equal(first.difference(second).entity_ids, [1, 2])
    with pytest.raises(ValueError, match="one exact binding"):
        first.union(_scope([5], revision="r2"))
    with pytest.raises(ValueError, match="empty"):
        first.difference(first)


def test_meshing_scope_from_selection_canonicalizes_active_ids_and_rejects_empty() -> (
    None
):
    entities = phx.discretization.EntitySet(
        "faces",
        2,
        np.asarray((90, -1, 12, 47), dtype=np.int64),
        active_mask=np.asarray((True, False, True, True)),
    )
    selection = phx.discretization.EntitySelection(
        entities, np.asarray((True, False, True, False))
    )

    scope = phx.meshing.MeshingScope.from_selection("mesh", "r1", entities, selection)
    expected = phx.meshing.MeshingScope(
        "mesh",
        "r1",
        phx.meshing.MeshingEntityKind.MESH,
        2,
        entities.entity_set_id,
        np.asarray((12, 90), dtype=np.int64),
    )

    np.testing.assert_array_equal(scope.entity_ids, (12, 90))
    assert scope.scope_id == expected.scope_id
    with pytest.raises(ValueError, match="at least one entity"):
        phx.meshing.MeshingScope.from_selection(
            "mesh", "r1", entities, selection.difference(selection)
        )


def test_meshing_scope_from_selection_rejects_foreign_entity_set() -> None:
    entities = phx.discretization.EntitySet(
        "faces", 2, np.asarray((10, 20), dtype=np.int64)
    )
    foreign = phx.discretization.EntitySet(
        "faces", 2, np.asarray((30, 40), dtype=np.int64)
    )
    selection = phx.discretization.EntitySelection(foreign, np.asarray((True, False)))

    with pytest.raises(ValueError, match="supplied entity set"):
        phx.meshing.MeshingScope.from_selection("mesh", "r1", entities, selection)


@pytest.mark.parametrize(
    ("mask", "active_mask"),
    (
        ((True,), (True,)),
        ((True, False), (True, False)),
    ),
    ids=("capacity-mismatch", "active-mask-mismatch"),
)
def test_meshing_scope_from_selection_rejects_capacity_and_active_mask_mismatch(
    mask: tuple[bool, ...], active_mask: tuple[bool, ...]
) -> None:
    entities = phx.discretization.EntitySet(
        "faces", 2, np.asarray((10, 20), dtype=np.int64)
    )
    selection = phx.discretization.EntitySelection(
        entities.entity_set_id, np.asarray(mask), active_mask=np.asarray(active_mask)
    )

    with pytest.raises(ValueError, match="capacity and active mask"):
        phx.meshing.MeshingScope.from_selection("mesh", "r1", entities, selection)


def test_mesh_zones_require_disjoint_scopes_while_labels_may_overlap() -> None:
    first = _scope([1, 2])
    second = _scope([2, 3])
    zones = (
        phx.meshing.MeshZone("wall", phx.meshing.MeshZoneRole.BOUNDARY, first),
        phx.meshing.MeshZone("inlet", phx.meshing.MeshZoneRole.BOUNDARY, second),
    )
    with pytest.raises(ValueError, match="disjoint"):
        phx.meshing.validate_mesh_zones(zones)

    labels = (
        phx.meshing.MeshLabel("hot", first),
        phx.meshing.MeshLabel("observed", second),
    )
    assert phx.meshing.validate_mesh_labels(labels) == labels


def test_mesh_zone_and_patch_identity_and_region_role_validation() -> None:
    scope = _scope([1, 2])
    zone = phx.meshing.MeshZone(
        "fluid",
        phx.meshing.MeshZoneRole.REGION,
        scope,
        material_id="water",
        region_role=phx.meshing.RegionRole.FLUID,
    )
    changed = phx.meshing.MeshZone(
        "fluid",
        phx.meshing.MeshZoneRole.REGION,
        scope,
        material_id="oil",
        region_role=phx.meshing.RegionRole.FLUID,
    )
    patch = phx.meshing.MeshPatch(
        "interface",
        scope,
        adjacent_zone_ids=("zone-b", "zone-a"),
    )
    canonical = phx.meshing.MeshPatch(
        "interface",
        scope,
        adjacent_zone_ids=("zone-a", "zone-b"),
    )

    assert zone.zone_id != changed.zone_id
    assert patch.adjacent_zone_ids == ("zone-a", "zone-b")
    assert patch.patch_id == canonical.patch_id
    with pytest.raises(ValueError, match="supplied together"):
        phx.meshing.MeshZone(
            "invalid",
            phx.meshing.MeshZoneRole.REGION,
            scope,
            material_id="water",
        )
    with pytest.raises(ValueError, match="only for REGION"):
        phx.meshing.MeshZone(
            "invalid",
            phx.meshing.MeshZoneRole.MATERIAL,
            scope,
            material_id="water",
            region_role=phx.meshing.RegionRole.FLUID,
        )
