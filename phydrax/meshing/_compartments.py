#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Exact categorical-image boundary preparation for native PLC filling."""

from __future__ import annotations

from dataclasses import dataclass

from .._fingerprint import canonical_fingerprint
from ..geometry._compartments import CompartmentMeshingSource, extract_compartment_lattice
from ..typing import checked
from ._plc_source import PiecewiseLinearComplex


@dataclass(frozen=True, slots=True)
class CompartmentPlcPreparation:
    """Source-lattice PLC plus its semantic facet-to-region table."""

    source_id: str
    source_revision: str
    complex: PiecewiseLinearComplex
    lattice_vertex_keys: tuple[tuple[int, int, int], ...]
    facet_interface_ids: tuple[str | None, ...]
    facet_region_ids: tuple[tuple[str | None, str], ...]
    preparation_id: str


@checked
def prepare_compartment_plc(
    source: CompartmentMeshingSource,
    /,
) -> CompartmentPlcPreparation:
    """Regenerate oriented exterior/material facets from categorical face incidence.

    Vertex identity and coordinates come from doubled source-index lattice
    keys. The image's single affine is applied to the generated domain, not
    independently rounded into the PLC vertices. Region sides come from
    categorical voxel adjacency, not extracted mesh rows or centroids.
    """
    lattice = extract_compartment_lattice(source)
    complex_ = PiecewiseLinearComplex(
        lattice.vertices,
        lattice.polygon_loops,
        lattice.polygon_facets,
        lattice.facet_regions,
        lattice.region_ids,
        segments=None,
        vertex_ids=lattice.vertex_ids,
        vertex_occurrence_paths=lattice.vertex_occurrence_paths,
        facet_ids=lattice.facet_ids,
        facet_occurrence_paths=lattice.facet_occurrence_paths,
        segment_ids=(),
        segment_occurrence_paths=(),
        region_occurrence_paths=lattice.region_occurrence_paths,
        boundary="conforming",
    )
    preparation_id = canonical_fingerprint(
        {
            "kind": "compartment-plc-preparation",
            "source": source.source_id,
            "revision": source.source_revision,
            "complex": complex_.complex_id,
            "lattice_vertices": lattice.lattice_vertex_keys,
            "facet_interfaces": lattice.facet_interface_ids,
            "facet_region_ids": lattice.facet_region_ids,
            "outer_surface": source.outer_surface.model_id,
        }
    )
    return CompartmentPlcPreparation(
        source.source_id,
        source.source_revision,
        complex_,
        lattice.lattice_vertex_keys,
        lattice.facet_interface_ids,
        lattice.facet_region_ids,
        preparation_id,
    )


__all__ = ["CompartmentPlcPreparation", "prepare_compartment_plc"]
