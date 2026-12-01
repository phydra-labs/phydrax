#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import hashlib
import struct
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax._publication import PublicationReceipt
from phydrax.discretization import (
    SparseBlockTopologyPlan,
    TensorGridPlan,
    UniformCellAxisSpec,
)
from phydrax.discretization.spatial import (
    MortonAddressPlan,
    SparseVoxelField,
    SparseVoxelGridPlan,
)
from phydrax.discretization.spatial._halo_sparse_blocks import (
    HaloSparseBlockTopologyPlan,
    HaloSparseBlockTopologyState,
)
from phydrax.discretization.spatial._sdf_subgrid import (
    build_quantized_subgrid_sdf,
    QuantizedSubgridSDFPlan,
)
from phydrax.geometry import Sphere
from phydrax.interchange._nanovdb import (
    decode_nanovdb_header,
    encode_nanovdb_bytes,
    NANOVDB_ALIGNMENT,
    NANOVDB_CODEC_NONE,
    NANOVDB_FILE_HEADER_SIZE,
    NANOVDB_FILE_METADATA_SIZE,
    NANOVDB_GRID_DATA_SIZE,
    NANOVDB_MAGIC_NUMBER,
    NANOVDB_VERSION_MAJOR,
    NANOVDB_VERSION_MINOR,
    NANOVDB_VERSION_PATCH,
    NanoVDBExportPolicy,
    NanoVDBGridSpec,
    sample_nanovdb_voxel,
    write_nanovdb_file,
)


def _make_halo_state_with_two_populated_blocks() -> tuple[
    HaloSparseBlockTopologyState, Array
]:
    grid_plan = TensorGridPlan(
        (
            UniformCellAxisSpec(32, periodic=False),
            UniformCellAxisSpec(32, periodic=False),
            UniformCellAxisSpec(32, periodic=False),
        ),
        axis_names=("x", "y", "z"),
    )
    index_space = grid_plan.prepare_index_space(
        jnp.asarray([[0.0, 0.0, 0.0], [3.2, 3.2, 3.2]], dtype=jnp.float64)
    )
    topo_plan = SparseBlockTopologyPlan(
        index_space, (8, 8, 8), 4, layout=index_space.primary_entity_layout
    )
    halo_plan = HaloSparseBlockTopologyPlan(topo_plan, halo_width=1)
    state = halo_plan.build_from_block_coordinates(
        jnp.asarray([[0, 0, 0], [1, 0, 0], [2, 1, 0], [3, 3, 3]], dtype=jnp.int32)
    )
    values = halo_plan.allocate_interior(dtype=jnp.float32)
    # Populate only block 0 and block 2; blocks 1 and 3 remain background (0.0)
    values = values.at[0, 1, 2, 3].set(jnp.asarray(1.25, dtype=jnp.float32))
    values = values.at[0, 7, 7, 7].set(jnp.asarray(2.5, dtype=jnp.float32))
    values = values.at[2, 0, 0, 0].set(jnp.asarray(-3.75, dtype=jnp.float32))
    return state, values


def test_nanovdb_encode_decode_halo_blocks_leaf_pruning_and_crc() -> None:
    state, values = _make_halo_state_with_two_populated_blocks()

    pruned_policy = NanoVDBExportPolicy(
        grid_type="float32", grid_class="fog-volume", prune_leaves=True
    )
    unpruned_policy = NanoVDBExportPolicy(
        grid_type="float32", grid_class="fog-volume", prune_leaves=False
    )
    pruned_bytes = encode_nanovdb_bytes(
        state, policy=pruned_policy, name="smoke", values=values
    )
    unpruned_bytes = encode_nanovdb_bytes(
        state, policy=unpruned_policy, name="smoke", values=values
    )
    info_pruned = decode_nanovdb_header(pruned_bytes)
    info_unpruned = decode_nanovdb_header(unpruned_bytes)

    assert info_pruned.magic == NANOVDB_MAGIC_NUMBER
    assert info_pruned.version == (
        NANOVDB_VERSION_MAJOR,
        NANOVDB_VERSION_MINOR,
        NANOVDB_VERSION_PATCH,
    )
    assert info_pruned.codec == NANOVDB_CODEC_NONE
    assert info_pruned.grid_name == "smoke"
    assert info_pruned.grid_type == "float32"
    assert info_pruned.grid_class == "fog-volume"
    assert info_pruned.grid_size % NANOVDB_ALIGNMENT == 0
    assert info_pruned.checksum_valid
    assert info_pruned.voxel_count == 3
    assert info_pruned.leaf_count == 2
    assert info_unpruned.leaf_count == 4
    assert len(pruned_bytes) < len(unpruned_bytes)
    assert info_pruned.voxel_size == pytest.approx((0.1, 0.1, 0.1))

    # Binary 5-4-3 tree traversal verifies exact values at active & background voxels
    act0, val0 = sample_nanovdb_voxel(pruned_bytes, (1, 2, 3))
    act1, val1 = sample_nanovdb_voxel(pruned_bytes, (7, 7, 7))
    act2, val2 = sample_nanovdb_voxel(pruned_bytes, (16, 8, 0))
    act_bg, val_bg = sample_nanovdb_voxel(pruned_bytes, (25, 25, 25))
    assert act0 and val0 == pytest.approx(1.25)
    assert act1 and val1 == pytest.approx(2.5)
    assert act2 and val2 == pytest.approx(-3.75)
    assert (not act_bg) and val_bg == pytest.approx(0.0)

    # Corrupting one byte inside leaf payload trips CRC32 checksum check
    corrupted = bytearray(pruned_bytes)
    corrupted[-16] ^= 0xFF
    corrupted_info = decode_nanovdb_header(bytes(corrupted))
    assert not corrupted_info.checksum_valid


def test_nanovdb_float64_and_vec3f_grid_types() -> None:
    coords = np.array([[0, 0, 0], [10, 20, 30]], dtype=np.int32)
    f64_vals = np.array([1.234567890123456, -9.876543210987654], dtype=np.float64)
    f64_spec = NanoVDBGridSpec(
        "pressure",
        coords,
        f64_vals,
        grid_type="float64",
        grid_class="voxel-volume",
        voxel_size=(0.2, 0.2, 0.2),
        origin=(1.0, 2.0, 3.0),
    )
    f64_bytes = encode_nanovdb_bytes(
        f64_spec, policy=NanoVDBExportPolicy(grid_type="float64", prune_leaves=True)
    )
    f64_info = decode_nanovdb_header(f64_bytes)
    assert f64_info.grid_type == "float64"
    assert f64_info.checksum_valid
    active, value = sample_nanovdb_voxel(f64_bytes, (10, 20, 30))
    assert active and value == pytest.approx(-9.876543210987654, rel=0.0, abs=1.0e-15)

    vec_vals = np.array([[1.0, -2.0, 3.5], [0.25, 0.5, -0.75]], dtype=np.float32)
    vec_spec = NanoVDBGridSpec(
        "velocity",
        coords,
        vec_vals,
        grid_type="vec3f",
        grid_class="staggered",
        voxel_size=(0.1, 0.1, 0.1),
    )
    vec_bytes = encode_nanovdb_bytes(
        vec_spec, policy=NanoVDBExportPolicy(grid_type="vec3f", grid_class="staggered")
    )
    vec_info = decode_nanovdb_header(vec_bytes)
    assert vec_info.grid_type == "vec3f"
    assert vec_info.grid_class == "staggered"
    assert vec_info.checksum_valid
    v_act, v_val = sample_nanovdb_voxel(vec_bytes, (10, 20, 30))
    assert v_act and v_val == pytest.approx((0.25, 0.5, -0.75))


def test_nanovdb_from_sparse_voxel_field_and_quantized_subgrid_sdf() -> None:
    # 1) SparseVoxelField export
    address = MortonAddressPlan((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), maximum_depth=4)
    grid_plan = SparseVoxelGridPlan(address, brick_size=4, brick_capacity=4)
    active_ijk = np.array([[0, 0, 0], [1, 2, 3], [12, 13, 14]], dtype=np.int64)
    prepared_grid = grid_plan.prepare(active_ijk)
    values = jnp.zeros(
        (prepared_grid.brick_capacity, prepared_grid.voxels_per_brick), dtype=jnp.float32
    )
    lookup = prepared_grid.lookup_integer(jnp.asarray(active_ijk, dtype=jnp.int64))
    values = values.at[lookup.brick_slots, lookup.local_slots].set(
        jnp.asarray([0.5, 1.5, 2.5], dtype=jnp.float32)
    )
    voxel_field = SparseVoxelField(
        prepared_grid, values, background_mode="constant", background_value=0.0
    )
    svf_bytes = encode_nanovdb_bytes(voxel_field, name="svf_density")
    svf_info = decode_nanovdb_header(svf_bytes)
    assert svf_info.checksum_valid
    assert svf_info.voxel_count == 3
    assert sample_nanovdb_voxel(svf_bytes, (12, 13, 14)) == (True, pytest.approx(2.5))

    # 2) Real PreparedQuantizedSubgridSDF export (uint16 quantized sphere SDF)
    sphere = Sphere(center=(0.0, 0.0, 0.0), radius=0.45).compile()
    sdf_plan = QuantizedSubgridSDFPlan(
        coarse_dims=(4, 4, 4),
        subgrid_size=4,
        narrow_band_thickness=0.3,
        quantization="uint16",
        lower_bound=(-0.8, -0.8, -0.8),
        upper_bound=(0.8, 0.8, 0.8),
    )
    q_sdf = build_quantized_subgrid_sdf(sphere, sdf_plan)
    q_bytes = encode_nanovdb_bytes(
        q_sdf,
        policy=NanoVDBExportPolicy(grid_type="float32", grid_class="level-set"),
        name="subgrid_sdf",
    )
    q_info = decode_nanovdb_header(q_bytes)
    assert q_info.checksum_valid
    assert q_info.grid_class == "level-set"
    assert q_info.voxel_count > 0
    assert q_info.origin == pytest.approx((-0.8, -0.8, -0.8), abs=1.0e-5)
    assert q_info.voxel_size == pytest.approx((0.1, 0.1, 0.1), abs=1.0e-5)
    # Sample an active narrow-band voxel near the sphere surface (x=0.5, y=0.0, z=0.0 -> ijk=(13, 8, 8))
    act_s, val_s = sample_nanovdb_voxel(q_bytes, (13, 8, 8))
    assert act_s
    assert val_s == pytest.approx(0.5 - 0.45, abs=0.01)
    # Far outside narrow band returns background_value == narrow_band (0.3)
    assert sample_nanovdb_voxel(q_bytes, (40, 40, 40)) == (
        False,
        pytest.approx(0.3, abs=1.0e-5),
    )


def test_nanovdb_write_file_atomic_publication_and_empty_grid(tmp_path: Path) -> None:
    state, values = _make_halo_state_with_two_populated_blocks()
    dest = tmp_path / "plume.nvdb"
    receipt = write_nanovdb_file(
        dest,
        state,
        policy=NanoVDBExportPolicy(publication_mode="exclusive"),
        name="density",
        values=values,
    )
    assert isinstance(receipt, PublicationReceipt)
    assert dest.is_file()
    raw = dest.read_bytes()
    assert receipt.size_bytes == len(raw)
    assert receipt.content_sha256 == hashlib.sha256(raw).hexdigest()
    assert not receipt.replaced_existing
    assert decode_nanovdb_header(raw).checksum_valid

    # Exclusive mode refuses overwrite
    with pytest.raises(FileExistsError):
        write_nanovdb_file(
            dest,
            state,
            policy=NanoVDBExportPolicy(publication_mode="exclusive"),
            name="density",
            values=values,
        )

    # Atomic replace succeeds cleanly
    receipt2 = write_nanovdb_file(
        dest,
        state,
        policy=NanoVDBExportPolicy(publication_mode="atomic_replace"),
        name="density",
        values=values,
    )
    assert receipt2.replaced_existing

    # All-background pruned grid produces a valid 0-voxel NanoVDB file
    empty_values = jnp.zeros_like(values)
    empty_dest = tmp_path / "empty.nvdb"
    empty_receipt = write_nanovdb_file(
        empty_dest, state, name="empty", values=empty_values
    )
    empty_info = decode_nanovdb_header(empty_dest.read_bytes())
    assert empty_receipt.size_bytes > 0
    assert empty_info.voxel_count == 0
    assert empty_info.leaf_count == 0
    assert empty_info.checksum_valid
    assert sample_nanovdb_voxel(empty_dest.read_bytes(), (0, 0, 0)) == (False, 0.0)


def test_nanovdb_rejects_duplicate_active_coordinates() -> None:
    dup_coords = np.array([[1, 2, 3], [4, 5, 6], [1, 2, 3]], dtype=np.int32)
    vals = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    with pytest.raises(ValueError, match="duplicate"):
        NanoVDBGridSpec("dup_grid", dup_coords, vals)


def test_nanovdb_decoder_and_sampler_reject_corrupt_and_truncated_buffers() -> None:
    spec = NanoVDBGridSpec(
        "density",
        np.array([[1, 2, 3], [10, 20, 30]], dtype=np.int32),
        np.array([1.5, -2.5], dtype=np.float32),
    )
    valid_bytes = encode_nanovdb_bytes(spec)
    info = decode_nanovdb_header(valid_bytes)
    grid_off = info.grid_buffer_offset
    tree_off = grid_off + NANOVDB_GRID_DATA_SIZE

    # 1) Truncated file prefix & truncated grid payload
    with pytest.raises(ValueError):
        decode_nanovdb_header(valid_bytes[:32])
    with pytest.raises(ValueError):
        decode_nanovdb_header(valid_bytes[:-32])

    # 2) Declared grid_size smaller than GridData + TreeData
    bad_grid_size = bytearray(valid_bytes)
    struct.pack_into("<Q", bad_grid_size, NANOVDB_FILE_HEADER_SIZE, 64)
    with pytest.raises(ValueError):
        decode_nanovdb_header(bytes(bad_grid_size))

    # 3) Corrupt RootData offset past end of grid buffer
    bad_root_rel = bytearray(valid_bytes)
    struct.pack_into("<Q", bad_root_rel, tree_off + 24, info.grid_size + 1024)
    with pytest.raises(ValueError):
        decode_nanovdb_header(bytes(bad_root_rel))

    # 4) Corrupt LeafData offset before TreeData end / past grid_size
    bad_leaf_rel = bytearray(valid_bytes)
    struct.pack_into("<Q", bad_leaf_rel, tree_off + 0, 0)
    with pytest.raises(ValueError):
        decode_nanovdb_header(bytes(bad_leaf_rel))
    bad_leaf_hi = bytearray(valid_bytes)
    struct.pack_into("<Q", bad_leaf_hi, tree_off + 0, info.grid_size + 64)
    with pytest.raises(ValueError):
        decode_nanovdb_header(bytes(bad_leaf_hi))

    # 5) Inflated root tile count overflowing buffer
    bad_tiles = bytearray(valid_bytes)
    root_rel = struct.unpack_from("<Q", valid_bytes, tree_off + 24)[0]
    struct.pack_into("<I", bad_tiles, tree_off + root_rel + 24, 1_000_000)
    with pytest.raises(ValueError):
        decode_nanovdb_header(bytes(bad_tiles))

    # 6) Corrupt root tile child offset pointing past grid end during voxel sampling
    bad_child = bytearray(valid_bytes)
    struct.pack_into("<q", bad_child, tree_off + root_rel + 64 + 8, info.grid_size * 4)
    with pytest.raises(ValueError):
        sample_nanovdb_voxel(bytes(bad_child), (1, 2, 3))

    # 7) Corrupt lower child offset inside UpperInternalNode during voxel sampling
    bad_lower = bytearray(valid_bytes)
    upper_rel = struct.unpack_from("<Q", valid_bytes, tree_off + 16)[0]
    upper_abs = tree_off + upper_rel
    # Voxel (1, 2, 3) maps to upper slot 0
    u_table_off = upper_abs + 32 + 2 * (32**3 // 8) + 32
    struct.pack_into("<q", bad_lower, u_table_off, info.grid_size * 4)
    with pytest.raises(ValueError):
        sample_nanovdb_voxel(bytes(bad_lower), (1, 2, 3))

    # 8) Corrupt leaf child offset inside LowerInternalNode during voxel sampling
    bad_leaf_ptr = bytearray(valid_bytes)
    lower_rel = struct.unpack_from("<Q", valid_bytes, tree_off + 8)[0]
    lower_abs = tree_off + lower_rel
    lo_table_off = lower_abs + 32 + 2 * (16**3 // 8) + 32
    struct.pack_into("<q", bad_leaf_ptr, lo_table_off, -16)
    with pytest.raises(ValueError):
        sample_nanovdb_voxel(bytes(bad_leaf_ptr), (1, 2, 3))

    # Ensure NANOVDB_FILE_METADATA_SIZE prefix check stays accurate
    with pytest.raises(ValueError):
        decode_nanovdb_header(
            valid_bytes[: NANOVDB_FILE_HEADER_SIZE + NANOVDB_FILE_METADATA_SIZE - 1]
        )


def test_nanovdb_full_int32_coordinates_beyond_2_pow_30() -> None:
    # Coordinates strictly beyond +-2**30 including full int32 extrema
    c0 = (1_500_000_000, -1_500_000_000, 2_147_483_647)
    c1 = (-2_147_483_648, 1_200_000_000, -1_200_000_000)
    coords = np.array([c0, c1], dtype=np.int32)
    vals = np.array([4.25, -7.75], dtype=np.float32)
    spec = NanoVDBGridSpec("extreme_coords", coords, vals)
    buf = encode_nanovdb_bytes(spec)
    info = decode_nanovdb_header(buf)

    assert info.checksum_valid
    assert info.voxel_count == 2
    assert info.index_bbox_min == (-2_147_483_648, -1_500_000_000, -1_200_000_000)
    assert info.index_bbox_max == (1_500_000_000, 1_200_000_000, 2_147_483_647)

    # Verify binary tree sampling recovers both extreme voxels exactly
    assert sample_nanovdb_voxel(buf, c0) == (True, pytest.approx(4.25))
    assert sample_nanovdb_voxel(buf, c1) == (True, pytest.approx(-7.75))

    # Verify UpperInternalNode and LowerInternalNode bboxes in the binary payload are NOT clamped to +-2**30
    tree_off = info.grid_buffer_offset + NANOVDB_GRID_DATA_SIZE
    lower_rel, upper_rel = struct.unpack_from("<QQ", buf, tree_off + 8)
    upper_bbox = struct.unpack_from("<6i", buf, tree_off + upper_rel)
    lower_bbox = struct.unpack_from("<6i", buf, tree_off + lower_rel)
    assert max(abs(v) for v in upper_bbox) > 2**30
    assert max(abs(v) for v in lower_bbox) > 2**30
