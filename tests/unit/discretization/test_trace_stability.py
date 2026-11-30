#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Certified trace-inverse constants from local flux/energy pencils.

The reference pencil is a 1-D linear element on ``[0, h]`` with diffusivity
``kappa`` and its flux at ``x = h``: ``q(v) = kappa (v_1 - v_0) / h`` and
``a(v, v) = kappa (v_1 - v_0)^2 / h``, so the sharp constant is ``kappa / h``
independently of the deflation scale.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from jax.typing import ArrayLike

from phydrax._fingerprint import array_tree_fingerprint, canonical_fingerprint
from phydrax.discretization import certify_trace_inverse, TraceInverseEvidence
from phydrax.discretization._trace_stability import rigid_body_moment_rows


def _interval(kappa: float, h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    flux = kappa * np.asarray([[[-1.0 / h, 1.0 / h]]])
    energy = kappa / h * np.asarray([[[1.0, -1.0], [-1.0, 1.0]]])
    moments = np.asarray([[0.5 * h, 0.5 * h]])
    return flux, energy, moments


def _certify(
    flux: ArrayLike,
    energy: ArrayLike,
    moments: ArrayLike | None,
    valid: ArrayLike,
    *,
    facets: np.ndarray | None = None,
) -> TraceInverseEvidence:
    count = np.asarray(flux).shape[0]
    facet_ids = np.arange(count, dtype=np.int32) if facets is None else facets
    return certify_trace_inverse(
        flux,
        energy,
        moments,
        valid,
        owner_id="interval-owner",
        flux_action_id="interval-flux",
        facets=facet_ids,
        side_cells=np.zeros((count,), dtype=np.int32),
        facet_rule_id="point",
        facet_exact_degree=2,
    )


def _orthogonal_complement_reference(
    gram: np.ndarray, energy: np.ndarray, kernel_dim: int
) -> float:
    """Independent NumPy reference for max_{v perp ker(A)} (v^T B v)/(v^T A v)."""
    evals, evecs = np.linalg.eigh(energy)
    active_vecs = evecs[:, kernel_dim:]
    active_vals = evals[kernel_dim:]
    inv_sqrt = active_vecs / np.sqrt(active_vals)[None, :]
    reduced = inv_sqrt.T @ gram @ inv_sqrt
    return float(np.max(np.linalg.eigvalsh(0.5 * (reduced + reduced.T))))


def _p1_elasticity_2d(
    vertices: np.ndarray, lam: float, mu: float
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble exact 2D P1 elasticity stiffness (6, 6) and edge-01 traction rows (2, 6)."""
    x0, x1, x2 = vertices
    edges = np.stack((x1 - x0, x2 - x0), axis=0)
    area = 0.5 * abs(float(np.linalg.det(edges)))
    # Shape gradients: solve edges @ grad_phi = [[-1, 1, 0], [-1, 0, 1]]
    rhs = np.asarray(((-1.0, 1.0, 0.0), (-1.0, 0.0, 1.0)), dtype=np.float64)
    grads = np.linalg.solve(edges, rhs)  # (2, 3) -> [d/dx, d/dy] for nodes 0, 1, 2
    b_mat = np.zeros((3, 6), dtype=np.float64)
    for node in range(3):
        gx, gy = grads[0, node], grads[1, node]
        b_mat[0, 2 * node] = gx
        b_mat[1, 2 * node + 1] = gy
        b_mat[2, 2 * node] = gy
        b_mat[2, 2 * node + 1] = gx
    c_mat = np.asarray(
        (
            (lam + 2.0 * mu, lam, 0.0),
            (lam, lam + 2.0 * mu, 0.0),
            (0.0, 0.0, mu),
        ),
        dtype=np.float64,
    )
    stiffness = area * (b_mat.T @ c_mat @ b_mat)
    # Outward unit normal on edge (x0 -> x1)
    edge_vec = x1 - x0
    edge_len = float(np.linalg.norm(edge_vec))
    normal = np.asarray((edge_vec[1], -edge_vec[0]), dtype=np.float64) / edge_len
    if float(np.dot(normal, x2 - x0)) > 0.0:
        normal = -normal
    # Traction sigma(u) n = [sigma_xx n_x + sigma_xy n_y, sigma_xy n_x + sigma_yy n_y]
    n_mat = np.asarray(
        ((normal[0], 0.0, normal[1]), (0.0, normal[1], normal[0])), dtype=np.float64
    )
    # Constant traction over edge of length L -> flux rows scaled by sqrt(L)
    flux_rows = np.sqrt(edge_len) * (n_mat @ c_mat @ b_mat)  # (2, 6)
    return stiffness, flux_rows


def _p1_elasticity_3d(
    vertices: np.ndarray, lam: float, mu: float
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble exact 3D P1 elasticity stiffness (12, 12) and face-012 traction rows (3, 12)."""
    x0, x1, x2, x3 = vertices
    edges = np.stack((x1 - x0, x2 - x0, x3 - x0), axis=0)
    volume = abs(float(np.linalg.det(edges))) / 6.0
    rhs = np.asarray(
        (
            (-1.0, 1.0, 0.0, 0.0),
            (-1.0, 0.0, 1.0, 0.0),
            (-1.0, 0.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )
    grads = np.linalg.solve(edges, rhs)  # (3, 4)
    # Voigt strain: [exx, eyy, ezz, 2*eyz, 2*exz, 2*exy]
    b_mat = np.zeros((6, 12), dtype=np.float64)
    for node in range(4):
        gx, gy, gz = grads[0, node], grads[1, node], grads[2, node]
        b_mat[0, 3 * node] = gx
        b_mat[1, 3 * node + 1] = gy
        b_mat[2, 3 * node + 2] = gz
        b_mat[3, 3 * node + 1] = gz
        b_mat[3, 3 * node + 2] = gy
        b_mat[4, 3 * node] = gz
        b_mat[4, 3 * node + 2] = gx
        b_mat[5, 3 * node] = gy
        b_mat[5, 3 * node + 1] = gx
    c_mat = np.asarray(
        (
            (lam + 2.0 * mu, lam, lam, 0.0, 0.0, 0.0),
            (lam, lam + 2.0 * mu, lam, 0.0, 0.0, 0.0),
            (lam, lam, lam + 2.0 * mu, 0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, mu, 0.0, 0.0),
            (0.0, 0.0, 0.0, 0.0, mu, 0.0),
            (0.0, 0.0, 0.0, 0.0, 0.0, mu),
        ),
        dtype=np.float64,
    )
    stiffness = volume * (b_mat.T @ c_mat @ b_mat)
    cross = np.cross(x1 - x0, x2 - x0)
    face_area = 0.5 * float(np.linalg.norm(cross))
    normal = cross / (2.0 * face_area)
    if float(np.dot(normal, x3 - x0)) > 0.0:
        normal = -normal
    nx, ny, nz = normal
    n_mat = np.asarray(
        (
            (nx, 0.0, 0.0, 0.0, nz, ny),
            (0.0, ny, 0.0, nz, 0.0, nx),
            (0.0, 0.0, nz, ny, nx, 0.0),
        ),
        dtype=np.float64,
    )
    flux_rows = np.sqrt(face_area) * (n_mat @ c_mat @ b_mat)  # (3, 12)
    return stiffness, flux_rows


@pytest.mark.strict_jax
def test_interval_constant_is_kappa_over_h_and_padding_is_inert() -> None:
    """Two facets of one cell: the sharp constant, a padded slot, and the multiplicity."""
    flux, energy, moments = _interval(3.0, 0.25)
    padded_flux = np.concatenate((flux, np.zeros((1, 1, 1))), axis=-1)
    padded_energy = np.pad(energy, ((0, 0), (0, 1), (0, 1)))
    padded_moments = np.pad(moments, ((0, 0), (0, 1)))
    evidence = _certify(
        np.concatenate((padded_flux, padded_flux)),
        np.concatenate((padded_energy, padded_energy)),
        np.concatenate((padded_moments, padded_moments)),
        np.asarray([[True, True, False], [True, True, False]]),
    )

    np.testing.assert_allclose(np.asarray(evidence.constants), 12.0, rtol=1e-12)
    np.testing.assert_array_equal(np.asarray(evidence.cell_multiplicity), (2, 2))
    assert np.all(np.asarray(evidence.relative_residuals) < 1e-12)
    assert evidence.kernel_dimension == 1
    assert np.asarray(evidence.rank_deficient_facets).shape == (0,)


@pytest.mark.strict_jax
def test_energy_kernel_larger_than_the_constants_is_refused() -> None:
    """A block energy with two decoupled constants leaves two zero-energy modes."""
    link = np.asarray([[1.0, -1.0], [-1.0, 1.0]])
    energy = np.zeros((1, 4, 4))
    energy[0, :2, :2] = link
    energy[0, 2:, 2:] = link
    flux = np.asarray([[[-1.0, 1.0, 0.0, 0.0]]])
    with pytest.raises(ValueError, match="larger than the constants"):
        _certify(flux, energy, np.full((1, 4), 0.25), np.ones((1, 4), dtype=np.bool_))


def test_vanishing_energy_is_refused() -> None:
    flux, _, moments = _interval(1.0, 0.5)
    with pytest.raises(ValueError, match="nonzero energy"):
        _certify(flux, np.zeros((1, 2, 2)), moments, np.ones((1, 2), dtype=np.bool_))


def test_flux_carried_by_the_energy_kernel_has_no_finite_constant() -> None:
    """``q(v) = v_0 + v_1`` is nonzero on the zero-energy constant: sup q^2/a = inf.

    The constant-deflated pencil alone would report the finite value 1.
    """
    _, energy, moments = _interval(1.0, 1.0)
    with pytest.raises(ValueError, match="does not vanish on the cell energy kernel"):
        _certify(
            np.asarray([[[1.0, 1.0]]]),
            energy,
            moments,
            np.ones((1, 2), dtype=np.bool_),
        )


def test_positive_definite_energy_is_refused() -> None:
    """Deflating a kernel-free energy would underestimate the sharp constant."""
    flux, energy, moments = _interval(1.0, 1.0)
    with pytest.raises(ValueError, match="has no kernel"):
        _certify(flux, energy + np.eye(2), moments, np.ones((1, 2), dtype=np.bool_))


def test_1d_evidence_id_is_bit_identical_and_field_order_preserved() -> None:
    """Appending optional fields keeps existing field order and K=1 fingerprint identical."""
    field_names = tuple(f.name for f in dataclasses.fields(TraceInverseEvidence))
    assert field_names == (
        "owner_id",
        "flux_action_id",
        "facets",
        "side_cells",
        "constants",
        "cell_multiplicity",
        "relative_residuals",
        "facet_rule_id",
        "facet_exact_degree",
        "evidence_id",
        "kernel_dimension",
        "rank_deficient_facets",
    )
    flux, energy, moments = _interval(2.5, 0.5)
    evidence_2d = _certify(flux, energy, moments, np.ones((1, 2), dtype=np.bool_))
    evidence_3d = _certify(
        flux, energy, moments[:, None, :], np.ones((1, 2), dtype=np.bool_)
    )
    expected_legacy_id = canonical_fingerprint(
        {
            "kind": "trace-inverse-evidence",
            "owner": "interval-owner",
            "flux": "interval-flux",
            "facets": array_tree_fingerprint(np.asarray([0], dtype=np.int32)),
            "constants": array_tree_fingerprint(
                np.asarray(evidence_2d.constants, dtype=np.float64)
            ),
            "rule": "point",
            "exact_degree": 2,
        }
    )
    assert evidence_2d.evidence_id == expected_legacy_id
    assert evidence_3d.evidence_id == expected_legacy_id


@pytest.mark.strict_jax
def test_zero_kernel_spd_energy_matches_exact_generalized_eigenvalue() -> None:
    """K=0 (moments=None or shape (F, 0, L)) certifies strictly SPD energies."""
    kappa, h, reaction = 2.0, 0.4, 3.5
    flux, diff_energy, _ = _interval(kappa, h)
    mass = reaction * (h / 6.0) * np.asarray([[[2.0, 1.0], [1.0, 2.0]]])
    spd_energy = diff_energy + mass
    valid = np.ones((1, 2), dtype=np.bool_)

    evidence_none = _certify(flux, spd_energy, None, valid)
    evidence_empty = _certify(
        flux, spd_energy, np.empty((1, 0, 2), dtype=np.float64), valid
    )
    gram = flux[0].T @ flux[0]
    expected = _orthogonal_complement_reference(gram, spd_energy[0], kernel_dim=0)

    np.testing.assert_allclose(np.asarray(evidence_none.constants), expected, rtol=1e-12)
    assert evidence_none.kernel_dimension == 0
    assert evidence_empty.evidence_id == evidence_none.evidence_id

    # K=0 must refuse a singular energy with a zero mode (k_obs=1 > 0).
    with pytest.raises(ValueError, match="k_obs > 0"):
        _certify(flux, diff_energy, None, valid, facets=np.asarray([7], dtype=np.int32))


@pytest.mark.strict_jax
def test_2d_elasticity_k3_rigid_modes_and_padding() -> None:
    """K=3 2D elasticity trace-inverse constant matches orthogonal-complement oracle."""
    verts = np.asarray(((0.0, 0.0), (0.5, 0.1), (0.05, 0.45)), dtype=np.float64)
    stiffness, flux_rows = _p1_elasticity_2d(verts, lam=2.0, mu=1.5)
    expected = _orthogonal_complement_reference(
        flux_rows.T @ flux_rows, stiffness, kernel_dim=3
    )

    # Pad from 3 nodes (6 DOFs) to 4 nodes (8 DOFs) to verify padding invariance.
    padded_coords = np.pad(verts[None], ((0, 0), (0, 1), (0, 0)))
    node_valid = np.asarray([[True, True, True, False]])
    dof_valid = np.repeat(node_valid, 2, axis=-1)
    moments = rigid_body_moment_rows(padded_coords, node_valid, dimension=2)
    assert moments.shape == (1, 3, 8)

    padded_stiffness = np.pad(stiffness[None], ((0, 0), (0, 2), (0, 2)))
    padded_flux = np.pad(flux_rows[None], ((0, 0), (0, 0), (0, 2)))
    evidence = _certify(padded_flux, padded_stiffness, moments, dof_valid)

    assert evidence.kernel_dimension == 3
    np.testing.assert_allclose(np.asarray(evidence.constants), expected, rtol=1e-11)
    assert np.all(np.asarray(evidence.relative_residuals) < 1e-11)


@pytest.mark.strict_jax
def test_3d_elasticity_k6_rigid_modes_and_scale_invariance() -> None:
    """K=6 3D elasticity trace-inverse constant matches exact oracle across extreme scales."""
    base = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (0.6, 0.1, 0.0),
            (0.05, 0.55, 0.08),
            (0.1, 0.05, 0.5),
        ),
        dtype=np.float64,
    )
    # Translate far from origin and shrink to test conditioning of rigid_body_moment_rows.
    verts = base * 1e-4 + np.asarray((1e4, -2e4, 3e4), dtype=np.float64)
    stiffness, flux_rows = _p1_elasticity_3d(verts, lam=3.0, mu=2.0)
    expected = _orthogonal_complement_reference(
        flux_rows.T @ flux_rows, stiffness, kernel_dim=6
    )

    dof_valid = np.ones((1, 12), dtype=np.bool_)
    moments = rigid_body_moment_rows(verts[None], dof_valid, dimension=3)
    assert moments.shape == (1, 6, 12)
    evidence = _certify(flux_rows[None], stiffness[None], moments, dof_valid)

    assert evidence.kernel_dimension == 6
    np.testing.assert_allclose(np.asarray(evidence.constants), expected, rtol=1e-10)
    assert np.all(np.asarray(evidence.relative_residuals) < 1e-10)


@pytest.mark.strict_jax
def test_sliver_rank_deficiency_reports_exact_offending_facets() -> None:
    """A sliver cut cell with extra zero energy modes fails closed with facet IDs."""
    verts = np.asarray(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)), dtype=np.float64)
    stiffness, flux_rows = _p1_elasticity_2d(verts, lam=1.0, mu=1.0)
    # Drop the smallest positive eigenmode on facet 20 to emulate a rank-deficient sliver.
    evals, evecs = np.linalg.eigh(stiffness)
    sliver_evals = evals.copy()
    sliver_evals[3] = 0.0
    sliver_stiffness = evecs @ np.diag(sliver_evals) @ evecs.T

    batch_energy = np.stack((stiffness, sliver_stiffness, stiffness), axis=0)
    batch_flux = np.stack((flux_rows, flux_rows, flux_rows), axis=0)
    batch_coords = np.stack((verts, verts, verts), axis=0)
    valid = np.ones((3, 6), dtype=np.bool_)
    moments = rigid_body_moment_rows(batch_coords, valid, dimension=2)
    facets = np.asarray((10, 20, 30), dtype=np.int32)

    with pytest.raises(ValueError, match=r"k_obs > 3.*20\(k_obs=4\)"):
        _certify(batch_flux, batch_energy, moments, valid, facets=facets)


@pytest.mark.strict_jax
def test_k3_refuses_deficient_kernel_rank_deficient_moments_and_blind_moments() -> None:
    """Missing kernel modes, rank-deficient moments, and kernel-blind moments fail closed."""
    verts = np.asarray(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)), dtype=np.float64)
    stiffness, flux_rows = _p1_elasticity_2d(verts, lam=1.0, mu=1.0)
    valid = np.ones((1, 6), dtype=np.bool_)
    moments = np.asarray(
        rigid_body_moment_rows(verts[None], valid, dimension=2), dtype=np.float64
    )

    with pytest.raises(ValueError, match="k_obs < 3"):
        _certify(
            flux_rows[None],
            (stiffness + 0.1 * np.eye(6))[None],
            moments,
            valid,
        )

    dup_moments = moments.copy()
    dup_moments[0, 2] = dup_moments[0, 0]
    with pytest.raises(ValueError, match="full-rank"):
        _certify(flux_rows[None], stiffness[None], dup_moments, valid)

    # Replace rotational moment row with an eigenmode in the range of stiffness -> blind to rotation.
    _, evecs = np.linalg.eigh(stiffness)
    blind_moments = moments.copy()
    blind_moments[0, 2] = evecs[:, 4]
    with pytest.raises(ValueError, match="do not see the energy kernel"):
        _certify(flux_rows[None], stiffness[None], blind_moments, valid)

    # Nonzero flux on rigid-body rotation has no finite trace-inverse constant.
    bad_flux = flux_rows.copy()
    bad_flux[0, :] += moments[0, 2]
    with pytest.raises(ValueError, match="does not vanish on the cell energy kernel"):
        _certify(bad_flux[None], stiffness[None], moments, valid)


def test_trace_inverse_evidence_fingerprint_tracks_kernel_dim_and_deficient_facets() -> (
    None
):
    base = TraceInverseEvidence(
        owner_id="o",
        flux_action_id="f",
        facets=np.asarray([0, 1], dtype=np.int32),
        side_cells=np.asarray([0, 1], dtype=np.int32),
        constants=np.asarray([1.0, 2.0], dtype=np.float64),
        relative_residuals=np.asarray([0.0, 0.0], dtype=np.float64),
        facet_rule_id="r",
        facet_exact_degree=1,
    )
    k3 = TraceInverseEvidence(
        owner_id="o",
        flux_action_id="f",
        facets=np.asarray([0, 1], dtype=np.int32),
        side_cells=np.asarray([0, 1], dtype=np.int32),
        constants=np.asarray([1.0, 2.0], dtype=np.float64),
        relative_residuals=np.asarray([0.0, 0.0], dtype=np.float64),
        facet_rule_id="r",
        facet_exact_degree=1,
        kernel_dimension=3,
    )
    with_def = TraceInverseEvidence(
        owner_id="o",
        flux_action_id="f",
        facets=np.asarray([0, 1], dtype=np.int32),
        side_cells=np.asarray([0, 1], dtype=np.int32),
        constants=np.asarray([1.0, 2.0], dtype=np.float64),
        relative_residuals=np.asarray([0.0, 0.0], dtype=np.float64),
        facet_rule_id="r",
        facet_exact_degree=1,
        rank_deficient_facets=np.asarray([1], dtype=np.int32),
    )
    assert base.evidence_id != k3.evidence_id
    assert base.evidence_id != with_def.evidence_id
    np.testing.assert_array_equal(np.asarray(with_def.rank_deficient_facets), (1,))


@pytest.mark.strict_jax
def test_trace_inverse_strict_jax_dtype_unification_and_type_refusal() -> None:
    """Strict JAX unifies int32 moments, mixed f32/f64, and pure f32; refuses complex/bool."""
    flux, energy, moments = _interval(3.0, 0.5)
    valid = np.ones((1, 2), dtype=np.bool_)

    # Integer moments (int32) with float64 flux and energy unify cleanly.
    int_moments = np.asarray([[1, 1]], dtype=np.int32)
    ev_int = _certify(flux, energy, int_moments, valid)
    np.testing.assert_allclose(np.asarray(ev_int.constants), 6.0, rtol=1e-12)

    # Mixed float32 flux/moments with float64 energy unifies to float64 cleanly.
    ev_mixed = _certify(
        flux.astype(np.float32),
        energy.astype(np.float64),
        moments.astype(np.float32),
        valid,
    )
    np.testing.assert_allclose(np.asarray(ev_mixed.constants), 6.0, rtol=1e-6)

    # Pure float32 K=3 elasticity certifies through native DenseSVD under strict_jax.
    verts = np.asarray(((0.0, 0.0), (0.5, 0.1), (0.05, 0.45)), dtype=np.float32)
    stiff_64, flux_64 = _p1_elasticity_2d(verts.astype(np.float64), lam=2.0, mu=1.5)
    expected = _orthogonal_complement_reference(
        flux_64.T @ flux_64, stiff_64, kernel_dim=3
    )
    valid_32 = np.ones((1, 6), dtype=np.bool_)
    moments_32 = rigid_body_moment_rows(verts[None], valid_32, dimension=2)
    assert moments_32.dtype == np.float32
    ev_f32 = _certify(
        flux_64[None].astype(np.float32),
        stiff_64[None].astype(np.float32),
        moments_32,
        valid_32,
    )
    np.testing.assert_allclose(np.asarray(ev_f32.constants), expected, rtol=1e-4)

    # Complex and boolean inputs are refused with TypeError.
    with pytest.raises(TypeError, match="real-valued"):
        _certify(flux.astype(np.complex128), energy, moments, valid)
    with pytest.raises(TypeError, match="real-valued"):
        _certify(flux, energy, np.asarray([[True, True]], dtype=np.bool_), valid)
    with pytest.raises(TypeError, match="real-valued"):
        rigid_body_moment_rows(
            np.ones((1, 3, 2), dtype=np.bool_),
            np.ones((1, 3), dtype=np.bool_),
            dimension=2,
        )


@pytest.mark.strict_jax
def test_sliver_with_multiple_extra_zero_modes_reports_exact_kernel_dimension() -> None:
    """Dropping two positive modes on K=3 elasticity reports exact k_obs=5, not truncated 4."""
    verts = np.asarray(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)), dtype=np.float64)
    stiffness, flux_rows = _p1_elasticity_2d(verts, lam=1.0, mu=1.0)
    evals, evecs = np.linalg.eigh(stiffness)
    sliver_evals = evals.copy()
    sliver_evals[3] = 0.0
    sliver_evals[4] = 0.0
    sliver_stiffness = evecs @ np.diag(sliver_evals) @ evecs.T

    valid = np.ones((1, 6), dtype=np.bool_)
    moments = rigid_body_moment_rows(verts[None], valid, dimension=2)
    with pytest.raises(ValueError, match=r"k_obs > 3.*42\(k_obs=5\)"):
        _certify(
            flux_rows[None],
            sliver_stiffness[None],
            moments,
            valid,
            facets=np.asarray((42,), dtype=np.int32),
        )
