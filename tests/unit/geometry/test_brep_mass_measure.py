from collections.abc import Callable
from math import pi
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from phydrax._mass import EstimatedMass, ExactMass
from phydrax._physical import SpatialCoordinateContract
from phydrax.geometry.brep._assembly import (
    BRepAffinePlacement,
    BRepAssemblyGraph,
    BRepAssemblyUse,
)
from phydrax.geometry.brep._boolean import boolean_brep
from phydrax.geometry.brep._constructors import (
    brep_box,
    brep_cylinder,
    brep_revolution,
    brep_sphere,
    brep_torus,
    PlanarProfile,
    ProfileLoop,
    ProfilePlane,
)
from phydrax.geometry.brep._defeature import _hole_wall_data, brep_defeature
from phydrax.geometry.brep._measure import (
    brep_mass_properties,
    brep_shell_volume_sign,
    BRepMassProperties,
    BRepMeasureRefusal,
)
from phydrax.geometry.brep._model import BRepGeometry, BRepModel
from phydrax.geometry.brep._patches import (
    BSplineSurfacePatch,
    PlanePatch,
    RevolutionSurface,
)
from phydrax.geometry.brep._source import BRepSource
from phydrax.interchange import CadImportPolicy, read_brep_text
from tests._support.cad_fixtures import occt_circle_loft, write_occt_reference_brep


_COORDINATES = SpatialCoordinateContract.si()


def _contains(bounds: np.ndarray, reference: float, /) -> None:
    assert bounds[0] <= reference <= bounds[1]


def _with_assembly_graph(model: BRepModel, graph: BRepAssemblyGraph, /) -> BRepModel:
    source = model.geometry
    geometry = BRepGeometry(
        vertex_points=source.vertex_points,
        vertex_exact_points=source.vertex_exact_points,
        vertex_roots=source.vertex_roots,
        edge_endpoint_roots=source.edge_endpoint_roots,
        coedge_endpoint_roots=source.coedge_endpoint_roots,
        edge_vertex_gap_bounds=source.edge_vertex_gap_bounds,
        edge_face_gap_bounds=source.edge_face_gap_bounds,
        curves=source.curves,
        edge_curves=source.edge_curves,
        edge_ranges=source.edge_ranges,
        edge_vertices=source.edge_vertices,
        pcurves=source.pcurves,
        coedge_edges=source.coedge_edges,
        coedge_senses=source.coedge_senses,
        face_loops=source.face_loops,
        shell_faces=source.shell_faces,
        shell_orientations=source.shell_orientations,
        solid_shells=source.solid_shells,
        assembly_graph=graph,
    )
    return BRepModel(
        geometry=geometry,
        patches=model.patches,
        parameter_bounds=np.asarray(model.parameter_bounds),
        orientation=np.asarray(model.orientation),
        physical_tags=model.physical_tags,
        coordinate_contract=model.coordinate_contract,
        report=model.report,
        trim_domains=model.trim_domains,
    )


def test_box_measure_is_source_bound_and_shell_sign_remains_distinct() -> None:
    model = brep_box(
        (0.0, 0.0, 0.0),
        (1.0, 2.0, 3.0),
        coordinate_contract=_COORDINATES,
    )

    measured = brep_mass_properties(model, relative_tolerance=1e-6)

    assert measured.status == ("certified",)
    assert measured.model_id == model.model_id
    assert measured.solid_ids[0].source_revision == model.source_revision
    assert measured.solid_ids[0].occurrence_path == ("solid-0",)
    _contains(np.asarray(measured.volume_enclosures)[0], 6.0)
    # Affine faces with line trims integrate exactly in rationals.
    assert measured.exact == (True,)
    assert np.array_equal(np.asarray(measured.volume_enclosures)[0], (6.0, 6.0))
    assert measured.evaluations == (0,)
    assert brep_shell_volume_sign(model, 0) == 1


@pytest.mark.parametrize(
    ("radius", "height"),
    ((1.0, 2.0), (0.0315, 0.0015)),
    ids=("regular", "thin-band"),
)
def test_curved_shell_volume_sign_resolves_trims_along_chart_edges(
    radius: float, height: float
) -> None:
    # The lateral trim runs along the chart box edges; a thin band would leave
    # every closed cell touching it, so only open cell interiors decide.
    model = brep_cylinder(radius, height, coordinate_contract=_COORDINATES)
    assert brep_shell_volume_sign(model, 0) == 1
    assert (
        brep_shell_volume_sign(brep_sphere(radius, coordinate_contract=_COORDINATES), 0)
        == 1
    )


def _occt_volume(shape: Any, /) -> tuple[float, float]:
    """OCCT's independent adaptive volume and its reported error estimate."""
    integration = pytest.importorskip("OCP.BRepGProp")
    properties = pytest.importorskip("OCP.GProp").GProp_GProps()
    error = integration.BRepGProp.VolumeProperties_s(shape, properties, 1e-12, True)
    return float(properties.Mass()), float(error)


def _assert_certified(
    measured: BRepMassProperties, reference: float, tolerance: float, /
) -> None:
    assert measured.status == ("certified",), measured.reasons
    lower, upper = (float(value) for value in measured.volume_enclosures[0])
    assert lower <= reference <= upper
    assert (upper - lower) / 2.0 <= tolerance * lower
    assert measured.evaluations[0] > 0


@pytest.mark.parametrize(
    ("build", "reference"),
    (
        (
            lambda: brep_cylinder(1.0, 2.0, coordinate_contract=_COORDINATES),
            2.0 * pi,
        ),
        (
            lambda: brep_sphere(1.0, coordinate_contract=_COORDINATES),
            4.0 * pi / 3.0,
        ),
        (
            lambda: brep_torus(2.0, 0.5, coordinate_contract=_COORDINATES),
            2.0 * pi**2 * 2.0 * 0.5**2,
        ),
    ),
    ids=("cylinder", "sphere", "torus"),
)
def test_curved_volume_meets_requested_certified_half_width(
    build: Callable[[], BRepModel], reference: float
) -> None:
    tolerance = 1e-4
    measured = brep_mass_properties(build(), relative_tolerance=tolerance)
    _assert_certified(measured, reference, tolerance)
    assert measured.exact == (False,)


def test_imported_cylinder_integrates_the_planar_caps(tmp_path: Path) -> None:
    # The independently authored planar caps are trimmed by circular p-curves.
    primitives = pytest.importorskip("OCP.BRepPrimAPI")
    path = tmp_path / "reference-cylinder.brep"
    write_occt_reference_brep(primitives.BRepPrimAPI_MakeCylinder(1.0, 2.0).Shape(), path)
    model = read_brep_text(
        path,
        CadImportPolicy(_COORDINATES),
        trusted_root=tmp_path,
        source_length_unit=_COORDINATES.length_unit,
    ).model
    measured = brep_mass_properties(model, relative_tolerance=1e-4)
    _assert_certified(measured, 2.0 * pi, 1e-4)
    assert measured.exact == (False,)


def test_bspline_loft_volume_matches_independent_occt_integration(tmp_path: Path) -> None:
    shape = occt_circle_loft()
    path = tmp_path / "reference-loft.brep"
    write_occt_reference_brep(shape, path)
    model = read_brep_text(
        path,
        CadImportPolicy(_COORDINATES),
        trusted_root=tmp_path,
        source_length_unit=_COORDINATES.length_unit,
    ).model
    assert isinstance(model.patches[0], BSplineSurfacePatch)
    reference, error = _occt_volume(shape)

    measured = brep_mass_properties(model, relative_tolerance=1e-10)

    # Polynomial Bernstein spans integrate exactly; only the certified edge
    # gaps of the imported source widen the enclosure.
    assert measured.status == ("certified",), measured.reasons
    lower, upper = (float(value) for value in measured.volume_enclosures[0])
    assert (upper - lower) / 2.0 <= 1e-10 * lower
    assert lower - error <= reference <= upper + error


def test_unattainable_tolerance_refuses_with_reached_enclosure() -> None:
    model = brep_cylinder(1.0, 2.0, coordinate_contract=_COORDINATES)

    measured = brep_mass_properties(model, relative_tolerance=1e-17)

    assert measured.status == ("unresolved",)
    assert "resolution" in measured.reasons[0]
    assert np.all(np.isinf(np.asarray(measured.volume_enclosures)[0]))
    reached = np.asarray(measured.reached_enclosures)[0]
    assert np.all(np.isfinite(reached))
    _contains(reached, 2.0 * pi)


def test_source_interior_mass_is_exact_for_planar_and_estimated_for_curved() -> None:
    box = BRepSource(
        brep_box((0.0, 0.0, 0.0), (1.0, 2.0, 3.0), coordinate_contract=_COORDINATES)
    ).compile()
    assert isinstance(box.interior_mass, ExactMass)
    assert float(box.measure) == 6.0

    tolerance = 1e-4
    sphere = BRepSource(
        brep_sphere(1.0, coordinate_contract=_COORDINATES),
        measure_relative_tolerance=tolerance,
    ).compile()
    mass = sphere.interior_mass
    assert isinstance(mass, EstimatedMass)
    value, uncertainty = float(mass.value), float(mass.uncertainty)
    assert abs(value - 4.0 * pi / 3.0) <= uncertainty <= tolerance * value

    refused = BRepSource(
        brep_cylinder(1.0, 2.0, coordinate_contract=_COORDINATES),
        measure_relative_tolerance=1e-17,
    ).compile()
    with pytest.raises(BRepMeasureRefusal) as refusal:
        _ = refused.measure
    assert refusal.value.properties is not None
    assert refusal.value.properties.status == ("unresolved",)
    lower, upper = refusal.value.enclosure
    assert lower <= 2.0 * pi <= upper


def test_hollow_boolean_measure_subtracts_oriented_cavity_shell() -> None:
    outer = brep_box(
        (0.0, 0.0, 0.0),
        (2.0, 2.0, 2.0),
        coordinate_contract=_COORDINATES,
    )
    inner = brep_box(
        (0.5, 0.5, 0.5),
        (1.5, 1.5, 1.5),
        coordinate_contract=_COORDINATES,
    )
    result = boolean_brep(outer, inner, "difference")
    assert result.model is not None

    measured = brep_mass_properties(result.model, relative_tolerance=1e-6)

    assert measured.status == ("certified",), measured.reasons
    _contains(np.asarray(measured.volume_enclosures)[0], 7.0)


def test_assembly_measure_applies_exact_placement_per_occurrence() -> None:
    definition = brep_box(
        (0.0, 0.0, 0.0), (1.0, 2.0, 3.0), coordinate_contract=_COORDINATES
    )
    reflected_scale = BRepAffinePlacement.from_matrix(
        ((-2, 0, 0, 10), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
    )
    graph = BRepAssemblyGraph(
        roots=(
            BRepAssemblyUse("unit-copy", solid_index=0),
            BRepAssemblyUse("reflected-double", placement=reflected_scale, solid_index=0),
        ),
        definitions=(),
        solid_count=1,
    )
    assembly = _with_assembly_graph(definition, graph)

    measured = brep_mass_properties(assembly, relative_tolerance=1e-6)

    assert measured.status == ("certified", "certified")
    bounds = np.asarray(measured.volume_enclosures)
    _contains(bounds[0], 6.0)
    _contains(bounds[1], 12.0)
    assert measured.occurrence_paths == (("unit-copy",), ("reflected-double",))
    assert measured.solid_ids[0].index == measured.solid_ids[1].index == 0
    assert measured.solid_ids[0].occurrence_path != measured.solid_ids[1].occurrence_path


def test_missing_curved_source_trim_reports_unsupported_without_finite_result() -> None:
    source = brep_sphere(1.0, coordinate_contract=_COORDINATES)
    face = next(
        index
        for index, patch in enumerate(source.patches)
        if not isinstance(patch, PlanePatch)
    )
    trims = list(source.trim_domains)
    trims[face] = None
    incomplete = BRepModel(
        geometry=source.geometry,
        patches=source.patches,
        parameter_bounds=np.asarray(source.parameter_bounds),
        orientation=np.asarray(source.orientation),
        physical_tags=source.physical_tags,
        coordinate_contract=source.coordinate_contract,
        report=source.report,
        trim_domains=tuple(trims),
    )

    measured = brep_mass_properties(incomplete, relative_tolerance=1e-6)

    assert measured.status == ("unsupported",)
    assert measured.reasons[0]
    assert np.all(np.isinf(np.asarray(measured.volume_enclosures)[0]))
    assert np.isnan(np.asarray(measured.volume)[0])


def test_conical_hole_defeature_publishes_measured_shape_change() -> None:
    profile = PlanarProfile(
        ProfilePlane((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ProfileLoop.polygon(((0.5, 0.0), (2.0, 0.0), (2.0, 1.0), (0.75, 1.0))),
    )
    source = brep_revolution(
        profile, (0.0, 0.0), (0.0, 1.0), coordinate_contract=_COORDINATES
    )
    face = next(
        index
        for index, patch in enumerate(source.patches)
        if isinstance(patch, RevolutionSurface)
        and (wall := _hole_wall_data(source, index)) is not None
        and wall.family == "revolved-cone"
    )

    result = brep_defeature(source, source.face_ids[face], operation="hole")

    assert result.status == "certified", result.reason
    assert result.volume_kind == "enclosed"
    expected = pi * (0.5**2 + 0.5 * 0.75 + 0.75**2) / 3.0
    _contains(np.asarray(result.volume_change_enclosure), expected)


@pytest.mark.parametrize("orientation", (-1, 1))
def test_certified_simpson_remainder_encloses_oriented_quartic(orientation: int) -> None:
    from fractions import Fraction

    from phydrax.geometry.brep._measure import (
        _cell_program,
        _factor,
        _new_family,
        _with_hessian,
    )

    program = _cell_program(_with_hessian(lambda x: x[0] ** 4, fourth=True), 1)
    family = _new_family(
        "quartic",
        program,
        _factor(Fraction(orientation)),
        np.asarray([[[0.0], [1.0]]]),
    )
    exact = Fraction(orientation, 5)
    assert Fraction.from_float(float(family.lower[0])) <= exact
    assert Fraction.from_float(float(family.upper[0])) >= exact
    assert family.upper[0] - family.lower[0] < 1e-12


@pytest.mark.parametrize("orientation", (-1, 1))
def test_rooted_torus_quarter_meridian_green_enclosure(orientation: int) -> None:
    from fractions import Fraction
    from types import SimpleNamespace
    from typing import cast

    import mpmath

    from phydrax.geometry.brep._boolean_core import PeriodicPCurve
    from phydrax.geometry.brep._measure import (
        _loop_ends,
        _MeasureFailure,
        _torus_periodic_face,
        _VolumeSource,
    )
    from phydrax.geometry.brep._patches import (
        CircleCurve,
        ConicParameterRoot,
        LineCurve,
        TorusPatch,
        TorusRootedCirclePCurve,
    )

    patch = TorusPatch((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), 3, 1)
    meridian = CircleCurve((3, 0, 0), (1, 0, 0), (0, 0, 1), 1)
    bottom = TorusRootedCirclePCurve(
        ConicParameterRoot(meridian, Fraction(1), Fraction(0)), Fraction(0), 1
    )
    top = TorusRootedCirclePCurve(
        ConicParameterRoot(meridian, Fraction(0), Fraction(1)), Fraction(0), 1
    )
    seam = LineCurve((0, 0), (0, 1))
    geometry = SimpleNamespace(
        pcurves=(bottom, PeriodicPCurve(seam, patch, (1, 0)), top, seam),
        face_loops=(((0, 1, 2, 3),),),
        edge_ranges=np.asarray(((0, 2 * pi), (0, pi / 2), (0, 2 * pi), (0, pi / 2))),
        coedge_edges=(0, 1, 2, 1),
        coedge_senses=(1, 1, -1, -1),
    )
    source = cast(
        _VolumeSource,
        SimpleNamespace(
            geometry=geometry,
            patches=(patch,),
            parameter_bounds=np.asarray([[[-1e-15, 0], [2 * pi, pi / 2]]]),
        ),
    )
    ends = _loop_ends(source, 0)
    plan = _torus_periodic_face(source, 0, orientation, ends)
    assert plan is not None and not plan.families
    with mpmath.workdps(60):
        reference = orientation * 2 * mpmath.pi / 3 * (10 + 9 * mpmath.pi / 4)
        assert mpmath.mpf(plan.fixed[0]) <= reference <= mpmath.mpf(plan.fixed[1])
    assert plan.fixed[1] - plan.fixed[0] < 1e-10

    # Multiple loops are not silently treated as a simple once-wound face.
    geometry.pcurves += (seam, top, geometry.pcurves[1], bottom)
    geometry.coedge_edges = (0, 1, 2, 1, 1, 2, 1, 0)
    geometry.coedge_senses = (1, 1, -1, -1, 1, 1, -1, -1)
    geometry.face_loops = (((0, 1, 2, 3), (4, 5, 6, 7)),)
    with pytest.raises(_MeasureFailure, match="not proved once-wound"):
        _torus_periodic_face(source, 0, orientation, _loop_ends(source, 0))

    geometry.face_loops = (((0, 1, 2, 3),),)
    geometry.pcurves = (bottom, PeriodicPCurve(seam, patch, (2, 0)), top, seam)
    geometry.edge_ranges = np.asarray(
        ((0, 4 * pi), (0, pi / 2), (0, 4 * pi), (0, pi / 2))
    )
    with pytest.raises(_MeasureFailure, match="not proved once-wound"):
        _torus_periodic_face(source, 0, orientation, _loop_ends(source, 0))

    geometry.pcurves = (
        bottom,
        PeriodicPCurve(LineCurve((0, 0), (1, 1)), patch, (1, 0)),
        top,
        seam,
    )
    with pytest.raises(_MeasureFailure, match="not proved once-wound"):
        _torus_periodic_face(source, 0, orientation, ends)


def test_cylinder_green_strip_encloses_exact_primitive() -> None:
    from phydrax.geometry.brep._measure import _green_strip_program
    from phydrax.geometry.brep._patches import CylinderPatch, LineCurve

    cylinder = CylinderPatch((1, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), 1.0)
    pcurve = LineCurve((0.0, 0.0), (1.0, 1.0))
    program = _green_strip_program(cylinder, pcurve, 0.0, cylinder=True)
    lower, upper = program.evaluate(np.asarray([[0.3]]), np.asarray([[0.4]]))
    for parameter in (0.3, 0.35, 0.4):
        expected = (parameter + np.sin(parameter)) / 3.0
        assert lower[0, 0] <= expected <= upper[0, 0]


@pytest.mark.parametrize("direction", (-1, 1))
@pytest.mark.parametrize("oblique", (False, True))
def test_torus_green_strip_encloses_source_flux(direction: int, oblique: bool) -> None:
    import mpmath

    from phydrax.geometry.brep._measure import _green_strip_program
    from phydrax.geometry.brep._patches import LineCurve, TorusPatch

    first, second, axis = (
        ((2, 0, 0), (1, 1, 0), (0, 1, 1))
        if oblique
        else ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    )
    patch = TorusPatch((1, 2, 3), first, second, axis, 3, 1)
    pcurve = LineCurve((0.5, 0.25), (0.5, direction))
    program = _green_strip_program(patch, pcurve, -0.25)
    parameter = 0.25
    lower, upper = program.evaluate(np.asarray([[parameter]]), np.asarray([[parameter]]))
    with mpmath.workdps(60):
        t = mpmath.mpf(parameter)
        longitude = mpmath.mpf("0.5") + t / 2
        latitude = mpmath.mpf("0.25") + direction * t

        def flux(u: object) -> object:
            cu, su = mpmath.cos(u), mpmath.sin(u)
            cv, sv = mpmath.cos(latitude), mpmath.sin(latitude)
            ring = 3 + cv
            point = tuple(
                center + ring * (cu * a + su * b) + sv * n
                for center, a, b, n in zip((1, 2, 3), first, second, axis, strict=True)
            )
            du = tuple(
                ring * (-su * a + cu * b) for a, b in zip(first, second, strict=True)
            )
            dv = tuple(
                -sv * (cu * a + su * b) + cv * n
                for a, b, n in zip(first, second, axis, strict=True)
            )
            cross = (
                du[1] * dv[2] - du[2] * dv[1],
                du[2] * dv[0] - du[0] * dv[2],
                du[0] * dv[1] - du[1] * dv[0],
            )
            return sum(a * b for a, b in zip(point, cross, strict=True)) / 3

        expected = direction * mpmath.quad(flux, (mpmath.mpf("-0.25"), longitude))
        assert mpmath.mpf(lower[0, 0]) <= expected <= mpmath.mpf(upper[0, 0])


@pytest.mark.parametrize("turns", (-1, 1))
def test_torus_green_strip_binds_exact_period_and_radius(turns: int) -> None:
    from fractions import Fraction

    import mpmath

    from phydrax.geometry.brep._boolean_core import PeriodicPCurve
    from phydrax.geometry.brep._measure import _green_strip_program
    from phydrax.geometry.brep._patches import LineCurve, TorusPatch

    patch = TorusPatch(
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        3,
        0.1,
        minor_radius_exact=Fraction(1, 10),
    )
    pcurve = PeriodicPCurve(LineCurve((0, 0), (0, 1)), patch, (turns, 0))
    program = _green_strip_program(patch, pcurve, 0.0)
    lower, upper = program.evaluate(np.asarray([[0.25]]), np.asarray([[0.25]]))
    with mpmath.workdps(60):
        cosine = mpmath.cos(mpmath.mpf(1) / 4)
        minor = mpmath.mpf(1) / 10
        expected = (
            turns
            * 2
            * mpmath.pi
            * minor
            * (3 + minor * cosine)
            * (minor + 3 * cosine)
            / 3
        )
        assert mpmath.mpf(lower[0, 0]) <= expected <= mpmath.mpf(upper[0, 0])


def test_cylinder_green_uses_exact_section_and_radius_sources() -> None:
    from fractions import Fraction

    import mpmath

    from phydrax.geometry.brep._measure import _green_strip_program
    from phydrax.geometry.brep._patches import CylinderPatch, PlaneCylinderSectionPCurve

    cylinder = CylinderPatch(
        (1 / 3, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        0.1,
        origin_exact=(Fraction(1, 3), Fraction(0), Fraction(0)),
        radius_exact=Fraction(1, 10),
    )
    pcurve = PlaneCylinderSectionPCurve(
        (Fraction(1, 10), Fraction(0)),
        (Fraction(1), Fraction(1)),
        (Fraction(0), Fraction(0)),
        (Fraction(0), Fraction(0)),
        parameter_range=(0.0, 1.0),
    )
    program = _green_strip_program(cylinder, pcurve, 0.0, cylinder=True)
    lower, upper = program.evaluate(np.asarray([[0.3]]), np.asarray([[0.3]]))
    with mpmath.workdps(60):
        angle = mpmath.mpf(0.3) + mpmath.mpf(1) / 10
        expected = (angle / 10 + mpmath.sin(angle) / 3) / 30
        assert mpmath.mpf(lower[0, 0]) <= expected <= mpmath.mpf(upper[0, 0])


@pytest.mark.parametrize("turns", (1, -1, 2**53 + 1))
def test_wrapped_section_green_uses_exact_period_and_coefficients(turns: int) -> None:
    from fractions import Fraction

    import mpmath

    from phydrax.geometry.brep._boolean_core import PeriodicPCurve
    from phydrax.geometry.brep._measure import (
        _green_strip_program,
        _parameter_area_program,
    )
    from phydrax.geometry.brep._patches import CylinderPatch, PlaneCylinderSectionPCurve

    cylinder = CylinderPatch(
        (1 / 3, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        0.1,
        origin_exact=(Fraction(1, 3), Fraction(0), Fraction(0)),
        radius_exact=Fraction(1, 10),
    )
    section = PlaneCylinderSectionPCurve(
        (Fraction(1, 10), Fraction(0)),
        (Fraction(1), Fraction(1)),
        (Fraction(0), Fraction(0)),
        (Fraction(0), Fraction(0)),
        parameter_range=(0.0, 1.0),
    )
    wrapped = PeriodicPCurve(section, cylinder, (turns, 0))
    green = _green_strip_program(cylinder, wrapped, 0.0, cylinder=True)
    area = _parameter_area_program(wrapped)
    lower, upper = green.evaluate(np.asarray([[0.3]]), np.asarray([[0.3]]))
    area_lower, area_upper = area.evaluate(np.asarray([[0.3]]), np.asarray([[0.3]]))
    with mpmath.workdps(70):
        angle = mpmath.mpf(0.3) + mpmath.mpf(1) / 10 + turns * 2 * mpmath.pi
        expected = (angle / 10 + mpmath.sin(angle) / 3) / 30
        expected_area = (mpmath.mpf(1) / 10 + turns * 2 * mpmath.pi) / 2
        assert mpmath.mpf(lower[0, 0]) <= expected <= mpmath.mpf(upper[0, 0])
        assert (
            mpmath.mpf(area_lower[0, 0]) <= expected_area <= mpmath.mpf(area_upper[0, 0])
        )


def test_cylinder_green_binds_root_phase_and_native_period() -> None:
    from fractions import Fraction

    import mpmath

    from phydrax.geometry.brep._boolean_core import PeriodicPCurve
    from phydrax.geometry.brep._measure import _green_strip_program
    from phydrax.geometry.brep._patches import (
        CircleCurve,
        ConicParameterRoot,
        ConicRootLinePCurve,
        CylinderPatch,
    )

    cylinder = CylinderPatch((1, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), 1)
    circle = CircleCurve((0, 0), (1, 0), (0, 1), 1)
    root = ConicParameterRoot(circle, Fraction(3, 5), Fraction(4, 5))
    line = ConicRootLinePCurve(
        root, Fraction(1, 7), Fraction(2, 3), phase_shift_exact=Fraction(1, 10)
    )
    pcurve = PeriodicPCurve(line, cylinder, (1, 0))
    program = _green_strip_program(cylinder, pcurve, 0.0, cylinder=True)
    lower, upper = program.evaluate(np.asarray([[0.3]]), np.asarray([[0.3]]))
    with mpmath.workdps(60):
        angle = mpmath.atan(mpmath.mpf(4) / 3) + mpmath.mpf(1) / 10 + 2 * mpmath.pi
        expected = (angle + mpmath.sin(angle)) * mpmath.mpf(2) / 9
        assert mpmath.mpf(lower[0, 0]) <= expected <= mpmath.mpf(upper[0, 0])


def test_plane_green_uses_exact_section_coefficients_and_root_phase() -> None:
    from fractions import Fraction

    import mpmath

    from phydrax.geometry.brep._measure import _parameter_area_program
    from phydrax.geometry.brep._patches import (
        CircleCurve,
        ConicParameterRoot,
        PlaneCylinderSectionPCurve,
    )

    circle = CircleCurve((0, 0), (1, 0), (0, 1), 1)
    root = ConicParameterRoot(circle, Fraction(0), Fraction(1))
    curve = PlaneCylinderSectionPCurve(
        (Fraction(1, 10), Fraction(1, 7)),
        (Fraction(1, 5), Fraction(1, 3)),
        (Fraction(1, 11), Fraction(1, 13)),
        (Fraction(1, 17), Fraction(1, 19)),
        parameter_range=(0.0, 1.0),
        angle_offset_root=root,
    )
    program = _parameter_area_program(curve)
    lower, upper = program.evaluate(np.asarray([[0.25]]), np.asarray([[0.25]]))
    with mpmath.workdps(60):
        t = mpmath.mpf(1) / 4
        c, s = mpmath.cos(t), mpmath.sin(t)
        u = mpmath.mpf(1) / 10 + t / 5 + c / 11 + s / 17 + mpmath.pi / 2
        v = mpmath.mpf(1) / 7 + t / 3 + c / 13 + s / 19
        du = mpmath.mpf(1) / 5 - s / 11 + c / 17
        dv = mpmath.mpf(1) / 3 - s / 13 + c / 19
        expected = (u * dv - v * du) / 2
        assert mpmath.mpf(lower[0, 0]) <= expected <= mpmath.mpf(upper[0, 0])


def test_revolved_cylinder_green_uses_exact_meridian_radius() -> None:
    from fractions import Fraction

    from phydrax.geometry.brep._measure import (
        _green_strip_program,
        _surface_frame_program,
    )
    from phydrax.geometry.brep._patches import LineCurve, RevolutionSurface

    profile = LineCurve(
        (0, 0.1, 0),
        (2, 0, 0),
        origin_exact=(Fraction(0), Fraction(1, 10), Fraction(0)),
    )
    patch = RevolutionSurface(profile, (0, 0, 0), (1, 0, 0))
    pcurve = LineCurve((0, 0), (1, 1))
    program = _green_strip_program(patch, pcurve, 0.0, cylinder=True)
    lower, upper = program.evaluate(np.asarray([[0.3]]), np.asarray([[0.3]]))
    exact = Fraction.from_float(0.3) / 150
    assert Fraction.from_float(float(lower[0, 0])) <= exact
    assert Fraction.from_float(float(upper[0, 0])) >= exact

    frame = _surface_frame_program(patch)
    lower, upper = frame.evaluate(np.asarray([[0.3, 0.2]]), np.asarray([[0.3, 0.2]]))
    assert Fraction.from_float(float(lower[0, 0])) <= Fraction(1, 150)
    assert Fraction.from_float(float(upper[0, 0])) >= Fraction(1, 150)


def test_measure_period_binding_preserves_directed_native_turn() -> None:
    from fractions import Fraction

    from phydrax.geometry._interval_enclosure import prepare_interval_function
    from phydrax.geometry.brep._measure import _PeriodBoundProgram
    from phydrax.geometry.brep._trim_helpers import period_scalar_bounds, PeriodOffset

    program = _PeriodBoundProgram(prepare_interval_function(lambda x: x[1:2], 2))
    lower, upper = program.evaluate(np.asarray([[0.0]]), np.asarray([[0.0]]))
    expected_lower, expected_upper = period_scalar_bounds(
        PeriodOffset(Fraction(0), Fraction(1))
    )
    assert lower[0, 0] <= expected_lower
    assert upper[0, 0] >= expected_upper
    assert lower[0, 0] < upper[0, 0]


def test_period_bounds_match_elementwise_kernels_and_batch_partitions() -> None:
    import math
    from concurrent.futures import ThreadPoolExecutor
    from fractions import Fraction

    import mpmath

    from phydrax.geometry._interval_enclosure import interval_add, interval_multiply
    from phydrax.geometry.brep._trim_helpers import (
        fraction_bounds,
        period_scalar_bounds,
        PeriodOffset,
    )

    rng = np.random.default_rng(317)
    values = tuple(
        PeriodOffset(Fraction(int(a), int(b)), Fraction(int(c), int(d)))
        for a, b, c, d in zip(
            rng.integers(-30, 31, 80),
            rng.integers(1, 20, 80),
            rng.integers(-30, 31, 80),
            rng.integers(1, 20, 80),
            strict=True,
        )
    )
    values += (
        PeriodOffset(Fraction(0), Fraction(0)),
        PeriodOffset(Fraction(1, 2**1075), Fraction(-1, 2**1075)),
        PeriodOffset(Fraction(10**400), Fraction(-(10**400))),
        PeriodOffset(Fraction(-(10**400)), Fraction(10**400)),
    )
    period = (
        np.asarray(np.nextafter(math.tau, -np.inf)),
        np.asarray(np.nextafter(math.tau, np.inf)),
    )
    for value in values:
        rational, turns = fraction_bounds(value.rational), fraction_bounds(value.turns)
        expected = interval_add(rational, interval_multiply(turns, period))
        actual = period_scalar_bounds(value)
        for left, right in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(
                np.asarray(left).view(np.uint64), np.asarray(right).view(np.uint64)
            )
    sequential = [period_scalar_bounds(value) for value in values]
    with ThreadPoolExecutor(max_workers=4) as pool:
        parallel = list(pool.map(period_scalar_bounds, values))
    for expected, actual in zip(sequential, parallel, strict=True):
        for first, second in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(
                np.asarray(first).view(np.uint64), np.asarray(second).view(np.uint64)
            )
    with mpmath.workdps(100):
        low, high = period_scalar_bounds(PeriodOffset(Fraction(0), Fraction(1)))
        exact = 2 * mpmath.pi
        assert mpmath.mpf(float(low)) <= exact <= mpmath.mpf(float(high))
        assert not mpmath.mpf(float(high)) <= exact


def test_iges_cylinder_intersection_source_volume_at_profile_accuracy(
    tmp_path: Path,
) -> None:
    from tools.meshing_qualification.scenarios.native_cad_profiles import (
        _quadric_case,
        _source_volume_oracle,
    )

    model, expected, _, _ = _quadric_case("iges", tmp_path)
    result = _source_volume_oracle(model, expected, "quadric-routine")
    assert result["passed"] is True


def test_repaired_step_external_combined_source_volume_at_profile_accuracy(
    tmp_path: Path,
) -> None:
    from tools.meshing_qualification.scenarios.native_cad_profiles import (
        _external_case,
        _source_volume_oracle,
    )

    model, expected, _, _ = _external_case("external-combined", "step", tmp_path)
    result = _source_volume_oracle(model, expected, "external-combined")
    assert result["passed"] is True


def test_step_external_routine_source_volume_at_profile_accuracy(tmp_path: Path) -> None:
    from tools.meshing_qualification.scenarios.native_cad_profiles import (
        _external_case,
        _source_volume_oracle,
        _topology_oracle,
    )

    model, expected, source, _ = _external_case("external-routine", "step", tmp_path)
    repair = source["explicit_source_repair"]
    assert isinstance(repair, dict)
    assert repair["source_revision"] != repair["target_revision"]
    assert repair["target_revision"] == model.source_revision
    assert repair["maximum_displacement_m"] <= repair["tolerance_m"]
    assert _topology_oracle(model, "external-routine")["passed"] is True
    result = _source_volume_oracle(model, expected, "external-routine")
    assert result["passed"] is True


@pytest.mark.parametrize(
    "fan_radii",
    (
        # One 4/3 fan and 2000 fans of about 0.44 binary64 ulps of 4/3 each;
        # together they exceed a few hundred ulps of per-term headroom.
        (1.0,) + (13.0 / 16.0 * 2.0**-26,) * 2000,
        # A fan whose area 2 rho^2 underflows binary64.
        (2.0**-540,),
    ),
    ids=("absorbed-terms", "underflowed-term"),
)
def test_gap_closure_bound_covers_its_exact_vertex_fan_flux(
    fan_radii: tuple[float, ...],
) -> None:
    from fractions import Fraction
    from types import SimpleNamespace
    from typing import cast

    from phydrax.geometry.brep._measure import _closure_bound, _exact_end, _VolumeSource

    count = len(fan_radii)
    geometry = SimpleNamespace(
        edge_face_gap_bounds=None,
        edge_vertex_gap_bounds=np.asarray(
            [(0.0, radius) for radius in fan_radii], dtype=np.float64
        ),
        edge_ranges=np.zeros((count, 2), dtype=np.float64),
        vertex_points=np.tile(np.asarray((1.0, 0.0, 0.0)), (count, 1)),
        face_loops=((tuple(range(count)),),),
        coedge_edges=tuple(range(count)),
        coedge_senses=(1,) * count,
        edge_curves=(-1,) * count,
        edge_vertices=tuple((index, index) for index in range(count)),
    )
    source = cast(_VolumeSource, SimpleNamespace(geometry=geometry))
    # Every coedge closes onto the next one at the same chart point.
    end = _exact_end((Fraction(0), Fraction(0)))
    bound = _closure_bound(source, (0,), {0: (((end, end),) * count,)}, {0: (1.0, 1.0)})

    # Each vertex fan of reach |p| + rho has flux at most (|p| + rho) / 3 * 2 rho^2.
    exact = sum(
        ((1 + Fraction(radius)) / 3 * 2 * Fraction(radius) ** 2 for radius in fan_radii),
        Fraction(0),
    )
    assert Fraction(bound) >= exact


def _orthogonal_green_sources() -> tuple[object, object]:
    from phydrax.geometry.brep._intersection import intersect_surface_regions
    from phydrax.geometry.brep._intersection_curve import SurfaceRegion
    from phydrax.geometry.brep._patches import CylinderPatch

    large = CylinderPatch((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), 2.0)
    small = CylinderPatch((0, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0), 1.0)
    region = np.asarray(((0.0, -3.0), (2 * np.pi, 3.0)))
    result = intersect_surface_regions(
        SurfaceRegion(large, region), SurfaceRegion(small, region)
    )
    assert result.complete and result.curves
    return large, result.curves[0]


def test_chart_green_programs_match_general_route_across_charts() -> None:
    from phydrax.geometry.brep._intersection_curve import IntersectionCurve
    from phydrax.geometry.brep._measure import _green_strip_program
    from phydrax.geometry.brep._patches import CylinderPatch

    patch, curve = _orthogonal_green_sources()
    assert isinstance(patch, CylinderPatch) and isinstance(curve, IntersectionCurve)
    pcurve = curve.p_curve("first")
    for chart in range(curve.num_charts):
        low = np.asarray(((chart + 0.2,), (chart + 0.4,)))
        high = np.asarray(((chart + 0.3,), (chart + 0.5,)))
        reference = _green_strip_program(
            patch, pcurve, 0.0, chart=chart, cylinder=True, parameterized_chart=False
        )
        actual = _green_strip_program(patch, pcurve, 0.0, chart=chart, cylinder=True)
        for expected, value in zip(
            reference.evaluate(low, high), actual.evaluate(low, high), strict=True
        ):
            assert np.array_equal(expected.view(np.uint64), value.view(np.uint64))


def test_chart_green_programs_keep_curve_structures_distinct() -> None:
    from phydrax.geometry.brep._intersection_curve import (
        IntersectionCurve,
        IntersectionPCurve,
    )
    from phydrax.geometry.brep._measure import _green_strip_program
    from phydrax.geometry.brep._patches import CylinderPatch

    patch, curve = _orthogonal_green_sources()
    assert isinstance(patch, CylinderPatch) and isinstance(curve, IntersectionCurve)
    for side in ("first", "second"):
        for reversed_source in (False, True):
            pcurve = IntersectionPCurve(curve, side, reversed=reversed_source)
            for chart in (0, curve.num_charts - 1):
                parameter = chart + 0.375
                if reversed_source:
                    parameter = curve.num_charts - parameter
                box = np.asarray(((parameter,),))
                reference = _green_strip_program(
                    patch,
                    pcurve,
                    0.0,
                    chart=chart,
                    cylinder=True,
                    parameterized_chart=False,
                )
                actual = _green_strip_program(
                    patch, pcurve, 0.0, chart=chart, cylinder=True
                )
                for expected, value in zip(
                    reference.evaluate(box, box), actual.evaluate(box, box), strict=True
                ):
                    assert np.array_equal(expected.view(np.uint64), value.view(np.uint64))


def test_chart_green_programs_keep_origins_distinct() -> None:
    from phydrax.geometry.brep._intersection_curve import IntersectionCurve
    from phydrax.geometry.brep._measure import _green_strip_program
    from phydrax.geometry.brep._patches import CylinderPatch

    patch, curve = _orthogonal_green_sources()
    assert isinstance(patch, CylinderPatch) and isinstance(curve, IntersectionCurve)
    pcurve = curve.p_curve("first")
    for chart, origin in ((0, 0.0), (1, 0.75), (2, -0.0)):
        low = np.asarray(((chart + 0.2,),))
        high = np.asarray(((chart + 0.3,),))
        reference = _green_strip_program(
            patch, pcurve, origin, chart=chart, cylinder=True, parameterized_chart=False
        )
        actual = _green_strip_program(patch, pcurve, origin, chart=chart, cylinder=True)
        for expected, value in zip(
            reference.evaluate(low, high), actual.evaluate(low, high), strict=True
        ):
            assert np.array_equal(expected.view(np.uint64), value.view(np.uint64))


def test_chart_green_program_owner_does_not_outlive_operation(tmp_path: Path) -> None:
    import gc
    import weakref

    from phydrax.geometry.brep._intersection_curve import IntersectionPCurve
    from phydrax.geometry.brep._measure import source_shell_volume_sign
    from tools.meshing_qualification.scenarios.native_cad_profiles import _quadric_case

    def operation() -> weakref.ReferenceType[IntersectionPCurve]:
        model, _, _, _ = _quadric_case("iges", tmp_path)
        geometry = model.geometry
        faces = geometry.shell_faces[0]
        signs = np.asarray(model.orientation, dtype=np.float64).copy()
        for face, orientation in zip(faces, geometry.shell_orientations[0], strict=True):
            signs[face] *= orientation
        curve = next(
            curve for curve in geometry.pcurves if isinstance(curve, IntersectionPCurve)
        )
        reference = weakref.ref(curve)
        bounds = np.asarray(model.parameter_bounds, dtype=np.float64)
        source_shell_volume_sign(
            geometry, model.patches, bounds, model.trim_domains, signs, faces
        )
        return reference

    reference = operation()
    gc.collect()
    assert reference() is None


def test_fresh_sources_reuse_shared_strip_programs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections import OrderedDict
    from typing import Any

    from jax import Array

    from phydrax.geometry._interval_enclosure import PreparedIntervalFunction
    from phydrax.geometry.brep import _measure
    from phydrax.geometry.brep._measure import _StripLayout

    prepare = _measure.prepare_interval_function
    prepared: list[int] = []

    def counted(
        function: Callable[[Array], Array], dimension: int, /, **options: Any
    ) -> PreparedIntervalFunction:
        prepared.append(dimension)
        return prepare(function, dimension, **options)

    programs: OrderedDict[_StripLayout, PreparedIntervalFunction] = OrderedDict()
    monkeypatch.setattr(_measure, "_STRIP_PROGRAMS", programs)
    monkeypatch.setattr(_measure, "prepare_interval_function", counted)
    contract = SpatialCoordinateContract.si()
    cold = brep_mass_properties(
        brep_cylinder(0.5, 1.0, coordinate_contract=contract), relative_tolerance=1e-6
    )
    cold_count, shared = len(prepared), len(programs)
    # The side face's line strips read only their layout and bound inputs.
    assert shared > 0
    prepared.clear()
    warm = brep_mass_properties(
        brep_cylinder(0.5, 1.0, coordinate_contract=contract), relative_tolerance=1e-6
    )
    # A fresh source of the same carrier structure prepares no shared program
    # again and reaches a bitwise identical enclosure.
    assert len(programs) == shared
    assert len(prepared) == cold_count - shared
    assert warm.status == cold.status == ("certified",)
    assert np.array_equal(
        warm.reached_enclosures.view(np.uint64), cold.reached_enclosures.view(np.uint64)
    )


def test_chart_green_program_native_unavailable_refusal_is_unchanged(
    tmp_path: Path,
) -> None:
    import os
    import pickle
    import subprocess
    import sys

    from phydrax.geometry.brep._intersection_curve import IntersectionCurve
    from phydrax.geometry.brep._patches import CylinderPatch

    patch, curve = _orthogonal_green_sources()
    assert isinstance(patch, CylinderPatch) and isinstance(curve, IntersectionCurve)
    capture = tmp_path / "chart.pickle"
    with capture.open("wb") as handle:
        pickle.dump((patch, curve.p_curve("first")), handle)
    script = """
import pickle
import sys
import numpy as np
from phydrax.geometry._interval_enclosure import IntervalExtensionError
from phydrax.geometry.brep._measure import _green_strip_program
with open(sys.argv[1], "rb") as handle:
    patch, curve = pickle.load(handle)
box = np.asarray(((0.25,),), dtype=np.float64)
messages = []
for parameterized in (False, True):
    program = _green_strip_program(
        patch, curve, 0.0, chart=0, cylinder=True, parameterized_chart=parameterized
    )
    try:
        program.evaluate(box, box)
    except IntervalExtensionError as error:
        messages.append(str(error))
assert messages == [
    "the rigorous cos enclosure requires the native meshcore library.",
    "the rigorous cos enclosure requires the native meshcore library.",
]
"""
    environment = os.environ.copy()
    environment["PHYDRAX_MESHCORE_LIBRARY"] = str(tmp_path / "missing.dylib")
    subprocess.run(
        (sys.executable, "-c", script, str(capture)),
        check=True,
        env=environment,
        capture_output=True,
        text=True,
    )
