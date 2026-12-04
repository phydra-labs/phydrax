//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Unit and malformed-input fuzz tests for Layer 1 OCCT .brep text V1/V2/V3 codec.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "check.hpp"
#include "phx_mesh_io.h"

namespace {

std::string make_minimal_v1_brep() {
  return "DBRep_DrawableShape\n"
         "\n"
         "CASCADE Topology V1, (c) Matra-Datavision\n"
         "Locations 2\n"
         "1\n"
         "              1               0               0               2 \n"
         "              0               1               0               3 \n"
         "              0               0               1               4 \n"
         "2  1 2 0\n"
         "Curve2ds 2\n"
         "1 0 0 1 0 \n"
         "8 0 1 1 0 0 0 1 \n"
         "Curves 3\n"
         "1 0 0 0 1 0 0 \n"
         "2 0 0 0 0 0 1 1 0 0 0 1 0 2.5 \n"
         "9 0.25 0 0 1 8 0 1 1 0 0 0 1 0 0 \n"
         "Polygon3D 1\n"
         "2 0 0.01\n"
         "0 0 0 1 0 0 \n"
         "PolygonOnTriangulations 0\n"
         "Surfaces 2\n"
         "1 0 0 0 0 0 1 1 0 0 0 1 0 \n"
         "10 0 1 0 2 11 0.5 2 0 0 0 0 0 1 1 0 0 0 1 0 1.5 \n"
         "Triangulations 0\n"
         "\n"
         "TShapes 4\n"
         "Ve\n"
         "1e-07\n"
         "0 0 0\n"
         "0 0\n"
         "\n"
         "0101101\n"
         "*\n"
         "Ve\n"
         "1e-07\n"
         "1 0 0\n"
         "0 0\n"
         "\n"
         "0101101\n"
         "*\n"
         "Ed\n"
         " 1e-07 1 1 0\n"
         "1  1 0 0 1\n"
         "2  1 1 0 0 1\n"
         "0\n"
         "\n"
         "0101000\n"
         "+4 0 -3 0 *\n"
         "Wi\n"
         "\n"
         "0101000\n"
         "+2 1 *\n"
         "\n"
         "+1 0\n";
}

std::string make_bspline_v3_brep() {
  return "DBRep_DrawableShape\n"
         "\n"
         "CASCADE Topology V3, (c) Open Cascade\n"
         "Locations 0\n"
         "Curve2ds 0\n"
         "Curves 2\n"
         "6 0 1 0 0 0 1 0 0 \n"
         "7 1 0 1 2 2 0 0 0 1 1 0 0 1 0 2 1 2 \n"
         "Polygon3D 0\n"
         "PolygonOnTriangulations 0\n"
         "Surfaces 4\n"
         "8 0 0 1 1 0 0 0 1 0 0 0 1 0 1 1 0 \n"
         "9 0 0 0 0 1 1 2 2 2 2 0 0 0 0 1 0 1 0 0 1 1 0 0 2 1 2 0 2 1 2 \n"
         "6 0 0 1 1 0 0 0 1 0 0 \n"
         "7 0 0 0 0 0 1 1 1 0 0 0 0 1 \n"
         "Triangulations 0\n"
         "\n"
         "TShapes 2\n"
         "Ve\n"
         "1e-06\n"
         "0 0 0\n"
         "0 0\n"
         "\n"
         "0101101\n"
         "*\n"
         "Fa\n"
         "0 1e-06 1 0\n"
         "\n"
         "0101000\n"
         "*\n"
         "\n"
         "+1 0\n";
}

void test_parse_v1_and_topology() {
  const std::string text = make_minimal_v1_brep();
  phx_mc_brep_text_doc* doc = nullptr;
  phx_mc_brep_text_summary summary{};
  PHX_CHECK(phx_mc_brep_text_parse(text.data(), static_cast<int64_t>(text.size()), &doc,
                                   &summary) == PHX_MC_OK);
  PHX_CHECK(doc != nullptr);
  PHX_CHECK(summary.error_kind == PHX_MC_IO_ERR_NONE);
  PHX_CHECK(summary.version == 1);
  PHX_CHECK(summary.derived_polygon3d == 1);
  PHX_CHECK(summary.location_count == 2);
  PHX_CHECK(summary.location_factor_count == 1);
  PHX_CHECK(summary.curve2d_count == 2);
  PHX_CHECK(summary.curve3d_count == 3);
  PHX_CHECK(summary.surface_count == 2);
  PHX_CHECK(summary.tshape_count == 4);
  PHX_CHECK(summary.rep_count == 2);
  PHX_CHECK(summary.child_count == 3);
  PHX_CHECK(summary.root_orientation == 0);
  PHX_CHECK(summary.root_number == 1);
  PHX_CHECK(summary.root_location == 0);

  std::vector<phx_mc_brep_text_location_row> locations(
      static_cast<std::size_t>(summary.location_count));
  std::vector<phx_mc_brep_text_loc_factor_row> loc_factors(
      static_cast<std::size_t>(summary.location_factor_count));
  std::vector<phx_mc_brep_text_curve_row> c2d(static_cast<std::size_t>(summary.curve2d_count));
  std::vector<phx_mc_brep_text_curve_row> c3d(static_cast<std::size_t>(summary.curve3d_count));
  std::vector<phx_mc_brep_text_curve_row> swept(
      static_cast<std::size_t>(summary.swept_curve_count + 1));
  std::vector<phx_mc_brep_text_curve_wrapper_row> cwrap(
      static_cast<std::size_t>(summary.curve_wrapper_count));
  std::vector<phx_mc_brep_text_surface_row> surfs(static_cast<std::size_t>(summary.surface_count));
  std::vector<phx_mc_brep_text_surface_wrapper_row> swrap(
      static_cast<std::size_t>(summary.surface_wrapper_count));
  std::vector<double> reals(static_cast<std::size_t>(summary.real_arena_count));
  std::vector<int32_t> ints(static_cast<std::size_t>(summary.int_arena_count + 1));
  std::vector<phx_mc_brep_text_tshape_row> tshapes(static_cast<std::size_t>(summary.tshape_count));
  std::vector<phx_mc_brep_text_rep_row> reps(static_cast<std::size_t>(summary.rep_count));
  std::vector<phx_mc_brep_text_ref_row> children(static_cast<std::size_t>(summary.child_count));

  phx_mc_brep_text_export_arrays arrays{};
  arrays.location_capacity = summary.location_count;
  arrays.locations = locations.data();
  arrays.location_factor_capacity = summary.location_factor_count;
  arrays.location_factors = loc_factors.data();
  arrays.curve2d_capacity = summary.curve2d_count;
  arrays.curves2d = c2d.data();
  arrays.curve3d_capacity = summary.curve3d_count;
  arrays.curves3d = c3d.data();
  arrays.swept_curve_capacity = static_cast<int64_t>(swept.size());
  arrays.swept_curves = swept.data();
  arrays.curve_wrapper_capacity = summary.curve_wrapper_count;
  arrays.curve_wrappers = cwrap.data();
  arrays.surface_capacity = summary.surface_count;
  arrays.surfaces = surfs.data();
  arrays.surface_wrapper_capacity = summary.surface_wrapper_count;
  arrays.surface_wrappers = swrap.data();
  arrays.real_arena_capacity = summary.real_arena_count;
  arrays.real_arena = reals.data();
  arrays.int_arena_capacity = static_cast<int64_t>(ints.size());
  arrays.int_arena = ints.data();
  arrays.tshape_capacity = summary.tshape_count;
  arrays.tshapes = tshapes.data();
  arrays.rep_capacity = summary.rep_count;
  arrays.reps = reps.data();
  arrays.child_capacity = summary.child_count;
  arrays.children = children.data();

  PHX_CHECK(phx_mc_brep_text_export(doc, &arrays) == PHX_MC_OK);
  PHX_CHECK(locations[0].kind == 1);
  PHX_CHECK(std::abs(locations[0].matrix[3] - 2.0) < 1e-12);
  PHX_CHECK(locations[1].kind == 2);
  PHX_CHECK(loc_factors[0].factor_index == 1);
  PHX_CHECK(loc_factors[0].power == 2);
  PHX_CHECK(c3d[2].kind == 1);
  PHX_CHECK(c3d[2].wrapper_count == 2);
  PHX_CHECK(cwrap[static_cast<std::size_t>(c3d[2].wrapper_offset)].kind == 9);
  PHX_CHECK(cwrap[static_cast<std::size_t>(c3d[2].wrapper_offset + 1)].kind == 8);
  PHX_CHECK(surfs[1].kind == 2);
  PHX_CHECK(surfs[1].wrapper_count == 2);

  // TShapes are numbered N..1: Ve(4), Ve(3), Ed(2), Wi(1).
  PHX_CHECK(tshapes[0].number == 4);
  PHX_CHECK(tshapes[3].number == 1);

  std::vector<uint8_t> reachable(4, 0);
  std::vector<uint8_t> free_shape(4, 0);
  PHX_CHECK(phx_mc_brep_text_analyze_topology(doc, 4, reachable.data(), free_shape.data()) ==
            PHX_MC_OK);
  for (int i = 0; i < 4; ++i) {
    PHX_CHECK(reachable[static_cast<std::size_t>(i)] == 1);
    PHX_CHECK(free_shape[static_cast<std::size_t>(i)] == 1);  // No Solid, so all are free shapes.
  }

  phx_mc_brep_text_free(doc);
}

void test_parse_v3_bspline_and_swept() {
  const std::string text = make_bspline_v3_brep();
  phx_mc_brep_text_doc* doc = nullptr;
  phx_mc_brep_text_summary summary{};
  PHX_CHECK(phx_mc_brep_text_parse(text.data(), static_cast<int64_t>(text.size()), &doc,
                                   &summary) == PHX_MC_OK);
  PHX_CHECK(summary.error_kind == PHX_MC_IO_ERR_NONE);
  PHX_CHECK(summary.version == 3);
  PHX_CHECK(summary.curve3d_count == 2);
  PHX_CHECK(summary.surface_count == 4);
  PHX_CHECK(summary.swept_curve_count == 2);
  PHX_CHECK(summary.tshape_count == 2);
  phx_mc_brep_text_free(doc);
}

void test_serialize_and_reparse_roundtrip() {
  const std::string c3d0 = "1 0 0 0 1 0 0 ";
  const std::vector<int64_t> c3d_off = {0, static_cast<int64_t>(c3d0.size())};
  const std::vector<int64_t> empty_off = {0};

  // Records in write order: Ve (idx 0 -> #2), Ed (idx 1 -> #1).
  const std::string g0 = "1e-07\n0 0 0\n0 0";
  const std::string g1 = " 1e-07 1 1 0\n1  1 0 0 1\n0";
  const std::string geom_all = g0 + g1;
  const std::vector<int64_t> geom_off = {0, static_cast<int64_t>(g0.size()),
                                         static_cast<int64_t>(geom_all.size())};
  const std::vector<int32_t> kinds = {0, 1};
  const std::string flags = "01011010101000";
  const std::vector<int64_t> child_off = {0, 0, 1};
  const std::vector<int32_t> child_ori = {0};
  const std::vector<int64_t> child_rec = {0};
  const std::vector<int64_t> child_loc = {0};

  phx_mc_brep_text_serialize_request req{};
  req.version = 1;
  req.root_orientation = 0;
  req.root_record_index = 1;
  req.root_location = 0;
  req.location_count = 0;
  req.location_offsets = empty_off.data();
  req.curve2d_count = 0;
  req.curve2d_offsets = empty_off.data();
  req.curve3d_count = 1;
  req.curve3d_offsets = c3d_off.data();
  req.curve3d_bytes = c3d0.data();
  req.surface_count = 0;
  req.surface_offsets = empty_off.data();
  req.record_count = 2;
  req.record_kinds = kinds.data();
  req.record_geom_offsets = geom_off.data();
  req.record_geom_bytes = geom_all.data();
  req.record_flags_7 = flags.data();
  req.record_child_offsets = child_off.data();
  req.child_orientations = child_ori.data();
  req.child_record_indices = child_rec.data();
  req.child_locations = child_loc.data();

  phx_mc_brep_text_bytes* out_bytes = nullptr;
  PHX_CHECK(phx_mc_brep_text_serialize(&req, &out_bytes) == PHX_MC_OK);
  PHX_CHECK(out_bytes != nullptr);
  const int64_t sz = phx_mc_brep_text_bytes_size(out_bytes);
  PHX_CHECK(sz > 0);
  std::string serialized(static_cast<std::size_t>(sz), '\0');
  PHX_CHECK(phx_mc_brep_text_bytes_copy(out_bytes, sz, serialized.data()) == PHX_MC_OK);
  phx_mc_brep_text_bytes_free(out_bytes);

  // Re-parse serialized bytes and verify structure.
  phx_mc_brep_text_doc* doc = nullptr;
  phx_mc_brep_text_summary summary{};
  PHX_CHECK(phx_mc_brep_text_parse(serialized.data(), sz, &doc, &summary) == PHX_MC_OK);
  PHX_CHECK(summary.error_kind == PHX_MC_IO_ERR_NONE);
  PHX_CHECK(summary.curve3d_count == 1);
  PHX_CHECK(summary.tshape_count == 2);
  PHX_CHECK(summary.root_number == 1);
  phx_mc_brep_text_free(doc);
}

void test_malformed_and_overflow_refusals() {
  const std::vector<std::pair<std::string, int32_t>> cases = {
      {"", PHX_MC_IO_ERR_MALFORMED},
      {"NotABRepHeader\n", PHX_MC_IO_ERR_MALFORMED},
      {"DBRep_DrawableShape\nCASCADE Topology V9, (c) Open Cascade\n", PHX_MC_IO_ERR_MALFORMED},
      // Huge count overflow attack.
      {"DBRep_DrawableShape\nCASCADE Topology V1, (c) Matra-Datavision\n"
       "Locations 99999999999999\n",
       PHX_MC_IO_ERR_MALFORMED},
      // Non-finite real.
      {"DBRep_DrawableShape\nCASCADE Topology V1, (c) Matra-Datavision\n"
       "Locations 0\nCurve2ds 0\nCurves 1\n1 nan 0 0 1 0 0\n",
       PHX_MC_IO_ERR_MALFORMED},
      // Negative tolerance on Ve.
      {"DBRep_DrawableShape\nCASCADE Topology V1, (c) Matra-Datavision\n"
       "Locations 0\nCurve2ds 0\nCurves 0\nPolygon3D 0\n"
       "PolygonOnTriangulations 0\nSurfaces 0\nTriangulations 0\n"
       "TShapes 1\nVe\n-1e-05\n0 0 0\n0 0\n0101101\n*\n+1 0\n",
       PHX_MC_IO_ERR_MALFORMED},
      // Bad 7-char flags.
      {"DBRep_DrawableShape\nCASCADE Topology V1, (c) Matra-Datavision\n"
       "Locations 0\nCurve2ds 0\nCurves 0\nPolygon3D 0\n"
       "PolygonOnTriangulations 0\nSurfaces 0\nTriangulations 0\n"
       "TShapes 1\nVe\n1e-05\n0 0 0\n0 0\n0101102\n*\n+1 0\n",
       PHX_MC_IO_ERR_MALFORMED},
      // Dangling child reference.
      {"DBRep_DrawableShape\nCASCADE Topology V1, (c) Matra-Datavision\n"
       "Locations 0\nCurve2ds 0\nCurves 0\nPolygon3D 0\n"
       "PolygonOnTriangulations 0\nSurfaces 0\nTriangulations 0\n"
       "TShapes 1\nCo\n0101000\n+99 0 *\n+1 0\n",
       PHX_MC_IO_ERR_DANGLING_REF},
      // Self-cyclic TShape reference.
      {"DBRep_DrawableShape\nCASCADE Topology V1, (c) Matra-Datavision\n"
       "Locations 0\nCurve2ds 0\nCurves 0\nPolygon3D 0\n"
       "PolygonOnTriangulations 0\nSurfaces 0\nTriangulations 0\n"
       "TShapes 1\nCo\n0101000\n+1 0 *\n+1 0\n",
       PHX_MC_IO_ERR_CYCLIC_REF},
      // Self-referencing composed location (dangling-reference in OCCT BRep).
      {"DBRep_DrawableShape\nCASCADE Topology V1, (c) Matra-Datavision\n"
       "Locations 1\n2 1 1 0\nCurve2ds 0\nCurves 0\nPolygon3D 0\n"
       "PolygonOnTriangulations 0\nSurfaces 0\nTriangulations 0\n"
       "TShapes 1\nVe\n1e-05\n0 0 0\n0 0\n0101101\n*\n+1 0\n",
       PHX_MC_IO_ERR_DANGLING_REF},
      // Trailing tokens after root.
      {"DBRep_DrawableShape\nCASCADE Topology V1, (c) Matra-Datavision\n"
       "Locations 0\nCurve2ds 0\nCurves 0\nPolygon3D 0\n"
       "PolygonOnTriangulations 0\nSurfaces 0\nTriangulations 0\n"
       "TShapes 1\nVe\n1e-05\n0 0 0\n0 0\n0101101\n*\n+1 0 extra\n",
       PHX_MC_IO_ERR_MALFORMED},
  };

  for (const auto& [payload, expected_err] : cases) {
    phx_mc_brep_text_doc* doc = nullptr;
    phx_mc_brep_text_summary summary{};
    PHX_CHECK(phx_mc_brep_text_parse(payload.data(), static_cast<int64_t>(payload.size()), &doc,
                                     &summary) == PHX_MC_INVALID_INPUT);
    PHX_CHECK(doc != nullptr);
    PHX_CHECK(summary.error_kind == expected_err);
    PHX_CHECK(summary.error_message_length > 0);
    std::string entity(static_cast<std::size_t>(summary.error_entity_length + 1), '\0');
    std::string msg(static_cast<std::size_t>(summary.error_message_length + 1), '\0');
    PHX_CHECK(phx_mc_brep_text_error_detail(doc, static_cast<int64_t>(entity.size()), entity.data(),
                                            static_cast<int64_t>(msg.size()),
                                            msg.data()) == PHX_MC_OK);
    phx_mc_brep_text_free(doc);
  }

  // Deeply nested curve wrappers (200 levels) must parse iteratively without stack overflow.
  std::string deep =
      "DBRep_DrawableShape\nCASCADE Topology V1, (c) Matra-Datavision\n"
      "Locations 0\nCurve2ds 0\nCurves 1\n";
  for (int i = 0; i < 200; ++i) {
    deep += "8 0 1 ";
  }
  deep +=
      "1 0 0 0 1 0 0\nPolygon3D 0\nPolygonOnTriangulations 0\nSurfaces 0\n"
      "Triangulations 0\nTShapes 1\nVe\n1e-05\n0 0 0\n0 0\n0101101\n*\n+1 0\n";
  phx_mc_brep_text_doc* doc = nullptr;
  phx_mc_brep_text_summary summary{};
  PHX_CHECK(phx_mc_brep_text_parse(deep.data(), static_cast<int64_t>(deep.size()), &doc,
                                   &summary) == PHX_MC_OK);
  PHX_CHECK(summary.error_kind == PHX_MC_IO_ERR_NONE);
  PHX_CHECK(summary.curve_wrapper_count == 200);
  phx_mc_brep_text_free(doc);
}

void test_serialize_nonmonotonic_offsets_and_real_error_offset() {
  // 1. Non-monotonic record_child_offsets with null child buffers must refuse before deref.
  const std::vector<int64_t> empty_off = {0};
  const std::string g0 = "1e-07\n0 0 0\n0 0";
  const std::string g1 = "1e-07\n1 0 0\n0 0";
  const std::string geom_all = g0 + g1;
  const std::vector<int64_t> geom_off = {0, static_cast<int64_t>(g0.size()),
                                         static_cast<int64_t>(geom_all.size())};
  const std::vector<int32_t> kinds = {0, 0};
  const std::string flags = "01011010101101";
  const std::vector<int64_t> bad_child_off = {0, 2, 0};

  phx_mc_brep_text_serialize_request req{};
  req.version = 1;
  req.root_orientation = 0;
  req.root_record_index = 1;
  req.root_location = 0;
  req.location_count = 0;
  req.location_offsets = empty_off.data();
  req.curve2d_count = 0;
  req.curve2d_offsets = empty_off.data();
  req.curve3d_count = 0;
  req.curve3d_offsets = empty_off.data();
  req.surface_count = 0;
  req.surface_offsets = empty_off.data();
  req.record_count = 2;
  req.record_kinds = kinds.data();
  req.record_geom_offsets = geom_off.data();
  req.record_geom_bytes = geom_all.data();
  req.record_flags_7 = flags.data();
  req.record_child_offsets = bad_child_off.data();
  req.child_orientations = nullptr;
  req.child_record_indices = nullptr;
  req.child_locations = nullptr;

  phx_mc_brep_text_bytes* out_bytes = nullptr;
  PHX_CHECK(phx_mc_brep_text_serialize(&req, &out_bytes) == PHX_MC_INVALID_INPUT);
  PHX_CHECK(out_bytes == nullptr);

  // 2. Overflowing real token must report error_byte_offset at token start (tok_start), not end.
  const std::string overflow_brep =
      "DBRep_DrawableShape\nCASCADE Topology V1, (c) Matra-Datavision\n"
      "Locations 0\nCurve2ds 0\nCurves 1\n1   1e999 0 0 1 0 0\n";
  const auto expected_offset = static_cast<int64_t>(overflow_brep.find("1e999"));
  phx_mc_brep_text_doc* doc = nullptr;
  phx_mc_brep_text_summary summary{};
  PHX_CHECK(phx_mc_brep_text_parse(overflow_brep.data(), static_cast<int64_t>(overflow_brep.size()),
                                   &doc, &summary) == PHX_MC_INVALID_INPUT);
  PHX_CHECK(doc != nullptr);
  PHX_CHECK(summary.error_kind == PHX_MC_IO_ERR_MALFORMED);
  PHX_CHECK(summary.error_byte_offset == expected_offset);
  phx_mc_brep_text_free(doc);
}

}  // namespace

int main() {
  test_parse_v1_and_topology();
  test_parse_v3_bspline_and_swept();
  test_serialize_and_reparse_roundtrip();
  test_malformed_and_overflow_refusals();
  test_serialize_nonmonotonic_offsets_and_real_error_offset();
  return phx::mc::test::finish("test_brep_text_codec");
}
