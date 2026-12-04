// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Layer 1 (phx_cadcore) OCCT .brep text V1/V2/V3 lexical scanner, parser,
// topology analyzer, and deterministic serializer.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "phx_mesh_io.h"

namespace phx::mc::codec {

struct BrepTextDocument {
  int32_t version = 0;  // 1=V1, 2=V2, 3=V3
  int64_t derived_polygon3d = 0;
  int64_t derived_polygon_on_tri = 0;
  int64_t derived_triangulations = 0;
  std::vector<phx_mc_brep_text_location_row> locations;
  std::vector<phx_mc_brep_text_loc_factor_row> location_factors;
  std::vector<phx_mc_brep_text_curve_row> curves2d;
  std::vector<phx_mc_brep_text_curve_row> curves3d;
  std::vector<phx_mc_brep_text_curve_row> swept_curves;
  std::vector<phx_mc_brep_text_curve_wrapper_row> curve_wrappers;
  std::vector<phx_mc_brep_text_surface_row> surfaces;
  std::vector<phx_mc_brep_text_surface_wrapper_row> surface_wrappers;
  std::vector<double> real_arena;
  std::vector<int32_t> int_arena;
  std::vector<phx_mc_brep_text_tshape_row> tshapes;
  std::vector<phx_mc_brep_text_rep_row> reps;
  std::vector<phx_mc_brep_text_ref_row> children;
  int32_t root_orientation = 0;
  int64_t root_number = 0;
  int64_t root_location = 0;
};

struct BrepTextParseError {
  int32_t kind = PHX_MC_IO_ERR_NONE;
  int64_t byte_offset = 0;
  std::string entity;
  std::string message;
};

bool parse_brep_text(const char* data, int64_t length, BrepTextDocument& doc,
                     BrepTextParseError& err);

bool analyze_brep_text_topology(const BrepTextDocument& doc, std::vector<uint8_t>& out_reachable,
                                std::vector<uint8_t>& out_free_shape);

int32_t serialize_brep_text(const phx_mc_brep_text_serialize_request& request, std::string& out);

}  // namespace phx::mc::codec
