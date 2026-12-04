//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Unit and malformed-input fuzz tests for Layer 2 mesh, surface, VTK,
// OpenFOAM, Gmsh, polyhedral orientation/lookup, and Urban GIS codecs.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "check.hpp"
#include "phx_mesh_io.h"

namespace {

template <typename T>
void append_le(std::string& out, T value) {
  char buf[sizeof(T)];
  std::memcpy(buf, &value, sizeof(T));
  out.append(buf, sizeof(T));
}

template <typename T>
void append_be(std::string& out, T value) {
  char buf[sizeof(T)];
  std::memcpy(buf, &value, sizeof(T));
  for (std::size_t i = 0; i < sizeof(T) / 2; ++i) {
    std::swap(buf[i], buf[sizeof(T) - 1 - i]);
  }
  out.append(buf, sizeof(T));
}

void test_polyhedral_orientation_and_lookup() {
  // Unit cube [0,1]^3 with intentionally mixed face winding.
  const std::vector<double> coords = {
      0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0,
      0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0,
  };
  const std::vector<int64_t> cell_face_off = {0, 6};
  const std::vector<int64_t> face_vert_off = {0, 4, 8, 12, 16, 20, 24};
  // Deliberately inverted/mixed orientations on several faces.
  const std::vector<int32_t> face_verts = {
      0, 1, 2, 3,  // bottom (inward)
      4, 5, 6, 7,  // top (outward)
      0, 1, 5, 4,  // front (outward)
      2, 6, 7, 3,  // back (inward)
      1, 2, 6, 5,  // right (outward)
      0, 3, 7, 4,  // left (inward)
  };
  std::vector<int8_t> flips(6, 0);
  std::vector<int32_t> oriented(24, -1);
  PHX_CHECK(phx_mc_orient_polyhedra_batch(8, coords.data(), 1, cell_face_off.data(), 6,
                                          face_vert_off.data(), face_verts.data(), flips.data(),
                                          oriented.data()) == PHX_MC_OK);
  double vol6 = 0.0;
  PHX_CHECK(phx_mc_polyhedra_signed_volumes6(8, coords.data(), 1, cell_face_off.data(), 6,
                                             face_vert_off.data(), oriented.data(),
                                             &vol6) == PHX_MC_OK);
  // 6 * volume of unit cube = 6.0.
  PHX_CHECK(std::abs(vol6 - 6.0) < 1e-12);

  // Facet lookup mode 0 (sorted vertex set) and mode 1 (undirected cycle).
  const std::vector<int64_t> hay_off = {0, 4, 8};
  const std::vector<int32_t> hay_v = {0, 1, 2, 3, 4, 5, 6, 7};
  const std::vector<int64_t> hay_ids = {101, 202};
  const std::vector<int64_t> q_off = {0, 4, 8, 12};
  // Query 0: reversed cycle of face 0; Query 1: scrambled non-cycle of face 0; Query 2: missing.
  const std::vector<int32_t> q_v = {3, 2, 1, 0, 0, 2, 1, 3, 0, 1, 4, 5};
  std::vector<int64_t> ids(3, 0);
  std::vector<int64_t> rows(3, 0);

  PHX_CHECK(phx_mc_facet_lookup_match(0, 2, hay_off.data(), hay_v.data(), hay_ids.data(), 3,
                                      q_off.data(), q_v.data(), -9, ids.data(),
                                      rows.data()) == PHX_MC_OK);
  PHX_CHECK(ids[0] == 101 && rows[0] == 0);
  PHX_CHECK(ids[1] == 101 && rows[1] == 0);
  PHX_CHECK(ids[2] == -9 && rows[2] == -1);

  PHX_CHECK(phx_mc_facet_lookup_match(1, 2, hay_off.data(), hay_v.data(), hay_ids.data(), 3,
                                      q_off.data(), q_v.data(), -9, ids.data(),
                                      rows.data()) == PHX_MC_OK);
  PHX_CHECK(ids[0] == 101);  // reversed cycle still matches
  PHX_CHECK(ids[1] == -9);   // diagonal bowtie is NOT the same cycle
  PHX_CHECK(ids[2] == -9);
}

void test_openfoam_codecs() {
  const std::string pts_ascii =
      "/* C-style header comment */\n"
      "FoamFile { version 2.0; format ascii; class vectorField; object points; }\n"
      "// line comment\n"
      "3\n(\n(0 0 0)\n(1.5 -2.25 3.0)\n(4 5 6)\n)\n";
  phx_mc_of_result* res = nullptr;
  phx_mc_of_summary summary{};
  PHX_CHECK(phx_mc_of_parse_points(pts_ascii.data(), static_cast<int64_t>(pts_ascii.size()), 100,
                                   &res, &summary) == PHX_MC_OK);
  PHX_CHECK(summary.error_kind == PHX_MC_IO_ERR_NONE);
  PHX_CHECK(summary.point_count == 3);
  std::vector<double> pts(9, 0.0);
  PHX_CHECK(phx_mc_of_export_points(res, 3, pts.data()) == PHX_MC_OK);
  PHX_CHECK(std::abs(pts[3] - 1.5) < 1e-12 && std::abs(pts[4] - (-2.25)) < 1e-12);
  phx_mc_of_free(res);

  // Encode ASCII points and re-parse with FoamFile header.
  phx_mc_io_bytes* enc_pts = nullptr;
  PHX_CHECK(phx_mc_of_encode_ascii_points(3, pts.data(), &enc_pts) == PHX_MC_OK);
  const int64_t enc_len = phx_mc_io_bytes_size(enc_pts);
  std::string enc_str(static_cast<std::size_t>(enc_len), '\0');
  PHX_CHECK(phx_mc_io_bytes_copy(enc_pts, enc_len, enc_str.data()) == PHX_MC_OK);
  phx_mc_io_bytes_free(enc_pts);
  const std::string enc_with_hdr =
      "FoamFile { version 2.0; format ascii; class vectorField; object points; }\n" + enc_str;
  PHX_CHECK(phx_mc_of_parse_points(enc_with_hdr.data(), static_cast<int64_t>(enc_with_hdr.size()),
                                   100, &res, &summary) == PHX_MC_OK);
  PHX_CHECK(summary.error_kind == PHX_MC_IO_ERR_NONE && summary.point_count == 3);
  phx_mc_of_free(res);

  // Binary faces + boundary parsing.
  std::string faces_bin =
      "FoamFile { version 2.0; format binary; class faceList; object faces; }\n"
      "3\n(";
  append_le<int32_t>(faces_bin, 0);
  append_le<int32_t>(faces_bin, 3);
  append_le<int32_t>(faces_bin, 7);
  faces_bin += ")\n7\n(";
  for (int32_t v : {0, 1, 2, 0, 2, 3, 4}) {
    append_le<int32_t>(faces_bin, v);
  }
  faces_bin += ")\n";
  PHX_CHECK(phx_mc_of_parse_faces(faces_bin.data(), static_cast<int64_t>(faces_bin.size()), 100,
                                  &res, &summary) == PHX_MC_OK);
  PHX_CHECK(summary.error_kind == PHX_MC_IO_ERR_NONE);
  PHX_CHECK(summary.face_count == 2 && summary.total_face_vertices == 7);
  std::vector<int64_t> foff(3, 0);
  std::vector<int32_t> fvert(7, 0);
  PHX_CHECK(phx_mc_of_export_faces(res, 3, foff.data(), 7, fvert.data()) == PHX_MC_OK);
  PHX_CHECK(foff[0] == 0 && foff[1] == 3 && foff[2] == 7 && fvert[6] == 4);
  phx_mc_of_free(res);

  // Boundary dictionary.
  const std::string bnd =
      "FoamFile { version 2.0; format ascii; class polyBoundaryMesh; object boundary; }\n"
      "1\n(\n"
      "  inlet { type patch; nFaces 4; startFace 10; inGroups 1(wall); }\n"
      ")\n";
  PHX_CHECK(phx_mc_of_parse_boundary(bnd.data(), static_cast<int64_t>(bnd.size()), &res,
                                     &summary) == PHX_MC_OK);
  PHX_CHECK(summary.error_kind == PHX_MC_IO_ERR_NONE && summary.patch_count == 1);
  std::vector<phx_mc_of_patch_row> patches(1);
  std::vector<phx_mc_of_kv_row> kvs(static_cast<std::size_t>(summary.kv_count + 1));
  std::string strings(static_cast<std::size_t>(summary.string_bytes + 1), '\0');
  PHX_CHECK(phx_mc_of_export_boundary(res, 1, patches.data(), static_cast<int64_t>(kvs.size()),
                                      kvs.data(), static_cast<int64_t>(strings.size()),
                                      strings.data()) == PHX_MC_OK);
  PHX_CHECK(patches[0].n_faces == 4 && patches[0].start_face == 10);
  phx_mc_of_free(res);

  // Malformed: unterminated comment, limit exceeded, huge count overflow.
  const std::string bad_comment = "/* unterminated";
  PHX_CHECK(phx_mc_of_parse_points(bad_comment.data(), static_cast<int64_t>(bad_comment.size()),
                                   100, &res, &summary) == PHX_MC_INVALID_INPUT);
  PHX_CHECK(summary.error_kind == PHX_MC_IO_ERR_MALFORMED);
  phx_mc_of_free(res);

  PHX_CHECK(phx_mc_of_parse_points(pts_ascii.data(), static_cast<int64_t>(pts_ascii.size()), 2,
                                   &res, &summary) == PHX_MC_INVALID_INPUT);
  PHX_CHECK(summary.error_kind == PHX_MC_IO_ERR_LIMIT);
  phx_mc_of_free(res);
}

void test_gmsh_codecs() {
  // MSH 4.1 ASCII $Nodes (1 block, 3 nodes, parametric=0).
  const std::string nodes4 =
      "1 3 1 3\n"
      "2 1 0 3\n"
      "1\n2\n3\n"
      "0 0 0\n1 0 0\n0 1 0\n";
  phx_mc_gmsh_result* res = nullptr;
  phx_mc_gmsh_summary summary{};
  PHX_CHECK(phx_mc_gmsh_parse_nodes_msh4(nodes4.data(), static_cast<int64_t>(nodes4.size()), 0, 0,
                                         100, &res, &summary) == PHX_MC_OK);
  PHX_CHECK(summary.error_kind == PHX_MC_IO_ERR_NONE && summary.node_count == 3);
  std::vector<int64_t> tags(3);
  std::vector<double> coords(9);
  PHX_CHECK(phx_mc_gmsh_export_nodes(res, 3, tags.data(), coords.data(), 0, nullptr, 0, nullptr, 0,
                                     nullptr) == PHX_MC_OK);
  PHX_CHECK(tags[0] == 1 && tags[2] == 3 && std::abs(coords[3] - 1.0) < 1e-12);
  phx_mc_gmsh_free(res);

  // MSH 4.1 binary $Elements (1 block, 1 triangle, big-endian).
  std::string elems4_be;
  append_be<uint64_t>(elems4_be, 1);  // num_blocks
  append_be<uint64_t>(elems4_be, 1);  // num_elems
  append_be<uint64_t>(elems4_be, 1);  // min_tag
  append_be<uint64_t>(elems4_be, 1);  // max_tag
  append_be<int32_t>(elems4_be, 2);   // entity_dim
  append_be<int32_t>(elems4_be, 10);  // entity_tag
  append_be<int32_t>(elems4_be, 2);   // elem_type = triangle (3 nodes)
  append_be<uint64_t>(elems4_be, 1);  // count
  append_be<uint64_t>(elems4_be, 7);  // elem tag
  append_be<uint64_t>(elems4_be, 1);
  append_be<uint64_t>(elems4_be, 2);
  append_be<uint64_t>(elems4_be, 3);
  PHX_CHECK(phx_mc_gmsh_parse_elements_msh4(elems4_be.data(),
                                            static_cast<int64_t>(elems4_be.size()), 1, 1, 100, &res,
                                            &summary) == PHX_MC_OK);
  PHX_CHECK(summary.error_kind == PHX_MC_IO_ERR_NONE && summary.total_elems == 1);
  phx_mc_gmsh_elem_block_row blk{};
  int64_t etag = 0;
  int64_t enodes[3] = {0, 0, 0};
  PHX_CHECK(phx_mc_gmsh_export_elements(res, 1, &blk, 1, &etag, 3, enodes) == PHX_MC_OK);
  PHX_CHECK(blk.entity_tag == 10 && etag == 7 && enodes[2] == 3);
  phx_mc_gmsh_free(res);

  // MSH 2.2 binary $Nodes (little-endian).
  std::string nodes2 = "2\n";
  append_le<int32_t>(nodes2, 1);
  append_le<double>(nodes2, 0.5);
  append_le<double>(nodes2, 1.5);
  append_le<double>(nodes2, 2.5);
  append_le<int32_t>(nodes2, 2);
  append_le<double>(nodes2, -1.0);
  append_le<double>(nodes2, 0.0);
  append_le<double>(nodes2, 4.0);
  PHX_CHECK(phx_mc_gmsh_parse_nodes_msh2(nodes2.data(), static_cast<int64_t>(nodes2.size()), 1, 0,
                                         100, &res, &summary) == PHX_MC_OK);
  PHX_CHECK(summary.error_kind == PHX_MC_IO_ERR_NONE && summary.node_count == 2);
  phx_mc_gmsh_free(res);

  // Truncated binary $Nodes refusal.
  std::string trunc = "1000000\nxxxx";
  PHX_CHECK(phx_mc_gmsh_parse_nodes_msh2(trunc.data(), static_cast<int64_t>(trunc.size()), 1, 0,
                                         10000000, &res, &summary) == PHX_MC_INVALID_INPUT);
  PHX_CHECK(summary.error_kind == PHX_MC_IO_ERR_MALFORMED);
  phx_mc_gmsh_free(res);
}

void test_surface_formats() {
  // ASCII STL round-trip + deduplication (including -0.0 normalization).
  const std::string stl =
      "solid unit_tri\n"
      "  facet normal 0 0 1\n"
      "    outer loop\n"
      "      vertex -0.0 0.0 0.0\n"
      "      vertex 1.0 0.0 0.0\n"
      "      vertex 0.0 1.0 0.0\n"
      "    endloop\n"
      "  endfacet\n"
      "  facet normal 0 0 1\n"
      "    outer loop\n"
      "      vertex 0.0 0.0 0.0\n"
      "      vertex 0.0 1.0 0.0\n"
      "      vertex -1.0 0.0 0.0\n"
      "    endloop\n"
      "  endfacet\n"
      "endsolid unit_tri\n";
  phx_mc_surface_io_result* res = nullptr;
  phx_mc_surface_io_summary summary{};
  PHX_CHECK(phx_mc_stl_decode_ascii(stl.data(), static_cast<int64_t>(stl.size()), &res, &summary) ==
            PHX_MC_OK);
  PHX_CHECK(summary.error_kind == PHX_MC_IO_ERR_NONE);
  PHX_CHECK(summary.point_count == 4);  // -0.0 and +0.0 welded into one vertex!
  PHX_CHECK(summary.block_count == 1 && summary.total_cell_indices == 6);
  phx_mc_surface_io_free(res);

  // Wavefront OBJ with comments, continuation, negative indices, groups.
  const std::string obj =
      "# test obj\n"
      "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
      "g quad_grp\n"
      "f 1/1/1 2/2/2 \\\n"
      "  -2 -1\n";
  PHX_CHECK(phx_mc_obj_decode(obj.data(), static_cast<int64_t>(obj.size()), &res, &summary) ==
            PHX_MC_OK);
  PHX_CHECK(summary.error_kind == PHX_MC_IO_ERR_NONE);
  PHX_CHECK(summary.point_count == 4 && summary.block_count == 1 && summary.group_count == 1);
  phx_mc_surface_io_free(res);

  // OFF decode + encode.
  const std::string off =
      "OFF\n"
      "3 1 0\n"
      "0 0 0\n1 0 0\n0 1 0\n"
      "3 0 1 2\n";
  PHX_CHECK(phx_mc_off_decode(off.data(), static_cast<int64_t>(off.size()), &res, &summary) ==
            PHX_MC_OK);
  PHX_CHECK(summary.error_kind == PHX_MC_IO_ERR_NONE && summary.point_count == 3);
  phx_mc_surface_io_free(res);

  // PLY binary face list (1 scalar + 1 list).
  std::string ply_bin;
  append_le<float>(ply_bin, 42.0F);
  append_le<uint8_t>(ply_bin, 3);
  append_le<int32_t>(ply_bin, 0);
  append_le<int32_t>(ply_bin, 1);
  append_le<int32_t>(ply_bin, 2);
  const int32_t prop_kinds[2] = {0, 1};
  const int32_t prop_t1[2] = {PHX_MC_IO_DTYPE_FLOAT32, PHX_MC_IO_DTYPE_UINT8};
  const int32_t prop_t2[2] = {0, PHX_MC_IO_DTYPE_INT32};
  int64_t next_off = 0;
  PHX_CHECK(phx_mc_ply_decode_faces(ply_bin.data(), static_cast<int64_t>(ply_bin.size()), 0, 1, 0,
                                    1, 2, prop_kinds, prop_t1, prop_t2, 1, &res, &summary,
                                    &next_off) == PHX_MC_OK);
  PHX_CHECK(summary.error_kind == PHX_MC_IO_ERR_NONE);
  PHX_CHECK(next_off == static_cast<int64_t>(ply_bin.size()));
  PHX_CHECK(summary.scalar_column_count == 1 && summary.total_cell_indices == 3);
  phx_mc_surface_io_free(res);
}

void test_vtk_and_urban_gis() {
  // VTK legacy cell list split (writes end offsets of length n_entries).
  const std::vector<int64_t> raw_cells = {3, 0, 1, 2, 4, 2, 3, 4, 5};
  std::vector<int64_t> conn(7, -1);
  std::vector<int64_t> off(2, -1);
  int64_t conn_cnt = 0;
  PHX_CHECK(phx_mc_vtk_split_legacy_cells(2, 9, raw_cells.data(), 7, conn.data(), off.data(),
                                          &conn_cnt) == PHX_MC_OK);
  PHX_CHECK(conn_cnt == 7 && off[0] == 3 && off[1] == 7 && conn[6] == 5);

  // VTK polyhedron stream encode & decode round-trip.
  const std::vector<int64_t> cf_off = {0, 4};
  const std::vector<int64_t> fv_off = {0, 3, 6, 9, 12};
  const std::vector<int64_t> fv = {0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3};
  std::vector<int64_t> st_off(2, 0);
  int64_t total_len = 0;
  PHX_CHECK(phx_mc_vtk_encode_polyhedron_streams(1, cf_off.data(), fv_off.data(), fv.data(), 0,
                                                 nullptr, nullptr, &total_len) == PHX_MC_OK);
  PHX_CHECK(total_len == 17);
  std::vector<int64_t> st_data(static_cast<std::size_t>(total_len), 0);
  PHX_CHECK(phx_mc_vtk_encode_polyhedron_streams(1, cf_off.data(), fv_off.data(), fv.data(),
                                                 total_len, st_off.data(), st_data.data(),
                                                 &total_len) == PHX_MC_OK);
  phx_mc_vtk_poly_result* pres = nullptr;
  phx_mc_vtk_poly_summary psum{};
  PHX_CHECK(phx_mc_vtk_decode_polyhedron_streams(1, st_off.data(), st_data.data(), 0, 0, nullptr, 1,
                                                 &pres, &psum) == PHX_MC_OK);
  PHX_CHECK(psum.error_kind == PHX_MC_IO_ERR_NONE);
  PHX_CHECK(psum.total_faces == 4 && psum.total_unique_vertices == 4);
  phx_mc_vtk_poly_free(pres);

  // Urban GIS: concave L-shape ear clipping + LoD2 welding.
  const std::vector<double> l_poly = {0.0, 0.0, 2.0, 0.0, 2.0, 1.0, 1.0, 1.0, 1.0, 2.0, 0.0, 2.0};
  std::vector<int32_t> tris(12, -1);
  int64_t n_tris = 0;
  PHX_CHECK(phx_mc_urban_ear_clip_2d(6, l_poly.data(), 4, tris.data(), &n_tris) == PHX_MC_OK);
  PHX_CHECK(n_tris == 4);
  // Check sum of triangle areas == area of L-shape (3.0).
  double area_sum = 0.0;
  for (int64_t t = 0; t < n_tris; ++t) {
    const int32_t a = tris[static_cast<std::size_t>(t * 3)];
    const int32_t b = tris[static_cast<std::size_t>(t * 3 + 1)];
    const int32_t c = tris[static_cast<std::size_t>(t * 3 + 2)];
    const double ax = l_poly[static_cast<std::size_t>(a * 2)];
    const double ay = l_poly[static_cast<std::size_t>(a * 2 + 1)];
    const double bx = l_poly[static_cast<std::size_t>(b * 2)];
    const double by = l_poly[static_cast<std::size_t>(b * 2 + 1)];
    const double cx = l_poly[static_cast<std::size_t>(c * 2)];
    const double cy = l_poly[static_cast<std::size_t>(c * 2 + 1)];
    const double tri_area = 0.5 * ((bx - ax) * (cy - ay) - (by - ay) * (cx - ax));
    PHX_CHECK(tri_area > 0.0);
    area_sum += tri_area;
  }
  PHX_CHECK(std::abs(area_sum - 3.0) < 1e-12);

  // LoD2 two adjacent quads sharing an edge (welding 8 corners -> 6 vertices).
  const std::vector<int64_t> ring_off = {0, 4, 8};
  const std::vector<double> ring_xyz = {
      0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0,
      1.0, 0.0, 0.0, 1.0, 0.0, 2.0, 1.0, 1.0, 2.0, 1.0, 1.0, 0.0,
  };
  phx_mc_urban_lod2_result* lres = nullptr;
  phx_mc_urban_lod2_summary lsum{};
  PHX_CHECK(phx_mc_urban_triangulate_lod2(2, ring_off.data(), ring_xyz.data(), 1e-6, &lres,
                                          &lsum) == PHX_MC_OK);
  PHX_CHECK(lsum.error_kind == PHX_MC_IO_ERR_NONE);
  PHX_CHECK(lsum.vertex_count == 6 && lsum.triangle_count == 4);
  phx_mc_urban_lod2_free(lres);
}

void test_audit_regressions() {
  // 1. Non-monotonic CSR offsets with null data pointers must fail cleanly without NULL deref.
  {
    const std::vector<double> pts = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0};
    const std::vector<int32_t> prefixes = {0, 0};
    const std::vector<int64_t> bad_cell_off = {0, 3, 0};
    phx_mc_io_bytes* out_bytes = nullptr;
    PHX_CHECK(phx_mc_obj_encode(3, pts.data(), 2, prefixes.data(), bad_cell_off.data(), nullptr, 0,
                                nullptr, nullptr, nullptr, &out_bytes) == PHX_MC_INVALID_INPUT);
    PHX_CHECK(out_bytes == nullptr);

    // Non-monotonic and negative group_line_offsets with null bytes.
    const std::vector<int64_t> ok_cell_off = {0, 3};
    const std::vector<int64_t> ok_cell_verts = {0, 1, 2};
    const std::vector<int64_t> grp_cidx = {0, 0};
    const std::vector<int64_t> bad_grp_off = {0, 4, 0};
    PHX_CHECK(phx_mc_obj_encode(3, pts.data(), 1, prefixes.data(), ok_cell_off.data(),
                                ok_cell_verts.data(), 2, grp_cidx.data(), bad_grp_off.data(),
                                nullptr, &out_bytes) == PHX_MC_INVALID_INPUT);
    PHX_CHECK(out_bytes == nullptr);

    const std::vector<int64_t> neg_grp_off = {-1, 0};
    PHX_CHECK(phx_mc_obj_encode(3, pts.data(), 1, prefixes.data(), ok_cell_off.data(),
                                ok_cell_verts.data(), 1, grp_cidx.data(), neg_grp_off.data(),
                                nullptr, &out_bytes) == PHX_MC_INVALID_INPUT);
    PHX_CHECK(out_bytes == nullptr);

    // Out-of-range and INT64_MAX cell_vertices in obj_encode (no INT64_MAX + 1 signed overflow).
    const std::vector<int64_t> oob_verts = {0, 1, 3};
    PHX_CHECK(phx_mc_obj_encode(3, pts.data(), 1, prefixes.data(), ok_cell_off.data(),
                                oob_verts.data(), 0, nullptr, nullptr, nullptr,
                                &out_bytes) == PHX_MC_INVALID_INPUT);
    const std::vector<int64_t> max_verts = {0, 1, std::numeric_limits<int64_t>::max()};
    PHX_CHECK(phx_mc_obj_encode(3, pts.data(), 1, prefixes.data(), ok_cell_off.data(),
                                max_verts.data(), 0, nullptr, nullptr, nullptr,
                                &out_bytes) == PHX_MC_INVALID_INPUT);

    // OFF & OpenFOAM encode non-monotonic offsets with null vertices.
    PHX_CHECK(phx_mc_off_encode(3, pts.data(), 2, bad_cell_off.data(), nullptr, &out_bytes) ==
              PHX_MC_INVALID_INPUT);
    PHX_CHECK(phx_mc_of_encode_ascii_faces(2, bad_cell_off.data(), nullptr, &out_bytes) ==
              PHX_MC_INVALID_INPUT);

    // VTK polyhedron stream decode/encode non-monotonic offsets with null data.
    phx_mc_vtk_poly_result* pres = nullptr;
    phx_mc_vtk_poly_summary psum{};
    const std::vector<int64_t> bad_stream_off = {0, 5, 0};
    PHX_CHECK(phx_mc_vtk_decode_polyhedron_streams(2, bad_stream_off.data(), nullptr, 0, 0, nullptr,
                                                   1, &pres, &psum) == PHX_MC_INVALID_INPUT);
    PHX_CHECK(psum.error_kind == PHX_MC_IO_ERR_MALFORMED);
    phx_mc_vtk_poly_free(pres);

    int64_t total_len = -1;
    const std::vector<int64_t> bad_cfo = {0, 4, 0};
    const std::vector<int64_t> zero_fvo = {0};
    PHX_CHECK(phx_mc_vtk_encode_polyhedron_streams(2, bad_cfo.data(), zero_fvo.data(), nullptr, 0,
                                                   nullptr, nullptr,
                                                   &total_len) == PHX_MC_INVALID_INPUT);
    const std::vector<int64_t> ok_cfo = {0, 2};
    const std::vector<int64_t> bad_fvo = {0, 3, 0};
    PHX_CHECK(phx_mc_vtk_encode_polyhedron_streams(1, ok_cfo.data(), bad_fvo.data(), nullptr, 0,
                                                   nullptr, nullptr,
                                                   &total_len) == PHX_MC_INVALID_INPUT);

    // Urban GIS LoD2 non-monotonic ring_offsets with null ring_xyz.
    phx_mc_urban_lod2_result* lres = nullptr;
    phx_mc_urban_lod2_summary lsum{};
    const std::vector<int64_t> bad_ring_off = {0, 4, 0};
    PHX_CHECK(phx_mc_urban_triangulate_lod2(2, bad_ring_off.data(), nullptr, 1e-6, &lres, &lsum) ==
              PHX_MC_INVALID_INPUT);
    PHX_CHECK(lsum.error_kind == PHX_MC_IO_ERR_MALFORMED);
    phx_mc_urban_lod2_free(lres);
  }

  // 2. Invalid prop_kinds in ply_decode_faces (binary & ASCII) must refuse cleanly.
  {
    const std::string payload = "1.0\n";
    for (int32_t bad_kind : {2, -1}) {
      const int32_t pk[1] = {bad_kind};
      const int32_t pt1[1] = {PHX_MC_IO_DTYPE_FLOAT32};
      const int32_t pt2[1] = {0};
      for (int32_t bin : {0, 1}) {
        phx_mc_surface_io_result* res = nullptr;
        phx_mc_surface_io_summary summary{};
        int64_t next_off = 0;
        PHX_CHECK(phx_mc_ply_decode_faces(payload.data(), static_cast<int64_t>(payload.size()), 0,
                                          bin, 0, 1, 1, pk, pt1, pt2, -1, &res, &summary,
                                          &next_off) == PHX_MC_INVALID_INPUT);
        PHX_CHECK(summary.error_kind == PHX_MC_IO_ERR_MALFORMED);
        phx_mc_surface_io_free(res);
      }
    }
  }

  // 3. Non-finite binary Gmsh MSH 4.1 $Nodes / $Entities & MSH 2.2 $Nodes, plus count mismatch.
  {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    phx_mc_gmsh_result* res = nullptr;
    phx_mc_gmsh_summary summary{};

    // Binary MSH 4.1 $Nodes with NaN coordinate.
    std::string bad_nodes4;
    append_le<uint64_t>(bad_nodes4, 1);  // n_blocks
    append_le<uint64_t>(bad_nodes4, 1);  // n_nodes
    append_le<uint64_t>(bad_nodes4, 1);  // min_tag
    append_le<uint64_t>(bad_nodes4, 1);  // max_tag
    append_le<int32_t>(bad_nodes4, 2);   // edim
    append_le<int32_t>(bad_nodes4, 1);   // etag
    append_le<int32_t>(bad_nodes4, 0);   // parametric
    append_le<uint64_t>(bad_nodes4, 1);  // n_in
    append_le<uint64_t>(bad_nodes4, 1);  // tag
    append_le<double>(bad_nodes4, qnan);
    append_le<double>(bad_nodes4, 0.0);
    append_le<double>(bad_nodes4, 0.0);
    PHX_CHECK(phx_mc_gmsh_parse_nodes_msh4(bad_nodes4.data(),
                                           static_cast<int64_t>(bad_nodes4.size()), 1, 0, 100, &res,
                                           &summary) == PHX_MC_INVALID_INPUT);
    PHX_CHECK(summary.error_kind == PHX_MC_IO_ERR_MALFORMED);
    phx_mc_gmsh_free(res);

    // Binary MSH 4.1 $Nodes total count mismatch (header says 2, block has 1).
    std::string mismatch_nodes4;
    append_le<uint64_t>(mismatch_nodes4, 1);
    append_le<uint64_t>(mismatch_nodes4, 2);
    append_le<uint64_t>(mismatch_nodes4, 1);
    append_le<uint64_t>(mismatch_nodes4, 2);
    append_le<int32_t>(mismatch_nodes4, 2);
    append_le<int32_t>(mismatch_nodes4, 1);
    append_le<int32_t>(mismatch_nodes4, 0);
    append_le<uint64_t>(mismatch_nodes4, 1);
    append_le<uint64_t>(mismatch_nodes4, 1);
    append_le<double>(mismatch_nodes4, 0.0);
    append_le<double>(mismatch_nodes4, 0.0);
    append_le<double>(mismatch_nodes4, 0.0);
    PHX_CHECK(phx_mc_gmsh_parse_nodes_msh4(mismatch_nodes4.data(),
                                           static_cast<int64_t>(mismatch_nodes4.size()), 1, 0, 100,
                                           &res, &summary) == PHX_MC_INVALID_INPUT);
    PHX_CHECK(summary.error_kind == PHX_MC_IO_ERR_MALFORMED);
    phx_mc_gmsh_free(res);

    // Binary MSH 4.1 $Entities with Inf bound.
    std::string bad_ents4;
    append_le<uint64_t>(bad_ents4, 1);  // 1 point entity
    append_le<uint64_t>(bad_ents4, 0);
    append_le<uint64_t>(bad_ents4, 0);
    append_le<uint64_t>(bad_ents4, 0);
    append_le<int32_t>(bad_ents4, 1);
    append_le<double>(bad_ents4, inf);
    append_le<double>(bad_ents4, 0.0);
    append_le<double>(bad_ents4, 0.0);
    append_le<uint64_t>(bad_ents4, 0);  // n_phys
    PHX_CHECK(phx_mc_gmsh_parse_entities_msh4(bad_ents4.data(),
                                              static_cast<int64_t>(bad_ents4.size()), 1, 0, &res,
                                              &summary) == PHX_MC_INVALID_INPUT);
    PHX_CHECK(summary.error_kind == PHX_MC_IO_ERR_MALFORMED);
    phx_mc_gmsh_free(res);

    // Binary MSH 2.2 $Nodes with Inf coordinate.
    std::string bad_nodes2 = "1\n";
    append_le<int32_t>(bad_nodes2, 1);
    append_le<double>(bad_nodes2, 0.0);
    append_le<double>(bad_nodes2, inf);
    append_le<double>(bad_nodes2, 0.0);
    PHX_CHECK(phx_mc_gmsh_parse_nodes_msh2(bad_nodes2.data(),
                                           static_cast<int64_t>(bad_nodes2.size()), 1, 0, 100, &res,
                                           &summary) == PHX_MC_INVALID_INPUT);
    PHX_CHECK(summary.error_kind == PHX_MC_IO_ERR_MALFORMED);
    phx_mc_gmsh_free(res);
  }

  // 4. Non-finite binary STL & OBJ, tightened ASCII STL word boundaries & endsolid check.
  {
    const float bad_tri[9] = {0.0F, 0.0F, 0.0F, std::numeric_limits<float>::quiet_NaN(), 0.0F, 0.0F,
                              0.0F, 1.0F, 0.0F};
    phx_mc_surface_io_result* res = nullptr;
    phx_mc_surface_io_summary summary{};
    PHX_CHECK(phx_mc_stl_deduplicate_f32(1, bad_tri, &res, &summary) == PHX_MC_INVALID_INPUT);
    PHX_CHECK(summary.error_kind == PHX_MC_IO_ERR_MALFORMED);
    phx_mc_surface_io_free(res);

    const std::string bad_obj = "v 1e999 0 0\n";
    PHX_CHECK(phx_mc_obj_decode(bad_obj.data(), static_cast<int64_t>(bad_obj.size()), &res,
                                &summary) == PHX_MC_INVALID_INPUT);
    PHX_CHECK(summary.error_kind == PHX_MC_IO_ERR_MALFORMED);
    phx_mc_surface_io_free(res);

    const std::string fake_solid = "solidarity\nendsolid\n";
    PHX_CHECK(phx_mc_stl_decode_ascii(fake_solid.data(), static_cast<int64_t>(fake_solid.size()),
                                      &res, &summary) == PHX_MC_INVALID_INPUT);
    phx_mc_surface_io_free(res);

    const std::string unclosed_stl =
        "solid s\nfacet normal 0 0 1\nouter loop\n"
        "vertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\n";
    PHX_CHECK(phx_mc_stl_decode_ascii(unclosed_stl.data(),
                                      static_cast<int64_t>(unclosed_stl.size()), &res,
                                      &summary) == PHX_MC_INVALID_INPUT);
    phx_mc_surface_io_free(res);
  }

  // 5. VTK ASCII float32 overflow refusal.
  {
    const std::string overflow_f32 = "1e100\n";
    float out_val = 0.0F;
    int64_t next_off = 0;
    PHX_CHECK(phx_mc_vtk_parse_ascii_array(
                  overflow_f32.data(), static_cast<int64_t>(overflow_f32.size()), 0, 1,
                  PHX_MC_IO_DTYPE_FLOAT32, &out_val, &next_off) == PHX_MC_INVALID_INPUT);
    const std::string ok_f32 = "1.5 -2.25\n";
    float ok_vals[2] = {0.0F, 0.0F};
    PHX_CHECK(phx_mc_vtk_parse_ascii_array(ok_f32.data(), static_cast<int64_t>(ok_f32.size()), 0, 2,
                                           PHX_MC_IO_DTYPE_FLOAT32, ok_vals,
                                           &next_off) == PHX_MC_OK);
    PHX_CHECK(std::abs(ok_vals[0] - 1.5F) < 1e-6F && std::abs(ok_vals[1] - (-2.25F)) < 1e-6F);
  }

  // 6. OBJ duplicate group deduplication on a single `g` line.
  {
    const std::string dup_grp_obj =
        "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
        "g dup dup other dup\n"
        "f 1 2 3\n";
    phx_mc_surface_io_result* res = nullptr;
    phx_mc_surface_io_summary summary{};
    PHX_CHECK(phx_mc_obj_decode(dup_grp_obj.data(), static_cast<int64_t>(dup_grp_obj.size()), &res,
                                &summary) == PHX_MC_OK);
    PHX_CHECK(summary.group_count == 2);
    PHX_CHECK(summary.total_group_entries == 2);
    std::vector<double> pts(static_cast<std::size_t>(summary.point_count) * 3U);
    std::vector<phx_mc_surf_block_row> blks(static_cast<std::size_t>(summary.block_count));
    std::vector<int64_t> cidx(static_cast<std::size_t>(summary.total_cell_indices));
    std::vector<phx_mc_surf_group_row> grps(static_cast<std::size_t>(summary.group_count));
    std::vector<int64_t> gents(static_cast<std::size_t>(summary.total_group_entries) * 2U);
    std::string gnames(static_cast<std::size_t>(summary.group_name_bytes), '\0');
    PHX_CHECK(phx_mc_surface_io_export(
                  res, summary.point_count, pts.data(), nullptr, summary.block_count, blks.data(),
                  summary.total_cell_indices, cidx.data(), summary.group_count, grps.data(),
                  summary.total_group_entries, gents.data(), summary.group_name_bytes,
                  gnames.data(), 0, nullptr, 0, nullptr) == PHX_MC_OK);
    PHX_CHECK(grps[0].entry_count == 1 && grps[1].entry_count == 1);
    phx_mc_surface_io_free(res);
  }

  // 7. Urban GIS LoD2 float-to-int64 spatial-hash overflow returns PHX_MC_RANGE_ERROR.
  {
    const std::vector<int64_t> ring_off = {0, 3};
    const std::vector<double> huge_ring = {
        1.0e14, 0.0, 0.0, 1.0e14 + 1.0, 0.0, 0.0, 1.0e14, 1.0, 0.0,
    };
    phx_mc_urban_lod2_result* lres = nullptr;
    phx_mc_urban_lod2_summary lsum{};
    PHX_CHECK(phx_mc_urban_triangulate_lod2(1, ring_off.data(), huge_ring.data(), 1.0e-6, &lres,
                                            &lsum) == PHX_MC_RANGE_ERROR);
    phx_mc_urban_lod2_free(lres);
  }
}

}  // namespace

int main() {
  test_polyhedral_orientation_and_lookup();
  test_openfoam_codecs();
  test_gmsh_codecs();
  test_surface_formats();
  test_vtk_and_urban_gis();
  test_audit_regressions();
  return phx::mc::test::finish("test_mesh_io_codecs");
}
