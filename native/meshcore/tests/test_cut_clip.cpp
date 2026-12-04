// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Unit tests for batched simplex clipping, 2D/3D AMR cut-complexes, IGA UV exact clipping,
// exact rational tet-halfspace clipping, and fracture Voronoi/coplanar interface extraction.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "check.hpp"
#include "phx_mesh_wave2.h"

namespace {

void pack_i64_le(int64_t v, uint8_t* dst, int32_t limbs) {
  const uint8_t fill = v < 0 ? 0xFFU : 0x00U;
  std::memset(dst, fill, static_cast<std::size_t>(limbs * 8));
  const uint64_t u = static_cast<uint64_t>(v);
  for (int b = 0; b < 8; ++b) {
    dst[b] = static_cast<uint8_t>((u >> (8 * b)) & 0xFFU);
  }
}

void test_simplex_clipping_2d_and_3d() {
  // 2D right triangle (0,0)-(1,0)-(0,1) clipped onto phi > 0 with phi = x - 0.5
  const double pts2d[6] = {0.0, 0.0, 1.0, 0.0, 0.0, 1.0};
  const double phi2d[3] = {-0.5, 0.5, -0.5};
  int32_t vcnt = 0;
  int32_t scnt = 0;
  uint8_t full_in = 0;
  double vsimp[12] = {};
  double ssimp[4] = {};
  double snorm[2] = {};
  double vol = 0.0;
  double sarea = 0.0;
  int32_t status = -1;
  PHX_CHECK(phx_mc_clip_simplices_batch(2, 1, pts2d, pts2d, phi2d, 1e-12, &vcnt, &scnt, &full_in,
                                        vsimp, ssimp, snorm, &vol, &sarea, &status) == PHX_MC_OK);
  PHX_CHECK(status == PHX_MC_OK && full_in == 0);
  PHX_CHECK(vcnt == 1 && scnt == 1);
  // Region phi > 0 is triangle (0.5,0)-(1,0)-(0.5,0.5), area = 0.125, segment len = 0.5
  PHX_CHECK(std::fabs(vol - 0.125) < 1e-12);
  PHX_CHECK(std::fabs(sarea - 0.5) < 1e-12);

  // 3D reference tetrahedron clipped onto phi > 0 with phi = z - 0.5
  const double pts3d[12] = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  const double phi3d[4] = {-0.5, -0.5, -0.5, 0.5};
  double vsimp3[36] = {};
  double ssimp3[18] = {};
  double snorm3[6] = {};
  PHX_CHECK(phx_mc_clip_simplices_batch(3, 1, pts3d, pts3d, phi3d, 1e-12, &vcnt, &scnt, &full_in,
                                        vsimp3, ssimp3, snorm3, &vol, &sarea,
                                        &status) == PHX_MC_OK);
  PHX_CHECK(status == PHX_MC_OK && full_in == 0);
  PHX_CHECK(vcnt == 1 && scnt == 1);
  PHX_CHECK(std::fabs(vol - (1.0 / 48.0)) < 1e-12);
  PHX_CHECK(std::fabs(sarea - 0.125) < 1e-12);
}

void test_amr_cut_cells_2d_and_3d() {
  // 2D unit square [0,1]^2 with divisions=2, phi = x - 0.5 (fluid is phi > 0 -> area 0.5, cx 0.75)
  const int64_t cc2[2] = {0, 0};
  const double lo2[2] = {0.0, 0.0};
  const double hi2[2] = {1.0, 1.0};
  double refs2[18];
  double phi2[9];
  int32_t tags2[9];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      const int idx = i * 3 + j;
      refs2[idx * 2 + 0] = 0.5 * i;
      refs2[idx * 2 + 1] = 0.5 * j;
      phi2[idx] = 0.5 * i - 0.5;
      tags2[idx] = 0;
    }
  }
  phx_mc_amr_cut_cell_output out2{};
  PHX_CHECK(phx_mc_amr_cut_cell_2d(cc2, 2, lo2, hi2, 1e-12, refs2, refs2, phi2, tags2, &out2) ==
            PHX_MC_OK);
  PHX_CHECK(out2.component_count == 1);
  PHX_CHECK(std::fabs(out2.full_measure - 1.0) < 1e-12);
  PHX_CHECK(std::fabs(out2.fluid_measure - 0.5) < 1e-12);

  std::vector<uint8_t> vcut2(static_cast<std::size_t>(out2.vertex_count));
  std::vector<int64_t> vgkey2(static_cast<std::size_t>(out2.vertex_count * 6));
  std::vector<double> vfrac2(static_cast<std::size_t>(out2.vertex_count));
  std::vector<double> vpts2(static_cast<std::size_t>(out2.vertex_count * 2));
  std::vector<double> vref2(static_cast<std::size_t>(out2.vertex_count * 2));
  std::vector<int32_t> vtag2(static_cast<std::size_t>(out2.vertex_count));
  std::vector<double> cmeas2(static_cast<std::size_t>(out2.component_count));
  std::vector<double> ccent2(static_cast<std::size_t>(out2.component_count * 2));
  std::vector<int64_t> cfoff2(static_cast<std::size_t>(out2.component_count + 1));
  std::vector<int64_t> csoff2(static_cast<std::size_t>(out2.component_count + 1));
  std::vector<int64_t> fvoff2(static_cast<std::size_t>(out2.face_count + 1));
  std::vector<int32_t> fv2(static_cast<std::size_t>(out2.face_vertex_count));
  std::vector<int32_t> fkind2(static_cast<std::size_t>(out2.face_count));
  std::vector<int32_t> faxis2(static_cast<std::size_t>(out2.face_count));
  std::vector<int32_t> fside2(static_cast<std::size_t>(out2.face_count));
  std::vector<int32_t> ftag2(static_cast<std::size_t>(out2.face_count));
  std::vector<double> spts2(static_cast<std::size_t>(out2.simplex_count * 6));

  out2.component_capacity = out2.component_count;
  out2.vertex_capacity = out2.vertex_count;
  out2.face_capacity = out2.face_count;
  out2.face_vertex_capacity = out2.face_vertex_count;
  out2.simplex_capacity = out2.simplex_count;
  out2.vertex_is_cut = vcut2.data();
  out2.vertex_grid_keys = vgkey2.data();
  out2.vertex_edge_frac = vfrac2.data();
  out2.vertex_points = vpts2.data();
  out2.vertex_references = vref2.data();
  out2.vertex_body_tags = vtag2.data();
  out2.comp_measures = cmeas2.data();
  out2.comp_centroids = ccent2.data();
  out2.comp_face_offsets = cfoff2.data();
  out2.comp_simplex_offsets = csoff2.data();
  out2.face_vertex_offsets = fvoff2.data();
  out2.face_vertices = fv2.data();
  out2.face_kinds = fkind2.data();
  out2.face_axes = faxis2.data();
  out2.face_sides = fside2.data();
  out2.face_body_tags = ftag2.data();
  out2.simplex_points = spts2.data();
  PHX_CHECK(phx_mc_amr_cut_cell_2d(cc2, 2, lo2, hi2, 1e-12, refs2, refs2, phi2, tags2, &out2) ==
            PHX_MC_OK);
  PHX_CHECK(std::fabs(cmeas2[0] - 0.5) < 1e-12);
  PHX_CHECK(std::fabs(ccent2[0] - 0.75) < 1e-12 && std::fabs(ccent2[1] - 0.5) < 1e-12);

  // 3D unit cube [0,1]^3 with divisions=1, phi = x - 0.5 -> fluid volume 0.5
  const int64_t cc3[3] = {0, 0, 0};
  const double lo3[3] = {0.0, 0.0, 0.0};
  const double hi3[3] = {1.0, 1.0, 1.0};
  double refs3[24];
  double phi3[8];
  int32_t tags3[8];
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      for (int k = 0; k < 2; ++k) {
        const int idx = (i * 2 + j) * 2 + k;
        refs3[idx * 3 + 0] = static_cast<double>(i);
        refs3[idx * 3 + 1] = static_cast<double>(j);
        refs3[idx * 3 + 2] = static_cast<double>(k);
        phi3[idx] = static_cast<double>(i) - 0.5;
        tags3[idx] = 0;
      }
    }
  }
  phx_mc_amr_cut_cell_output out3{};
  PHX_CHECK(phx_mc_amr_cut_cell_3d(cc3, 1, lo3, hi3, 1e-12, refs3, refs3, phi3, tags3, &out3) ==
            PHX_MC_OK);
  PHX_CHECK(out3.component_count == 1);
  PHX_CHECK(std::fabs(out3.fluid_measure - 0.5) < 1e-12);
}

void test_iga_uv_exact_predicates_and_clip() {
  const double sq[8] = {0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0};
  const double q[6] = {0.5, 0.5, 0.0, 0.5, 2.0, 0.5};
  int8_t cls[3] = {};
  PHX_CHECK(phx_mc_iga_uv_classify_polygon(4, sq, 3, q, 1e-12, cls) == PHX_MC_OK);
  PHX_CHECK(cls[0] == 1);   // inside
  PHX_CHECK(cls[1] == 0);   // on boundary
  PHX_CHECK(cls[2] == -1);  // outside

  const double loop_b[8] = {2.0, 0.0, 3.0, 0.0, 3.0, 1.0, 2.0, 1.0};
  const double loop_c[8] = {0.5, 0.5, 1.5, 0.5, 1.5, 1.5, 0.5, 1.5};
  uint8_t inter = 2;
  PHX_CHECK(phx_mc_iga_uv_loops_intersect(4, sq, 4, loop_b, 1e-12, &inter) == PHX_MC_OK);
  PHX_CHECK(inter == 0);
  PHX_CHECK(phx_mc_iga_uv_loops_intersect(4, sq, 4, loop_c, 1e-12, &inter) == PHX_MC_OK);
  PHX_CHECK(inter == 1);

  const int64_t poly_off[2] = {0, 4};
  const double box_b[4] = {0.25, 0.75, 0.25, 0.75};
  int64_t out_off[2] = {};
  int64_t out_tot = 0;
  PHX_CHECK(phx_mc_iga_uv_clip_polygons_box(1, poly_off, sq, 1, box_b, 0, out_off, nullptr,
                                            &out_tot) == PHX_MC_OK);
  PHX_CHECK(out_tot == 4);
  std::vector<double> clipped(8);
  PHX_CHECK(phx_mc_iga_uv_clip_polygons_box(1, poly_off, sq, 1, box_b, 4, out_off, clipped.data(),
                                            &out_tot) == PHX_MC_OK);
  PHX_CHECK(out_off[1] == 4);
}

void test_exact_tet_halfspaces() {
  const int32_t limbs = 4;
  std::vector<uint8_t> tet_n(static_cast<std::size_t>(4 * 3 * limbs * 8));
  std::vector<uint8_t> tet_d(static_cast<std::size_t>(4 * 3 * limbs * 8));
  const int64_t tv[4][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  for (int i = 0; i < 4; ++i) {
    for (int a = 0; a < 3; ++a) {
      const std::size_t off = static_cast<std::size_t>((i * 3 + a) * limbs * 8);
      pack_i64_le(tv[i][a], tet_n.data() + off, limbs);
      pack_i64_le(1, tet_d.data() + off, limbs);
    }
  }
  const int64_t pn[6][3] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};
  const int64_t pr_n[6] = {0, 1, 0, 1, 0, 1};
  const int64_t pr_d[6] = {1, 2, 1, 2, 1, 2};
  std::vector<uint8_t> pnn(static_cast<std::size_t>(6 * 3 * limbs * 8));
  std::vector<uint8_t> pnd(static_cast<std::size_t>(6 * 3 * limbs * 8));
  std::vector<uint8_t> prn(static_cast<std::size_t>(6 * limbs * 8));
  std::vector<uint8_t> prd(static_cast<std::size_t>(6 * limbs * 8));
  for (int p = 0; p < 6; ++p) {
    for (int a = 0; a < 3; ++a) {
      const std::size_t off = static_cast<std::size_t>((p * 3 + a) * limbs * 8);
      pack_i64_le(pn[p][a], pnn.data() + off, limbs);
      pack_i64_le(1, pnd.data() + off, limbs);
    }
    const std::size_t roff = static_cast<std::size_t>(p * limbs * 8);
    pack_i64_le(pr_n[p], prn.data() + roff, limbs);
    pack_i64_le(pr_d[p], prd.data() + roff, limbs);
  }
  phx_mc_exact_plane_clip_output out{};
  PHX_CHECK(phx_mc_clip_tet_halfspaces_exact(tet_n.data(), tet_d.data(), limbs, 6, pnn.data(),
                                             pnd.data(), prn.data(), prd.data(),
                                             &out) == PHX_MC_OK);
  PHX_CHECK(out.vertex_count == 7);
  PHX_CHECK(out.face_count == 7);

  std::vector<uint8_t> cn(static_cast<std::size_t>(out.vertex_count * 3 * out.word_limbs * 8));
  std::vector<uint8_t> cd(static_cast<std::size_t>(out.vertex_count * 3 * out.word_limbs * 8));
  std::vector<double> cf(static_cast<std::size_t>(out.vertex_count * 3));
  std::vector<uint64_t> am(static_cast<std::size_t>(out.vertex_count));
  std::vector<int32_t> fpi(static_cast<std::size_t>(out.face_count));
  std::vector<int64_t> foff(static_cast<std::size_t>(out.face_count + 1));
  std::vector<int32_t> fv(static_cast<std::size_t>(out.face_vertex_count));
  out.vertex_capacity = out.vertex_count;
  out.face_capacity = out.face_count;
  out.face_vertex_capacity = out.face_vertex_count;
  out.coord_num = cn.data();
  out.coord_den = cd.data();
  out.coord_f64 = cf.data();
  out.active_plane_mask = am.data();
  out.face_plane_index = fpi.data();
  out.face_offsets = foff.data();
  out.face_vertices = fv.data();
  PHX_CHECK(phx_mc_clip_tet_halfspaces_exact(tet_n.data(), tet_d.data(), limbs, 6, pnn.data(),
                                             pnd.data(), prn.data(), prd.data(),
                                             &out) == PHX_MC_OK);
  double vol6 = 0.0;
  for (int64_t f = 0; f < out.face_count; ++f) {
    const int64_t b = foff[static_cast<std::size_t>(f)];
    const int64_t e = foff[static_cast<std::size_t>(f + 1)];
    const int32_t v0 = fv[static_cast<std::size_t>(b)];
    const double* p0 = cf.data() + v0 * 3;
    for (int64_t k = b + 1; k + 1 < e; ++k) {
      const double* p1 = cf.data() + fv[static_cast<std::size_t>(k)] * 3;
      const double* p2 = cf.data() + fv[static_cast<std::size_t>(k + 1)] * 3;
      vol6 += p0[0] * (p1[1] * p2[2] - p1[2] * p2[1]) - p0[1] * (p1[0] * p2[2] - p1[2] * p2[0]) +
              p0[2] * (p1[0] * p2[1] - p1[1] * p2[0]);
    }
  }
  PHX_CHECK(std::fabs(vol6 / 6.0 - 5.0 / 48.0) < 1e-12);

  // C3 regression: zero denominator in exact tet/halfspace input must be refused cleanly.
  std::vector<uint8_t> bad_tet_d = tet_d;
  pack_i64_le(0, bad_tet_d.data(), limbs);
  phx_mc_exact_plane_clip_output bad_out{};
  PHX_CHECK(phx_mc_clip_tet_halfspaces_exact(tet_n.data(), bad_tet_d.data(), limbs, 6, pnn.data(),
                                             pnd.data(), prn.data(), prd.data(),
                                             &bad_out) == PHX_MC_INVALID_INPUT);
}

void test_fracture_voronoi_and_interfaces() {
  const double cube_v[24] = {0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0,
                             0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1};
  const int64_t cube_foff[7] = {0, 4, 8, 12, 16, 20, 24};
  const int32_t cube_fv[24] = {0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4,
                               2, 3, 7, 6, 0, 4, 7, 3, 1, 2, 6, 5};
  const double cube_fn[18] = {0, 0, -1, 0, 0, 1, 0, -1, 0, 0, 1, 0, -1, 0, 0, 1, 0, 0};
  const double sites[6] = {0.25, 0.5, 0.5, 0.75, 0.5, 0.5};

  phx_mc_fracture_voronoi_output vor{};
  PHX_CHECK(phx_mc_fracture_clip_voronoi_cells(8, cube_v, 6, cube_foff, cube_fv, cube_fn, 2, sites,
                                               1e-12, 1e-12, &vor) == PHX_MC_OK);
  PHX_CHECK(vor.cell_count == 2);
  std::vector<int64_t> cvo(static_cast<std::size_t>(vor.cell_count + 1));
  std::vector<int64_t> cfo(static_cast<std::size_t>(vor.cell_count + 1));
  std::vector<double> vv(static_cast<std::size_t>(vor.vertex_count * 3));
  std::vector<int64_t> fvo(static_cast<std::size_t>(vor.face_count + 1));
  std::vector<int32_t> fv(static_cast<std::size_t>(vor.fv_count));
  std::vector<double> fn(static_cast<std::size_t>(vor.face_count * 3));
  vor.cell_capacity = vor.cell_count;
  vor.vertex_capacity = vor.vertex_count;
  vor.face_capacity = vor.face_count;
  vor.fv_capacity = vor.fv_count;
  vor.cell_vertex_offsets = cvo.data();
  vor.cell_face_offsets = cfo.data();
  vor.vertices = vv.data();
  vor.face_vertex_offsets = fvo.data();
  vor.face_vertices = fv.data();
  vor.face_normals = fn.data();
  PHX_CHECK(phx_mc_fracture_clip_voronoi_cells(8, cube_v, 6, cube_foff, cube_fv, cube_fn, 2, sites,
                                               1e-12, 1e-12, &vor) == PHX_MC_OK);

  const double centroids[6] = {0.25, 0.5, 0.5, 0.75, 0.5, 0.5};
  int64_t bond_count = 0;
  PHX_CHECK(phx_mc_fracture_coplanar_interfaces(2, cvo.data(), vv.data(), cfo.data(), fvo.data(),
                                                fv.data(), fn.data(), centroids, 1e-6, 1e-6, 1e-12,
                                                0, &bond_count, nullptr, nullptr, nullptr, nullptr,
                                                nullptr) == PHX_MC_OK);
  PHX_CHECK(bond_count == 1);
  int32_t left_b = -1;
  int32_t right_b = -1;
  double area_b = 0.0;
  double norm_b[3] = {};
  double cent_b[3] = {};
  PHX_CHECK(phx_mc_fracture_coplanar_interfaces(2, cvo.data(), vv.data(), cfo.data(), fvo.data(),
                                                fv.data(), fn.data(), centroids, 1e-6, 1e-6, 1e-12,
                                                1, &bond_count, &left_b, &right_b, &area_b, norm_b,
                                                cent_b) == PHX_MC_OK);
  PHX_CHECK(left_b == 0 && right_b == 1);
  PHX_CHECK(std::fabs(area_b - 1.0) < 1e-12);
  PHX_CHECK(std::fabs(norm_b[0] - 1.0) < 1e-12);
  PHX_CHECK(std::fabs(cent_b[0] - 0.5) < 1e-12 && std::fabs(cent_b[1] - 0.5) < 1e-12 &&
            std::fabs(cent_b[2] - 0.5) < 1e-12);

  // C3 regression guards: null fill pointers, non-monotonic offsets, zero normal, OOB
  // face_vertices.
  PHX_CHECK(phx_mc_fracture_coplanar_interfaces(2, cvo.data(), vv.data(), cfo.data(), fvo.data(),
                                                fv.data(), fn.data(), centroids, 1e-6, 1e-6, 1e-12,
                                                1, &bond_count, &left_b, nullptr, &area_b, norm_b,
                                                cent_b) == PHX_MC_INVALID_ARGUMENT);
  std::vector<int64_t> bad_cvo = cvo;
  bad_cvo[2] = 0;
  PHX_CHECK(phx_mc_fracture_coplanar_interfaces(2, bad_cvo.data(), vv.data(), cfo.data(),
                                                fvo.data(), fv.data(), fn.data(), centroids, 1e-6,
                                                1e-6, 1e-12, 0, &bond_count, nullptr, nullptr,
                                                nullptr, nullptr, nullptr) == PHX_MC_INVALID_INPUT);
  std::vector<double> bad_fn = fn;
  bad_fn[0] = bad_fn[1] = bad_fn[2] = 0.0;
  PHX_CHECK(phx_mc_fracture_coplanar_interfaces(2, cvo.data(), vv.data(), cfo.data(), fvo.data(),
                                                fv.data(), bad_fn.data(), centroids, 1e-6, 1e-6,
                                                1e-12, 0, &bond_count, nullptr, nullptr, nullptr,
                                                nullptr, nullptr) == PHX_MC_INVALID_INPUT);
  std::vector<int32_t> bad_fv = fv;
  bad_fv[0] = 9999;
  PHX_CHECK(phx_mc_fracture_coplanar_interfaces(2, cvo.data(), vv.data(), cfo.data(), fvo.data(),
                                                bad_fv.data(), fn.data(), centroids, 1e-6, 1e-6,
                                                1e-12, 0, &bond_count, nullptr, nullptr, nullptr,
                                                nullptr, nullptr) == PHX_MC_INVALID_INPUT);
}

}  // namespace

int main() {
  test_simplex_clipping_2d_and_3d();
  test_amr_cut_cells_2d_and_3d();
  test_iga_uv_exact_predicates_and_clip();
  test_exact_tet_halfspaces();
  test_fracture_voronoi_and_interfaces();
  return phx::mc::test::finish("test_cut_clip");
}
