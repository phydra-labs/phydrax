// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "check.hpp"
#include "phx_multiregion.h"

namespace {

void test_freudenthal_extract_and_validation() {
  // 3x3x3 padded label grid: center voxel (1,1,1) = finite region 0, collar = boundary region 1.
  constexpr int64_t kN = 3;
  std::vector<int64_t> labels(kN * kN * kN, 1);
  labels[(1 * kN + 1) * kN + 1] = 0;
  const std::array<double, 12> affine = {
      1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
  };
  const std::array<int64_t, 3> offset = {0, 0, 0};

  int64_t ambig = 0;
  int64_t multi_tet = 0;
  int64_t v_cnt = 0;
  int64_t f_cnt = 0;
  int64_t k_len = 0;
  PHX_CHECK(phx_mc_multiregion_freudenthal_extract(
                kN, kN, kN, labels.data(), affine.data(), offset.data(), 0, 0, 0, &ambig,
                &multi_tet, &v_cnt, &f_cnt, &k_len, nullptr, nullptr, nullptr, nullptr,
                nullptr) == PHX_MC_CAPACITY_EXCEEDED);
  PHX_CHECK(ambig == 0);
  PHX_CHECK(multi_tet == 0);
  PHX_CHECK(v_cnt > 0 && f_cnt > 0 && k_len > 0);

  std::vector<double> pos(static_cast<std::size_t>(v_cnt) * 3, 0.0);
  std::vector<int64_t> faces(static_cast<std::size_t>(f_cnt) * 3, 0);
  std::vector<int64_t> flabels(static_cast<std::size_t>(f_cnt) * 2, 0);
  std::vector<int64_t> k_off(static_cast<std::size_t>(v_cnt) + 1, 0);
  std::vector<int64_t> k_data(static_cast<std::size_t>(k_len), 0);
  PHX_CHECK(phx_mc_multiregion_freudenthal_extract(
                kN, kN, kN, labels.data(), affine.data(), offset.data(), v_cnt, f_cnt, k_len,
                &ambig, &multi_tet, &v_cnt, &f_cnt, &k_len, pos.data(), faces.data(),
                flabels.data(), k_off.data(), k_data.data()) == PHX_MC_OK);
  PHX_CHECK(k_off[0] == 0 && k_off[static_cast<std::size_t>(v_cnt)] == k_len);

  // Extracted faces should be nondegenerate and self-intersection free.
  std::vector<uint8_t> deg(static_cast<std::size_t>(f_cnt), 1);
  std::vector<uint8_t> cert(static_cast<std::size_t>(f_cnt), 0);
  PHX_CHECK(phx_mc_multiregion_degenerate_faces(v_cnt, f_cnt, pos.data(), faces.data(), deg.data(),
                                                cert.data()) == PHX_MC_OK);
  for (int64_t f = 0; f < f_cnt; ++f) {
    PHX_CHECK(deg[static_cast<std::size_t>(f)] == 0 && cert[static_cast<std::size_t>(f)] == 1);
  }

  std::vector<int64_t> all_f(static_cast<std::size_t>(f_cnt));
  for (int64_t f = 0; f < f_cnt; ++f)
    all_f[static_cast<std::size_t>(f)] = f;
  int32_t hit = 1;
  PHX_CHECK(phx_mc_multiregion_local_intersections(v_cnt, f_cnt, pos.data(), faces.data(), f_cnt,
                                                   all_f.data(), f_cnt, all_f.data(),
                                                   &hit) == PHX_MC_OK);
  PHX_CHECK(hit == 0);
}

void test_tetrahedron_validation_and_nesting() {
  // Single closed oriented tetrahedron enclosing finite region 0 inside boundary region 1.
  // Outward orientation from region 0 to region 1: (v1-v0) x (v2-v0) points outward.
  const std::array<double, 12> pts = {
      0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
  };
  const std::array<int64_t, 12> faces = {
      0, 2, 1,  // z = 0, normal -z
      0, 1, 3,  // y = 0, normal -y
      0, 3, 2,  // x = 0, normal -x
      1, 2, 3,  // x+y+z=1, normal +(+1,+1,+1)
  };
  const std::array<int64_t, 8> labels = {0, 1, 0, 1, 0, 1, 0, 1};
  const std::array<uint8_t, 2> finite = {1, 0};
  const std::array<int64_t, 12> edges = {0, 1, 0, 2, 0, 3, 1, 2, 1, 3, 2, 3};
  // edge_faces (6x2) and edge_signs (6x2):
  const std::array<int64_t, 12> edge_faces = {
      0, 1,  // (0,1): f0 has 1->0 (-1), f1 has 0->1 (+1)
      0, 2,  // (0,2): f0 has 0->2 (+1), f2 has 2->0 (-1)
      1, 2,  // (0,3): f1 has 3->0 (-1), f2 has 0->3 (+1)
      0, 3,  // (1,2): f0 has 2->1 (-1), f3 has 1->2 (+1)
      1, 3,  // (1,3): f1 has 1->3 (+1), f3 has 3->1 (-1)
      2, 3,  // (2,3): f2 has 3->2 (-1), f3 has 2->3 (+1)
  };
  const std::array<int64_t, 12> edge_signs = {
      -1, 1, 1, -1, -1, 1, -1, 1, 1, -1, -1, 1,
  };
  const std::array<int64_t, 12> face_edges = {
      1, 3, 0,  // f0 (0,2,1): (0,2)+1, (2,1)-1, (1,0)-1
      0, 4, 2,  // f1 (0,1,3): (0,1)+1, (1,3)+1, (3,0)-1
      2, 5, 1,  // f2 (0,3,2): (0,3)+1, (3,2)-1, (2,0)-1
      3, 5, 4,  // f3 (1,2,3): (1,2)+1, (2,3)+1, (3,1)-1
  };
  const std::array<int64_t, 12> face_edge_signs = {
      1, -1, -1, 1, 1, -1, 1, -1, -1, 1, 1, -1,
  };

  int64_t inc_e = -1;
  int64_t open_e = -1;
  PHX_CHECK(phx_mc_multiregion_region_cycles(4, 6, 2, labels.data(), face_edges.data(),
                                             face_edge_signs.data(), finite.data(), &inc_e,
                                             &open_e) == PHX_MC_OK);
  PHX_CHECK(inc_e == 0 && open_e == 0);

  std::array<uint8_t, 6> border{};
  std::array<int64_t, 32> links{};
  int64_t w_inc = -1;
  int64_t w_unc = -1;
  int64_t link_cnt = 0;
  PHX_CHECK(phx_mc_multiregion_edge_wedges(4, 4, 6, 2, 2, pts.data(), faces.data(), labels.data(),
                                           edges.data(), edge_faces.data(), edge_signs.data(),
                                           finite.data(), 16, &w_inc, &w_unc, border.data(),
                                           &link_cnt, links.data()) == PHX_MC_OK);
  PHX_CHECK(w_inc == 0 && w_unc == 0 && link_cnt == 12);

  std::array<uint8_t, 4> sing{};
  std::array<uint8_t, 4> incomp{};
  PHX_CHECK(phx_mc_multiregion_vertex_stars(4, 4, 6, 2, 2, faces.data(), labels.data(),
                                            edges.data(), edge_faces.data(), border.data(),
                                            sing.data(), incomp.data()) == PHX_MC_OK);
  for (int i = 0; i < 4; ++i) {
    PHX_CHECK(sing[static_cast<std::size_t>(i)] == 0 && incomp[static_cast<std::size_t>(i)] == 0);
  }

  // Face-side components: side 0 of all faces -> comp 0 (region 0), side 1 -> comp 1 (region 1).
  const std::array<int64_t, 8> comps = {0, 1, 0, 1, 0, 1, 0, 1};
  int32_t consistent = 0;
  PHX_CHECK(phx_mc_multiregion_shell_nesting(4, 4, 6, 2, pts.data(), faces.data(), labels.data(),
                                             finite.data(), comps.data(),
                                             &consistent) == PHX_MC_OK);
  PHX_CHECK(consistent == 1);

  // Flipping labels (region 0 outside, 1 inside) must fail shell nesting!
  const std::array<int64_t, 8> flipped_labels = {1, 0, 1, 0, 1, 0, 1, 0};
  PHX_CHECK(phx_mc_multiregion_shell_nesting(4, 4, 6, 2, pts.data(), faces.data(),
                                             flipped_labels.data(), finite.data(), comps.data(),
                                             &consistent) == PHX_MC_OK);
  PHX_CHECK(consistent == 0);
}

void test_distances_diameter_neck_aabb_2ring_restore() {
  // 1. Triangle distances: two parallel unit right triangles separated by z = 2.0.
  const std::array<double, 9> t1 = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0};
  const std::array<double, 9> t2 = {0.0, 0.0, 2.0, 1.0, 0.0, 2.0, 0.0, 1.0, 2.0};
  double dist = 0.0;
  double rnd = 0.0;
  PHX_CHECK(phx_mc_multiregion_triangle_distances(1, t1.data(), t2.data(), &dist, &rnd) ==
            PHX_MC_OK);
  PHX_CHECK(std::fabs(dist - 2.0) < 1e-14);
  PHX_CHECK(rnd > 0.0);

  // 2. Diameter certification.
  const std::array<double, 12> box_pts = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                                          0.0, 1.0, 0.0, 1.0, 1.0, 0.0};
  int32_t below = 0;
  int64_t examined = 0;
  PHX_CHECK(phx_mc_multiregion_certify_diameter(4, box_pts.data(), 1.5, &below, &examined) ==
            PHX_MC_OK);
  PHX_CHECK(below == 1 && examined >= 1);
  PHX_CHECK(phx_mc_multiregion_certify_diameter(4, box_pts.data(), 1.4, &below, &examined) ==
            PHX_MC_OK);
  PHX_CHECK(below == 0);

  // 3. Neck loop detection: 3-vertex open prism ring (0,1,2) not filled by a triangle.
  const std::array<double, 18> prism_pts = {
      0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.866, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.5, 0.866, 1.0,
  };
  const std::array<int64_t, 18> prism_faces = {
      0, 1, 3, 1, 4, 3, 1, 2, 4, 2, 5, 4, 2, 0, 5, 0, 3, 5,
  };
  int64_t loop_cnt = 0;
  std::array<int64_t, 12> loops{};
  std::array<double, 4> perims{};
  PHX_CHECK(phx_mc_multiregion_find_neck_loops(6, 6, prism_pts.data(), prism_faces.data(), 3.5, 4,
                                               &loop_cnt, loops.data(),
                                               perims.data()) == PHX_MC_OK);
  PHX_CHECK(loop_cnt == 2);  // (0,1,2) and (3,4,5)

  // 4. 2-ring independent set on chain of 6 triangles along x.
  const std::array<int64_t, 12> chain_faces = {0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4, 5};
  const std::array<uint8_t, 4> alive = {1, 1, 1, 1};
  const std::array<int64_t, 3> p_off = {0, 1, 2};
  const std::array<int64_t, 2> p_verts = {0, 5};  // 2-ring of 0 is {0,1,2,3,4}; 5 is 3 hops away?
  // Wait: 0->(1,2)->(3,4) -> 2-ring of 0 is {0,1,2,3,4}; 2-ring of 5 is {5,4,3,2,1} -> overlap!
  std::array<uint8_t, 2> sel{};
  PHX_CHECK(phx_mc_multiregion_independent_set_2ring(6, 4, chain_faces.data(), alive.data(), 2,
                                                     p_off.data(), p_verts.data(),
                                                     sel.data()) == PHX_MC_OK);
  PHX_CHECK(sel[0] == 1 && sel[1] == 0);

  // 5. Face AABB query.
  const std::array<double, 3> q_lo = {-0.1, -0.1, -0.1};
  const std::array<double, 3> q_hi = {0.2, 0.2, 0.2};
  const std::array<int64_t, 1> excl = {0};
  int64_t q_cnt = 0;
  std::array<int64_t, 6> q_out{};
  PHX_CHECK(phx_mc_multiregion_face_aabb_query(6, 6, prism_pts.data(), prism_faces.data(),
                                               std::array<uint8_t, 6>{1, 1, 1, 1, 1, 1}.data(),
                                               q_lo.data(), q_hi.data(), 1, excl.data(), 6, &q_cnt,
                                               q_out.data()) == PHX_MC_OK);
  PHX_CHECK(q_cnt == 2);  // faces 4 and 5 touch vertex 0 (face 0 excluded)

  // 6. Volume restoration: perturbed tetrahedron vertex 3 restored to exact volume 1/6.
  std::array<double, 12> tet_pts = {
      0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.2,
  };
  const std::array<int64_t, 12> tet_faces = {0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3};
  const std::array<int64_t, 8> tet_labels = {0, 1, 0, 1, 0, 1, 0, 1};
  const std::array<uint8_t, 2> tet_finite = {1, 0};
  const std::array<int64_t, 1> act_reg = {0};
  const std::array<double, 3> ref = {0.25, 0.25, 0.3};
  const std::array<double, 2> base_vol = {1.0 / 6.0, -1.0 / 6.0};
  const std::array<int64_t, 1> core_free = {3};
  const std::array<int64_t, 4> ring_free = {0, 1, 2, 3};
  double rel_res = 1.0;
  int32_t restored = 0;
  PHX_CHECK(phx_mc_multiregion_restore_volumes(
                4, 4, 2, 1, 1, 4, tet_faces.data(), tet_labels.data(), tet_finite.data(),
                act_reg.data(), ref.data(), base_vol.data(), 1e-12, 1.0, core_free.data(),
                ring_free.data(), tet_pts.data(), &rel_res, &restored) == PHX_MC_OK);
  PHX_CHECK(restored == 1);
  PHX_CHECK(rel_res <= 1e-12);
  PHX_CHECK(std::fabs(tet_pts[11] - 1.0) < 1e-11);
}

void test_edge_wedges_degenerate_ref_and_bounds_guards() {
  // H5 regression: 3 faces sharing edge (0, 1) where reference face 0 has opposite vertex 2
  // collinear with (0, 1). Cyclic wedge ordering MUST be marked uncertain (certain == false).
  {
    const std::array<double, 15> pts = {
        0.0, 0.0, 0.0,  // 0
        1.0, 0.0, 0.0,  // 1
        0.5, 0.0, 0.0,  // 2: collinear with edge (0, 1) -> degenerate face 0
        0.0, 1.0, 0.0,  // 3
        0.0, 0.0, 1.0,  // 4
    };
    const std::array<int64_t, 9> faces = {0, 1, 2, 0, 1, 3, 0, 1, 4};
    const std::array<int64_t, 6> labels = {0, 1, 1, 2, 2, 0};
    const std::array<int64_t, 2> edges = {0, 1};
    const std::array<int64_t, 3> edge_faces = {0, 1, 2};
    const std::array<int64_t, 3> edge_signs = {1, 1, 1};
    const std::array<uint8_t, 3> finite = {1, 1, 1};
    int64_t inc = -1, unc = -1, link_cnt = -1;
    std::array<uint8_t, 1> border{};
    std::array<int64_t, 16> links{};
    PHX_CHECK(phx_mc_multiregion_edge_wedges(5, 3, 1, 3, 3, pts.data(), faces.data(), labels.data(),
                                             edges.data(), edge_faces.data(), edge_signs.data(),
                                             finite.data(), 8, &inc, &unc, border.data(), &link_cnt,
                                             links.data()) == PHX_MC_OK);
    PHX_CHECK(unc == 1);
    PHX_CHECK(link_cnt == 0);
  }
  // Also when face 0 is non-degenerate and face 2 is degenerate -> still uncertain!
  {
    const std::array<double, 15> pts = {
        0.0, 0.0, 0.0,  // 0
        1.0, 0.0, 0.0,  // 1
        0.0, 1.0, 0.0,  // 2: non-degenerate face 0
        0.0, 0.0, 1.0,  // 3: non-degenerate face 1
        0.5, 0.0, 0.0,  // 4: collinear with edge (0, 1) -> degenerate face 2
    };
    const std::array<int64_t, 9> faces = {0, 1, 2, 0, 1, 3, 0, 1, 4};
    const std::array<int64_t, 6> labels = {0, 1, 1, 2, 2, 0};
    const std::array<int64_t, 2> edges = {0, 1};
    const std::array<int64_t, 3> edge_faces = {0, 1, 2};
    const std::array<int64_t, 3> edge_signs = {1, 1, 1};
    const std::array<uint8_t, 3> finite = {1, 1, 1};
    int64_t inc = -1, unc = -1, link_cnt = -1;
    std::array<uint8_t, 1> border{};
    std::array<int64_t, 16> links{};
    PHX_CHECK(phx_mc_multiregion_edge_wedges(5, 3, 1, 3, 3, pts.data(), faces.data(), labels.data(),
                                             edges.data(), edge_faces.data(), edge_signs.data(),
                                             finite.data(), 8, &inc, &unc, border.data(), &link_cnt,
                                             links.data()) == PHX_MC_OK);
    PHX_CHECK(unc == 1);
    PHX_CHECK(link_cnt == 0);
  }

  // C3 regression: out-of-bounds indices in vertex_stars, shell_nesting, restore_volumes.
  {
    const std::array<int64_t, 3> faces = {0, 1, 2};
    const std::array<int64_t, 2> labels = {0, 1};
    const std::array<int64_t, 2> edges = {0, 1};
    const std::array<int64_t, 2> bad_ef = {0, 99};
    const std::array<uint8_t, 1> border = {0};
    std::array<uint8_t, 3> sing{}, incomp{};
    PHX_CHECK(phx_mc_multiregion_vertex_stars(
                  3, 1, 1, 2, 2, faces.data(), labels.data(), edges.data(), bad_ef.data(),
                  border.data(), sing.data(), incomp.data()) == PHX_MC_INVALID_ARGUMENT);
  }
  {
    const std::array<double, 9> pts = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0};
    const std::array<int64_t, 3> faces = {0, 1, 2};
    const std::array<int64_t, 2> labels = {0, 1};
    const std::array<uint8_t, 2> finite = {1, 0};
    const std::array<int64_t, 2> bad_comps = {0, 999999999LL};
    int32_t ok = 0;
    PHX_CHECK(phx_mc_multiregion_shell_nesting(3, 1, 3, 2, pts.data(), faces.data(), labels.data(),
                                               finite.data(), bad_comps.data(),
                                               &ok) == PHX_MC_INVALID_ARGUMENT);
    const std::array<int64_t, 3> bad_faces = {0, 1, 99};
    const std::array<int64_t, 2> good_comps = {0, 1};
    PHX_CHECK(phx_mc_multiregion_shell_nesting(3, 1, 3, 2, pts.data(), bad_faces.data(),
                                               labels.data(), finite.data(), good_comps.data(),
                                               &ok) == PHX_MC_INVALID_ARGUMENT);
  }
  {
    std::array<double, 9> pts = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0};
    const std::array<int64_t, 3> bad_faces = {0, 1, 5};
    const std::array<int64_t, 2> labels = {0, 1};
    const std::array<uint8_t, 2> finite = {1, 0};
    const std::array<int64_t, 1> act = {0};
    const std::array<double, 3> ref = {0.0, 0.0, 0.0};
    const std::array<double, 2> base = {0.0, 0.0};
    const std::array<int64_t, 1> free_idx = {0};
    double res = 0.0;
    int32_t restored = 0;
    PHX_CHECK(phx_mc_multiregion_restore_volumes(
                  3, 1, 2, 1, 1, 1, bad_faces.data(), labels.data(), finite.data(), act.data(),
                  ref.data(), base.data(), 1e-6, 1.0, free_idx.data(), free_idx.data(), pts.data(),
                  &res, &restored) == PHX_MC_INVALID_ARGUMENT);
  }
}

}  // namespace

int main() {
  test_freudenthal_extract_and_validation();
  test_tetrahedron_validation_and_nesting();
  test_distances_diameter_neck_aabb_2ring_restore();
  test_edge_wedges_degenerate_ref_and_bounds_guards();
  return 0;
}
