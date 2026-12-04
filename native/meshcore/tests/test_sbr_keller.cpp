//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Batched SBR specular reflection + image-method visibility + Keller wedge
// diffraction C ABI unit tests (Layer 0).
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "check.hpp"
#include "phx_geom_base.h"

namespace {

struct BuiltBvh {
  std::vector<double> node_min, node_max, node_size;
  std::vector<int64_t> left, right, leaf, leaf_items;
  std::vector<double> item_min, item_max;
  int64_t node_count = 0;
  int64_t leaf_count = 0;
  int64_t leaf_width = 0;
  int64_t item_count = 0;

  phx_mc_bvh_tree_view view() const {
    return {node_count,        leaf_count,       leaf_width,     item_count,   node_min.data(),
            node_max.data(),   node_size.data(), left.data(),    right.data(), leaf.data(),
            leaf_items.data(), item_min.data(),  item_max.data()};
  }
};

BuiltBvh build_tri_bvh(const std::vector<double>& vertices, const std::vector<int32_t>& faces,
                       int64_t leaf_size = 2) {
  BuiltBvh bvh;
  bvh.leaf_width = leaf_size;
  bvh.item_count = static_cast<int64_t>(faces.size() / 3U);
  bvh.item_min.resize(static_cast<std::size_t>(bvh.item_count) * 3U);
  bvh.item_max.resize(static_cast<std::size_t>(bvh.item_count) * 3U);
  for (int64_t f = 0; f < bvh.item_count; ++f) {
    const std::size_t fu = static_cast<std::size_t>(f);
    double lo[3] = {std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity()};
    double hi[3] = {-std::numeric_limits<double>::infinity(),
                    -std::numeric_limits<double>::infinity(),
                    -std::numeric_limits<double>::infinity()};
    for (int c = 0; c < 3; ++c) {
      const std::size_t v = static_cast<std::size_t>(faces[3U * fu + static_cast<std::size_t>(c)]);
      for (int a = 0; a < 3; ++a) {
        lo[a] = std::min(lo[a], vertices[3U * v + static_cast<std::size_t>(a)]);
        hi[a] = std::max(hi[a], vertices[3U * v + static_cast<std::size_t>(a)]);
      }
    }
    for (int a = 0; a < 3; ++a) {
      bvh.item_min[3U * fu + static_cast<std::size_t>(a)] = lo[a];
      bvh.item_max[3U * fu + static_cast<std::size_t>(a)] = hi[a];
    }
  }
  const auto build = [&](auto&& self, std::vector<int64_t> items) -> int64_t {
    const int64_t node = static_cast<int64_t>(bvh.leaf.size());
    bvh.leaf.push_back(-1);
    bvh.left.push_back(-1);
    bvh.right.push_back(-1);
    double lo[3] = {std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity()};
    double hi[3] = {-std::numeric_limits<double>::infinity(),
                    -std::numeric_limits<double>::infinity(),
                    -std::numeric_limits<double>::infinity()};
    for (const int64_t item : items) {
      for (int a = 0; a < 3; ++a) {
        const auto idx = static_cast<std::size_t>(3 * item + a);
        lo[a] = std::min(lo[a], bvh.item_min[idx]);
        hi[a] = std::max(hi[a], bvh.item_max[idx]);
      }
    }
    bvh.node_min.insert(bvh.node_min.end(), lo, lo + 3);
    bvh.node_max.insert(bvh.node_max.end(), hi, hi + 3);
    bvh.node_size.push_back((hi[0] - lo[0]) + (hi[1] - lo[1]) + (hi[2] - lo[2]));
    if (static_cast<int64_t>(items.size()) <= bvh.leaf_width) {
      bvh.leaf[static_cast<std::size_t>(node)] =
          static_cast<int64_t>(bvh.leaf_items.size()) / bvh.leaf_width;
      for (int64_t slot = 0; slot < bvh.leaf_width; ++slot) {
        bvh.leaf_items.push_back(
            slot < static_cast<int64_t>(items.size()) ? items[static_cast<std::size_t>(slot)] : -1);
      }
      return node;
    }
    int axis = 0;
    for (int cand = 1; cand < 3; ++cand) {
      if (hi[cand] - lo[cand] > hi[axis] - lo[axis]) axis = cand;
    }
    std::sort(items.begin(), items.end(), [&](int64_t a, int64_t b) {
      const auto ia = static_cast<std::size_t>(3 * a + axis);
      const auto ib = static_cast<std::size_t>(3 * b + axis);
      return (bvh.item_min[ia] + bvh.item_max[ia]) < (bvh.item_min[ib] + bvh.item_max[ib]);
    });
    const auto half = static_cast<std::ptrdiff_t>(items.size() / 2U);
    const int64_t l = self(self, std::vector<int64_t>(items.begin(), items.begin() + half));
    const int64_t r = self(self, std::vector<int64_t>(items.begin() + half, items.end()));
    bvh.left[static_cast<std::size_t>(node)] = l;
    bvh.right[static_cast<std::size_t>(node)] = r;
    return node;
  };
  std::vector<int64_t> all_items(static_cast<std::size_t>(bvh.item_count));
  for (int64_t i = 0; i < bvh.item_count; ++i) {
    all_items[static_cast<std::size_t>(i)] = i;
  }
  build(build, std::move(all_items));
  bvh.node_count = static_cast<int64_t>(bvh.leaf.size());
  bvh.leaf_count = static_cast<int64_t>(bvh.leaf_items.size()) / bvh.leaf_width;
  return bvh;
}

// Independent FNV-1a 64-bit reference matching phydrax.geometry._path_discovery._hash_path.
uint64_t reference_path_hash(int32_t bounce_count, const std::vector<int32_t>& kinds,
                             const std::vector<int32_t>& faces, const std::vector<int32_t>& edges) {
  uint64_t h = 0xcbf29ce484222325ULL;
  auto feed = [&](int32_t token) {
    const auto u = static_cast<uint64_t>(static_cast<int64_t>(token));
    for (int shift = 0; shift < 64; shift += 8) {
      h ^= (u >> shift) & 0xFFULL;
      h *= 0x100000001b3ULL;
    }
  };
  feed(bounce_count);
  for (const int32_t k : kinds)
    feed(k);
  for (const int32_t f : faces)
    feed(f);
  for (const int32_t e : edges)
    feed(e);
  return h;
}

struct OutputBuffers {
  std::vector<double> vertices;
  std::vector<double> normals;
  std::vector<int32_t> face_indices;
  std::vector<int32_t> edge_indices;
  std::vector<int32_t> interaction_kinds;
  std::vector<int32_t> object_indices;
  std::vector<uint8_t> valid_mask;
  std::vector<int32_t> bounce_counts;
  std::vector<uint64_t> path_hashes;

  phx_mc_sbr_keller_output bind(int32_t max_paths, int32_t max_bounces) {
    const auto mp = static_cast<std::size_t>(max_paths);
    const auto mb = static_cast<std::size_t>(max_bounces);
    vertices.assign(mp * (mb + 2U) * 3U, -999.0);
    normals.assign(mp * mb * 3U, -999.0);
    face_indices.assign(mp * mb, -999);
    edge_indices.assign(mp * mb, -999);
    interaction_kinds.assign(mp * mb, -999);
    object_indices.assign(mp * mb, -999);
    valid_mask.assign(mp, 99u);
    bounce_counts.assign(mp, -999);
    path_hashes.assign(mp, 999ULL);

    phx_mc_sbr_keller_output out{};
    out.vertices = vertices.data();
    out.normals = mb > 0U ? normals.data() : nullptr;
    out.face_indices = mb > 0U ? face_indices.data() : nullptr;
    out.edge_indices = mb > 0U ? edge_indices.data() : nullptr;
    out.interaction_kinds = mb > 0U ? interaction_kinds.data() : nullptr;
    out.object_indices = mb > 0U ? object_indices.data() : nullptr;
    out.valid_mask = valid_mask.data();
    out.bounce_counts = bounce_counts.data();
    out.path_hashes = path_hashes.data();
    return out;
  }
};

phx_mc_sbr_keller_request default_request(const phx_mc_bvh_tree_view* tree,
                                          const std::vector<double>& verts,
                                          const std::vector<int32_t>& faces) {
  phx_mc_sbr_keller_request req{};
  req.tree = tree;
  req.vertex_count = static_cast<int64_t>(verts.size() / 3U);
  req.vertices = verts.data();
  req.faces = faces.data();
  req.max_bounces = 2;
  req.max_paths = 16;
  req.num_rays = 64;
  req.include_los = 1;
  req.include_specular = 1;
  req.include_diffraction = 0;
  req.visibility_tolerance = 1.0e-5;
  req.stack_capacity = 64;
  req.max_traversal_steps = 0;
  req.determinant_tolerance = 1.0e-12;
  req.barycentric_tolerance = 1.0e-9;
  req.forward_tolerance = 1.0e-9;
  req.tie_tolerance = 1.0e-9;
  req.parallelism = 1;
  return req;
}

void test_los_clear_occluded_and_short_segment() {
  // Single occluding quad at x = 0, y in [-1, 1], z in [-1, 1].
  const std::vector<double> verts = {
      0.0, -1.0, -1.0,  // 0
      0.0, 1.0,  -1.0,  // 1
      0.0, 1.0,  1.0,   // 2
      0.0, -1.0, 1.0,   // 3
  };
  const std::vector<int32_t> faces = {0, 1, 2, 0, 2, 3};
  const BuiltBvh bvh = build_tri_bvh(verts, faces, 1);
  const phx_mc_bvh_tree_view view = bvh.view();

  // 1. Clear LoS above the quad (z = 2).
  {
    phx_mc_sbr_keller_request req = default_request(&view, verts, faces);
    req.tx[0] = -2.0;
    req.tx[1] = 0.0;
    req.tx[2] = 2.0;
    req.rx[0] = 2.0;
    req.rx[1] = 0.0;
    req.rx[2] = 2.0;
    req.max_bounces = 0;
    req.include_specular = 0;
    OutputBuffers buf;
    phx_mc_sbr_keller_output out = buf.bind(req.max_paths, req.max_bounces);
    PHX_CHECK(phx_mc_bvh_sbr_keller_discover(&req, &out) == PHX_MC_OK);
    PHX_CHECK(out.valid_path_count == 1);
    PHX_CHECK(out.total_discovered_count == 1);
    PHX_CHECK(out.discovery_overflow == 0);
    PHX_CHECK(buf.valid_mask[0] == 1u);
    PHX_CHECK(buf.bounce_counts[0] == 0);
    PHX_CHECK(buf.path_hashes[0] == reference_path_hash(0, {}, {}, {}));
    PHX_CHECK_NEAR(buf.vertices[0], -2.0, 1.0e-12);
    PHX_CHECK_NEAR(buf.vertices[3], 2.0, 1.0e-12);
  }

  // 2. Occluded LoS through the quad (z = 0).
  {
    phx_mc_sbr_keller_request req = default_request(&view, verts, faces);
    req.tx[0] = -2.0;
    req.tx[1] = 0.0;
    req.tx[2] = 0.0;
    req.rx[0] = 2.0;
    req.rx[1] = 0.0;
    req.rx[2] = 0.0;
    req.max_bounces = 0;
    req.include_specular = 0;
    OutputBuffers buf;
    phx_mc_sbr_keller_output out = buf.bind(req.max_paths, req.max_bounces);
    PHX_CHECK(phx_mc_bvh_sbr_keller_discover(&req, &out) == PHX_MC_OK);
    PHX_CHECK(out.valid_path_count == 0);
    PHX_CHECK(out.total_discovered_count == 0);
  }

  // 3. Short segment <= 2 * visibility_tolerance must be rejected!
  {
    phx_mc_sbr_keller_request req = default_request(&view, verts, faces);
    req.visibility_tolerance = 1.0e-3;
    req.tx[0] = -2.0;
    req.tx[1] = 0.0;
    req.tx[2] = 2.0;
    req.rx[0] = -2.0 + 1.5e-3;  // <= 2 * 1e-3
    req.rx[1] = 0.0;
    req.rx[2] = 2.0;
    req.max_bounces = 0;
    req.include_specular = 0;
    OutputBuffers buf;
    phx_mc_sbr_keller_output out = buf.bind(req.max_paths, req.max_bounces);
    PHX_CHECK(phx_mc_bvh_sbr_keller_discover(&req, &out) == PHX_MC_OK);
    PHX_CHECK(out.valid_path_count == 0);
  }
}

void test_specular_single_mirror_and_corner_reflector() {
  // Orthogonal corner reflector:
  //   Mirror A (object 10): z = 0, x in [0, 4], y in [-2, 2], normal +z
  //   Mirror B (object 20): x = 4, y in [-2, 2], z in [0, 4], normal -x
  const std::vector<double> verts = {
      // Mirror A (triangles 0, 1)
      0.0,
      -2.0,
      0.0,  // 0
      4.0,
      -2.0,
      0.0,  // 1
      4.0,
      2.0,
      0.0,  // 2
      0.0,
      2.0,
      0.0,  // 3
      // Mirror B (triangles 2, 3)
      4.0,
      -2.0,
      0.0,  // 4
      4.0,
      2.0,
      0.0,  // 5
      4.0,
      2.0,
      4.0,  // 6
      4.0,
      -2.0,
      4.0,  // 7
  };
  const std::vector<int32_t> faces = {
      0, 1, 2,  // face 0 (Mirror A)
      0, 2, 3,  // face 1 (Mirror A)
      4, 6, 5,  // face 2 (Mirror B, outward normal -x)
      4, 7, 6,  // face 3 (Mirror B, outward normal -x)
  };
  const std::vector<int32_t> obj_ids = {10, 10, 20, 20};
  const BuiltBvh bvh = build_tri_bvh(verts, faces, 2);
  const phx_mc_bvh_tree_view view = bvh.view();

  // Tx = (1, 0, 2), Rx = (2, 0, 1):
  //   - LoS: clear
  //   - 1-bounce off Mirror A (z=0): bounce at (1 + 2/3, 0, 0) = (5/3, 0, 0)
  //   - 1-bounce off Mirror B (x=4): bounce at (4, 0, 2 - 3/5) = (4, 0, 1.4)
  //   - 2-bounce off A then B: image of Tx across z=0 is (1, 0, -2), across x=4 is (7, 0, -2).
  //     Segment from (7,0,-2) to Rx(2,0,1) crosses x=4 at t=3/5 -> (4, 0, -0.2) (z<0, outside B).
  //   Use Tx = (1, 0, 1), Rx = (2, 0, 3):
  //     Image across z=0: (1, 0, -1). Image across x=4: (7, 0, -1).
  //     Line from (7,0,-1) to (2,0,3): x(t)=7-5t=4 => t=0.6 => z=-1+4*0.6=1.4 (inside B [0,4]!).
  //     Line from (1,0,-1) to (4,0,1.4): z(s)=-1+2.4s=0 => s=5/12 => x=1+3*(5/12)=2.25 (inside A!).
  //     Exact 2-bounce sequence: A (2.25, 0, 0) -> B (4, 0, 1.4)!
  phx_mc_sbr_keller_request req = default_request(&view, verts, faces);
  req.face_object_ids = obj_ids.data();
  req.tx[0] = 1.0;
  req.tx[1] = 0.0;
  req.tx[2] = 1.0;
  req.rx[0] = 2.0;
  req.rx[1] = 0.0;
  req.rx[2] = 3.0;
  req.max_bounces = 2;
  req.max_paths = 16;
  req.num_rays = 256;

  OutputBuffers buf;
  phx_mc_sbr_keller_output out = buf.bind(req.max_paths, req.max_bounces);
  PHX_CHECK(phx_mc_bvh_sbr_keller_discover(&req, &out) == PHX_MC_OK);
  PHX_CHECK(out.valid_path_count >= 4);
  PHX_CHECK(out.discovery_overflow == 0);

  bool found_los = false;
  bool found_a = false;
  bool found_b = false;
  bool found_ab = false;
  for (int32_t i = 0; i < out.valid_path_count; ++i) {
    const auto iu = static_cast<std::size_t>(i);
    PHX_CHECK(buf.valid_mask[iu] == 1u);
    const int32_t nb = buf.bounce_counts[iu];
    // Verify canonical ascending (bounce_count, path_hash) sort order.
    if (i > 0) {
      const auto prev = static_cast<std::size_t>(i - 1);
      PHX_CHECK(buf.bounce_counts[prev] < nb ||
                (buf.bounce_counts[prev] == nb && buf.path_hashes[prev] <= buf.path_hashes[iu]));
    }
    // Verify path hash matches independent reference.
    std::vector<int32_t> ks(static_cast<std::size_t>(nb));
    std::vector<int32_t> fs(static_cast<std::size_t>(nb));
    std::vector<int32_t> es(static_cast<std::size_t>(nb));
    for (int32_t b = 0; b < nb; ++b) {
      const std::size_t off = iu * 2U + static_cast<std::size_t>(b);
      ks[static_cast<std::size_t>(b)] = buf.interaction_kinds[off];
      fs[static_cast<std::size_t>(b)] = buf.face_indices[off];
      es[static_cast<std::size_t>(b)] = buf.edge_indices[off];
    }
    PHX_CHECK(buf.path_hashes[iu] == reference_path_hash(nb, ks, fs, es));

    const double* vbase = &buf.vertices[iu * 4U * 3U];
    if (nb == 0) {
      found_los = true;
    } else if (nb == 1 && buf.object_indices[iu * 2U] == 10) {
      found_a = true;
      // 1-bounce off z=0 between (1,0,1) and (2,0,3): t=1/4 -> x = 1.25, y = 0, z = 0.
      PHX_CHECK_NEAR(vbase[3], 1.25, 1.0e-9);
      PHX_CHECK_NEAR(vbase[4], 0.0, 1.0e-9);
      PHX_CHECK_NEAR(vbase[5], 0.0, 1.0e-9);
    } else if (nb == 1 && buf.object_indices[iu * 2U] == 20) {
      found_b = true;
      // 1-bounce off x=4 between (1,0,1) and (2,0,3): t=3/5 -> x = 4, y = 0, z = 2.2.
      PHX_CHECK_NEAR(vbase[3], 4.0, 1.0e-9);
      PHX_CHECK_NEAR(vbase[4], 0.0, 1.0e-9);
      PHX_CHECK_NEAR(vbase[5], 2.2, 1.0e-9);
    } else if (nb == 2 && buf.object_indices[iu * 2U] == 10 &&
               buf.object_indices[iu * 2U + 1U] == 20) {
      found_ab = true;
      PHX_CHECK_NEAR(vbase[3], 2.25, 1.0e-9);
      PHX_CHECK_NEAR(vbase[4], 0.0, 1.0e-9);
      PHX_CHECK_NEAR(vbase[5], 0.0, 1.0e-9);
      PHX_CHECK_NEAR(vbase[6], 4.0, 1.0e-9);
      PHX_CHECK_NEAR(vbase[7], 0.0, 1.0e-9);
      PHX_CHECK_NEAR(vbase[8], 1.4, 1.0e-9);
    }
  }
  PHX_CHECK(found_los);
  PHX_CHECK(found_a);
  PHX_CHECK(found_b);
  PHX_CHECK(found_ab);

  // Bitwise determinism across parallelism = 1, 2, 4.
  for (const int32_t p : {2, 4}) {
    req.parallelism = p;
    OutputBuffers bufp;
    phx_mc_sbr_keller_output outp = bufp.bind(req.max_paths, req.max_bounces);
    PHX_CHECK(phx_mc_bvh_sbr_keller_discover(&req, &outp) == PHX_MC_OK);
    PHX_CHECK(outp.valid_path_count == out.valid_path_count);
    PHX_CHECK(outp.total_discovered_count == out.total_discovered_count);
    PHX_CHECK(bufp.valid_mask == buf.valid_mask);
    PHX_CHECK(bufp.bounce_counts == buf.bounce_counts);
    PHX_CHECK(bufp.path_hashes == buf.path_hashes);
    PHX_CHECK(bufp.face_indices == buf.face_indices);
    PHX_CHECK(bufp.edge_indices == buf.edge_indices);
    PHX_CHECK(bufp.interaction_kinds == buf.interaction_kinds);
    PHX_CHECK(bufp.object_indices == buf.object_indices);
    for (std::size_t k = 0; k < buf.vertices.size(); ++k) {
      PHX_CHECK(std::bit_cast<uint64_t>(bufp.vertices[k]) ==
                std::bit_cast<uint64_t>(buf.vertices[k]));
    }
  }

  // Test max_paths truncation & overflow flag (max_paths = 2 while >= 4 paths exist).
  {
    req.parallelism = 2;
    req.max_paths = 2;
    OutputBuffers buf2;
    phx_mc_sbr_keller_output out2 = buf2.bind(req.max_paths, req.max_bounces);
    PHX_CHECK(phx_mc_bvh_sbr_keller_discover(&req, &out2) == PHX_MC_OK);
    PHX_CHECK(out2.valid_path_count == 2);
    PHX_CHECK(out2.total_discovered_count == out.total_discovered_count);
    PHX_CHECK(out2.discovery_overflow == 1);
    PHX_CHECK(buf2.path_hashes[0] == buf.path_hashes[0]);
    PHX_CHECK(buf2.path_hashes[1] == buf.path_hashes[1]);
  }
}

void test_keller_diffraction_and_unresolved_ray() {
  // Knife-edge screen at x = 0, y in [-2, 2], z in [-2, 0] with top diffracting free edge
  // along (0, y, 0) for y in [-2, 2] (axis +y, length 4).
  const std::vector<double> verts = {
      0.0, -2.0, -2.0,  // 0
      0.0, 2.0,  -2.0,  // 1
      0.0, 2.0,  0.0,   // 2
      0.0, -2.0, 0.0,   // 3
  };
  const std::vector<int32_t> faces = {0, 1, 2, 0, 2, 3};
  const std::vector<int32_t> obj_ids = {7, 7};
  const BuiltBvh bvh = build_tri_bvh(verts, faces, 1);
  const phx_mc_bvh_tree_view view = bvh.view();

  // Edge 0: free top edge from (0, -2, 0) along +y length 4, normal0 = (-1, 0, 0),
  //         normal_n = (1, 0, 0). Exterior bisector points along +z (0, 0, 1).
  // Edge 1: 2-face wedge edge at (0, -2, 0) with normals (-1, 0, 0) and (0, 0, 1) -> bisector
  //         normalized (-1, 0, 1).
  const double edge_starts[6] = {0.0, -2.0, 0.0, 0.0, -2.0, 0.0};
  const double edge_axes[6] = {0.0, 1.0, 0.0, 0.0, 1.0, 0.0};
  const double edge_lengths[2] = {4.0, 4.0};
  const double edge_n0[6] = {-1.0, 0.0, 0.0, -1.0, 0.0, 0.0};
  const double edge_nn[6] = {1.0, 0.0, 0.0, 0.0, 0.0, 1.0};
  const uint8_t edge_free[2] = {1u, 0u};
  const int32_t edge_f0[2] = {1, 1};

  // Tx = (-2, -1, -0.5), Rx = (2, 1, -0.5):
  //   - LoS is occluded by screen (z = -0.5 < 0).
  //   - Diffracted ray crosses top edge z = 0 symmetrically at y = 0 -> (0, 0, 0)!
  phx_mc_sbr_keller_request req = default_request(&view, verts, faces);
  req.face_object_ids = obj_ids.data();
  req.tx[0] = -2.0;
  req.tx[1] = -1.0;
  req.tx[2] = -0.5;
  req.rx[0] = 2.0;
  req.rx[1] = 1.0;
  req.rx[2] = -0.5;
  req.max_bounces = 1;
  req.max_paths = 8;
  req.num_rays = 0;
  req.include_los = 1;
  req.include_specular = 0;
  req.include_diffraction = 1;
  req.edge_count = 2;
  req.edge_starts = edge_starts;
  req.edge_axes = edge_axes;
  req.edge_lengths = edge_lengths;
  req.edge_normal_zero = edge_n0;
  req.edge_normal_n = edge_nn;
  req.edge_is_free = edge_free;
  req.edge_face_zero = edge_f0;

  OutputBuffers buf;
  phx_mc_sbr_keller_output out = buf.bind(req.max_paths, req.max_bounces);
  PHX_CHECK(phx_mc_bvh_sbr_keller_discover(&req, &out) == PHX_MC_OK);
  PHX_CHECK(out.valid_path_count == 2);
  PHX_CHECK(out.discovery_overflow == 0);
  for (int32_t i = 0; i < 2; ++i) {
    const auto iu = static_cast<std::size_t>(i);
    PHX_CHECK(buf.valid_mask[iu] == 1u);
    PHX_CHECK(buf.bounce_counts[iu] == 1);
    PHX_CHECK(buf.interaction_kinds[iu] == PHX_MC_PATH_INTERACTION_DIFFRACTION);
    PHX_CHECK(buf.face_indices[iu] == 1);
    PHX_CHECK(buf.object_indices[iu] == 7);
    const double* p_diff = &buf.vertices[iu * 3U * 3U + 3U];
    PHX_CHECK_NEAR(p_diff[0], 0.0, 1.0e-12);
    PHX_CHECK_NEAR(p_diff[1], 0.0, 1.0e-12);
    PHX_CHECK_NEAR(p_diff[2], 0.0, 1.0e-12);
    PHX_CHECK(buf.path_hashes[iu] == reference_path_hash(1, {PHX_MC_PATH_INTERACTION_DIFFRACTION},
                                                         {1}, {buf.edge_indices[iu]}));
  }

  // Unresolved visibility ray reporting: max_traversal_steps = 1 on a 2-leaf (3-node) BVH
  // forces PHX_MC_RAY_TRAVERSAL_CAPACITY_EXHAUSTED -> PHX_MC_UNRESOLVED!
  // H1 regression: output buffers must be initialized (not caller sentinel garbage).
  {
    req.max_traversal_steps = 1;
    OutputBuffers buf_u;
    phx_mc_sbr_keller_output out_u = buf_u.bind(req.max_paths, req.max_bounces);
    PHX_CHECK(phx_mc_bvh_sbr_keller_discover(&req, &out_u) == PHX_MC_UNRESOLVED);
    PHX_CHECK(out_u.unresolved_ray_status == PHX_MC_RAY_TRAVERSAL_CAPACITY_EXHAUSTED);
    PHX_CHECK(out_u.valid_path_count == 0);
    PHX_CHECK(out_u.total_discovered_count == 0);
    for (uint8_t v : buf_u.valid_mask)
      PHX_CHECK(v == 0u);
    for (int32_t b : buf_u.bounce_counts)
      PHX_CHECK(b == 0);
    for (uint64_t h : buf_u.path_hashes)
      PHX_CHECK(h == 0ULL);
    for (double x : buf_u.vertices)
      PHX_CHECK(x == 0.0);
    for (int32_t f : buf_u.face_indices)
      PHX_CHECK(f == -1);
  }

  // Invalid argument refusals.
  {
    phx_mc_sbr_keller_output dummy{};
    PHX_CHECK(phx_mc_bvh_sbr_keller_discover(nullptr, &dummy) == PHX_MC_INVALID_ARGUMENT);
    phx_mc_sbr_keller_request bad = req;
    bad.max_traversal_steps = 0;
    bad.visibility_tolerance = 0.0;
    OutputBuffers buf_b;
    phx_mc_sbr_keller_output out_b = buf_b.bind(bad.max_paths, bad.max_bounces);
    PHX_CHECK(phx_mc_bvh_sbr_keller_discover(&bad, &out_b) == PHX_MC_INVALID_ARGUMENT);
  }
}

}  // namespace

int main() {
  test_los_clear_occluded_and_short_segment();
  test_specular_single_mirror_and_corner_reflector();
  test_keller_diffraction_and_unresolved_ray();
  return phx::mc::test::finish("test_sbr_keller");
}
