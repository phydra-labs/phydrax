// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// General 3D B-Rep Boolean & Partition engine over compact BrepSession operands
// with deterministic parallel execution and extensible curved SSI callback hook.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <vector>

#include "brep_session.hpp"

namespace phx::mc::brep {

enum class BooleanOp : int32_t {
  kUnion = 0,
  kIntersection = 1,
  kDifference = 2,
  kPartition = 3,
};

enum class BooleanStatus : int32_t {
  kOk = 0,
  kInvalidInput = 1,
  kTrimArrangeFailed = 2,
  kNonClosedOperand = 3,
  kUnresolved = 4,
};

// One 3D surface-surface intersection curve segment with UV lifts on both incident faces.
struct SsiSegment {
  std::array<double, 3> p0 = {0.0, 0.0, 0.0};
  std::array<double, 3> p1 = {0.0, 0.0, 0.0};
  std::vector<std::array<double, 2>> uv_a;
  std::vector<std::array<double, 2>> uv_b;
  int32_t curve_node = -1;
  double t0 = 0.0;
  double t1 = 1.0;
};

struct FacePairSsiResult {
  bool coincident = false;
  int8_t coincident_normal_sign = 0;  // +1 same normal, -1 opposite normal
  std::vector<SsiSegment> segments;
  // Optional extra UV-only splitting segments (e.g. coplanar boundary projections).
  std::vector<std::vector<std::array<double, 2>>> extra_cuts_a;
  std::vector<std::vector<std::array<double, 2>>> extra_cuts_b;
};

// Extensible general curved surface-surface intersection callback (cad_ssi hook).
// Return true on valid evaluation (even if no intersection), false on unresolved failure.
using CurvedSsiCallback =
    std::function<bool(const BrepSession& session_a, int32_t face_a, const BrepSession& session_b,
                       int32_t face_b, FacePairSsiResult& out)>;

struct FaceLineage {
  int8_t source_operand = 0;  // 0 = A, 1 = B
  int32_t source_face_id = -1;

  bool operator==(const FaceLineage&) const noexcept = default;
  auto operator<=>(const FaceLineage&) const noexcept = default;
};

struct BooleanOptions {
  int32_t parallelism = 1;
  double tolerance = 1e-9;
  CurvedSsiCallback curved_ssi = nullptr;
};

struct BooleanResult {
  BooleanStatus status = BooleanStatus::kOk;
  BrepSession session;
  std::vector<FaceLineage> face_lineage;
  int64_t broad_phase_pairs = 0;
  int64_t intersected_pairs = 0;
  int64_t touched_faces_a = 0;
  int64_t touched_faces_b = 0;
};

// Perform a 3D B-Rep Boolean or cellular Partition between committed BrepSessions A and B.
// Output session and face_lineage are canonically ordered and bit-identical across
// parallelism = 1, 2, 4, 8, ...
BooleanResult boolean_brep_sessions(const BrepSession& a, const BrepSession& b, BooleanOp op,
                                    const BooleanOptions& options = {});

}  // namespace phx::mc::brep
