// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include "metric_adapt3d.hpp"

namespace phx::mc::metric {

using BoxPoint = std::array<double, 3>;
using BoxCell = std::array<std::int32_t, 4>;
struct ScalarBoxSample {
  std::int32_t cell = -1;
  double log_rate = 0.0;  // Half the physical log metric (isotropic).
  BoxPoint gradient{};
};

// Numeric proposals only. The transaction separately binds exact source
// carriers, transported metric, walls, volume coverage and ancestry.
class ScalarBoxField {
 public:
  bool prepare(const AdaptInput& input, const BoxPoint& low, const BoxPoint& high,
               const CarrierBoxGrid* shared_grid = nullptr);
  bool sample(const BoxPoint& x, ScalarBoxSample& sample) const;
  BoxPoint low{}, high{};
  // Extremes of the source vertex log rates. The log-P1 field interpolates
  // them, so every sample lies in this closed interval.
  double minimum_log_rate = 0.0, maximum_log_rate = 0.0;

 private:
  struct Element {
    BoxPoint origin;
    std::array<BoxPoint, 4> gradients;
    double log_rate;
    BoxPoint log_gradient;
  };
  bool ensure_element(std::size_t id) const;

  std::span<const double> source_points_;
  std::span<const std::int64_t> source_cells_;
  std::span<const double> source_logs_;
  mutable std::vector<Element> tets_;
  mutable std::vector<std::uint8_t> ready_;
  CarrierBoxGrid owned_boxes_;
  const CarrierBoxGrid* boxes_ = nullptr;
};

struct ScalarBoxSites {
  std::vector<BoxPoint> points;
  std::vector<ScalarBoxSample> samples;
  std::vector<BoxCell> cells;
};

// Output resources of one proposal, independent of the source size.
inline constexpr std::size_t kMaxScalarSites = 400'000;
inline constexpr std::size_t kMaxScalarCells = 2'500'000;

// Expected geometric/resource refusals decline a proposal. Fatal native
// errors must reach the C boundary rather than trigger another algorithm.
bool scalar_topology_accepted(std::int32_t status);

// Seed a coarse lattice of the box and split its metric-long edges at
// separated metric midpoints, sampling the source field at every new site;
// then rebuild the 12 seams in integrated metric length. The source vertices
// are not retained, so refinement and coarsening use the same construction.
// Candidate rows are deterministic, not original IDs.
bool seed_scalar_box(const AdaptInput& input, const ScalarBoxField& field, ScalarBoxSites& sites);
bool fill_scalar_wall_gaps(const ScalarBoxField& field, ScalarBoxSites& sites);

// Append separated metric midpoints of the edges of sites.cells longer than
// `threshold` (at least the band's upper length) in metric length, longest
// first, each at least `separation` in metric length from every site.
// Returns the number appended, or -1 when the field, cells or site budget
// refuse the proposal. sites.cells is left as given.
std::int64_t split_scalar_edges(const ScalarBoxField& field, ScalarBoxSites& sites,
                                double separation, double threshold);

// Fraction of the distinct edges of sites.cells longer than `threshold` in
// metric length; -1 for malformed cells or rates.
double scalar_long_edge_fraction(const ScalarBoxSites& sites, double threshold);

// Alternate exact point-set triangulation with source-weighted circumcenter
// relocation on each point's actual box stratum; leave the last *pre-move*
// connectivity in sites.cells, as used by the subsequent continuous repair.
bool relax_scalar_box(const ScalarBoxField& field, ScalarBoxSites& sites, int sweeps);

// Replace only changed local chambers with the same oriented exterior;
// unchanged chambers and the entire rejected cell bank retain their rows.
bool retile_scalar_defects(const ScalarBoxField& field, std::span<const BoxPoint> points,
                           std::vector<BoxCell>& cells, std::span<const std::int32_t> seed_cells);

// Correct strict edge-band and Euclidean mean-ratio deficits on a fixed
// positive connectivity; every trial recomputes the log-P1 source field.
bool correct_scalar_box(const ScalarBoxField& field, ScalarBoxSites& sites, double lower);

}  // namespace phx::mc::metric
