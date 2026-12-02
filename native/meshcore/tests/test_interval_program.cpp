// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Behavioral contract for outward interval-program execution and whole-program
// validation before writes. No execution-accounting policy is exercised here.
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <random>
#include <vector>

#include "check.hpp"
#include "elementary.hpp"
#include "floating_point_mode.hpp"
#include "interval_program.hpp"
#include "phx_geom_base.h"

namespace {

constexpr std::int64_t kGather = 1;
constexpr std::int64_t kAdd = 2;
constexpr std::int64_t kSubtract = 3;
constexpr std::int64_t kSubtractSame = 4;
constexpr std::int64_t kMultiply = 5;
constexpr std::int64_t kNegate = 6;
constexpr std::int64_t kReduceSum = 7;
constexpr std::int64_t kSine = 8;
constexpr std::int64_t kCosine = 9;
constexpr std::int64_t kSqrt = 10;
constexpr std::int64_t kReciprocal = 11;
constexpr std::int64_t kSquare = 12;
constexpr std::int64_t kCompare = 13;
constexpr std::int64_t kSelect = 14;
constexpr std::int64_t kMaximum = 15;
constexpr std::int64_t kMinimum = 16;
constexpr std::int64_t kExp = 17;
constexpr std::int64_t kLog = 18;
constexpr std::int64_t kEqual = 19;
constexpr std::int64_t kAbsolute = 20;
constexpr std::int64_t kExtremumPair = 21;
constexpr std::int64_t kExtremumReduce = 22;
constexpr std::int64_t kDecide = 23;
constexpr std::int64_t kAttain = 24;
constexpr std::int64_t kDivideElementwise = 25;
constexpr std::int64_t kAtan = 26;
constexpr std::int64_t kPowerElementwise = 27;
constexpr std::int64_t kTan = 28;
constexpr double kInfinity = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kLargest = std::numeric_limits<double>::max();
constexpr double kSmallest = std::numeric_limits<double>::denorm_min();
constexpr double kEpsilon = std::numeric_limits<double>::epsilon();
constexpr double kPi = 3.141592653589793;
constexpr double kTwoPi = 2.0 * kPi;
constexpr std::int64_t kMax = std::numeric_limits<std::int64_t>::max();

std::uint64_t bits(double value) { return std::bit_cast<std::uint64_t>(value); }
double from_bits(std::uint64_t value) { return std::bit_cast<double>(value); }
bool same(double a, double b) { return bits(a) == bits(b); }

double step_down(double value) {
  if (std::isnan(value) || value == -kInfinity) return value;
  if (value == 0.0) return -kSmallest;
  return from_bits(value > 0.0 ? bits(value) - 1 : bits(value) + 1);
}

double step_up(double value) {
  if (std::isnan(value) || value == kInfinity) return value;
  if (value == 0.0) return kSmallest;
  return from_bits(value > 0.0 ? bits(value) + 1 : bits(value) - 1);
}

double steps_down(double value, int count) {
  for (int step = 0; step < count; ++step)
    value = step_down(value);
  return value;
}

double numpy_minimum(double first, double second) {
  if (std::isnan(first)) return first;
  if (std::isnan(second)) return second;
  if (first == second) return std::signbit(first) ? first : second;
  return first < second ? first : second;
}

double numpy_maximum(double first, double second) {
  if (std::isnan(first)) return first;
  if (std::isnan(second)) return second;
  if (first == second) return std::signbit(first) ? second : first;
  return first > second ? first : second;
}

double endpoint_product(double first, double second) {
  if ((first == 0.0 && std::isinf(second)) || (std::isinf(first) && second == 0.0)) return 0.0;
  return first * second;
}

struct Program {
  std::vector<std::int64_t> rows;
  std::vector<std::int64_t> indices;
  std::vector<double> parameters;
  std::vector<double> lower;
  std::vector<double> upper;

  std::int64_t count() const { return static_cast<std::int64_t>(rows.size() / 8); }
  void row(std::int64_t opcode, std::int64_t out, std::int64_t size, std::int64_t a,
           std::int64_t a_index, std::int64_t b, std::int64_t b_index, std::int64_t aux) {
    rows.insert(rows.end(), {opcode, out, size, a, a_index, b, b_index, aux});
  }
  std::int64_t values(std::initializer_list<std::array<double, 2>> entries) {
    const auto offset = static_cast<std::int64_t>(lower.size());
    for (const auto& entry : entries) {
      lower.push_back(entry[0]);
      upper.push_back(entry[1]);
    }
    return offset;
  }
  std::int64_t slots(std::int64_t size) {
    const auto offset = static_cast<std::int64_t>(lower.size());
    lower.insert(lower.end(), static_cast<std::size_t>(size), 12345.0);
    upper.insert(upper.end(), static_cast<std::size_t>(size), -12345.0);
    return offset;
  }
  std::int64_t index(std::initializer_list<std::int64_t> entries) {
    const auto offset = static_cast<std::int64_t>(indices.size());
    indices.insert(indices.end(), entries);
    return offset;
  }
  std::int64_t parameter(double value) {
    parameters.push_back(value);
    return static_cast<std::int64_t>(parameters.size()) - 1;
  }
};

std::int32_t execute(Program& program) {
  std::vector<double> prepared_lower = program.lower, prepared_upper = program.upper;
  phx::mc::PreparedIntervalProgram prepared;
  const auto bound =
      prepared.bind(program.rows.data(), program.count(), program.indices.data(),
                    static_cast<std::int64_t>(program.indices.size()), program.parameters.data(),
                    static_cast<std::int64_t>(program.parameters.size()),
                    static_cast<std::int64_t>(program.lower.size()));
  const auto status = phx_mc_interval_program_execute(
      program.rows.data(), program.count(), program.indices.data(),
      static_cast<std::int64_t>(program.indices.size()), program.parameters.data(),
      static_cast<std::int64_t>(program.parameters.size()), program.lower.data(),
      program.upper.data(), static_cast<std::int64_t>(program.lower.size()));
  if (bound == PHX_MC_OK) {
    PHX_CHECK(prepared.execute(prepared_lower.data(), prepared_upper.data(),
                               static_cast<std::int64_t>(prepared_lower.size())) == status);
    for (size_t i = 0; i < prepared_lower.size(); ++i) {
      PHX_CHECK(same(prepared_lower[i], program.lower[i]));
      PHX_CHECK(same(prepared_upper[i], program.upper[i]));
    }
  } else {
    PHX_CHECK(bound == status);
  }
  return status;
}

void reference(const Program& program, std::vector<double>& lower, std::vector<double>& upper) {
  lower = program.lower;
  upper = program.upper;
  for (std::int64_t row_index = 0; row_index < program.count(); ++row_index) {
    const std::int64_t* fields = program.rows.data() + row_index * 8;
    const std::int64_t opcode = fields[0], out = fields[1], size = fields[2], a = fields[3];
    const std::int64_t ai = fields[4], b = fields[5], bi = fields[6], aux = fields[7];
    const auto at = [&](std::int64_t offset, std::int64_t index, std::int64_t element) {
      return static_cast<std::size_t>(
          offset +
          (index < 0 ? element : program.indices[static_cast<std::size_t>(index + element)]));
    };
    for (std::int64_t element = 0; element < size; ++element) {
      const std::size_t target = static_cast<std::size_t>(out + element);
      if (opcode == kReduceSum) {
        const std::int64_t base = a + element * aux;
        double low_sum = 0.0, high_sum = 0.0, scale = 0.0;
        bool nonnegative = true, nonpositive = true;
        for (std::int64_t term = 0; term < aux; ++term) {
          low_sum += lower[static_cast<std::size_t>(base + term)];
          high_sum += upper[static_cast<std::size_t>(base + term)];
        }
        for (std::int64_t term = 0; term < aux; ++term) {
          scale += numpy_maximum(std::fabs(lower[static_cast<std::size_t>(base + term)]),
                                 std::fabs(upper[static_cast<std::size_t>(base + term)]));
          nonnegative = nonnegative && lower[static_cast<std::size_t>(base + term)] >= 0.0;
          nonpositive = nonpositive && upper[static_cast<std::size_t>(base + term)] <= 0.0;
        }
        const double gamma = program.parameters[static_cast<std::size_t>(bi)];
        const double low = step_down(low_sum - gamma * scale);
        const double high = step_up(high_sum + gamma * scale);
        lower[target] = nonnegative ? numpy_maximum(low, 0.0) : low;
        upper[target] = nonpositive ? numpy_minimum(high, 0.0) : high;
        continue;
      }
      const std::size_t x = at(a, ai, element);
      const double al = lower[x], ah = upper[x];
      if (opcode == kGather) {
        lower[target] = al;
        upper[target] = ah;
      } else if (opcode == kNegate) {
        lower[target] = -ah;
        upper[target] = -al;
      } else if (opcode == kSine || opcode == kCosine) {
        const phx::mc::elementary::Enclosure interval =
            opcode == kSine ? phx::mc::elementary::sin(al, ah) : phx::mc::elementary::cos(al, ah);
        lower[target] = interval.lower;
        upper[target] = interval.upper;
      } else {
        const std::size_t y = at(b, bi, element);
        const double bl = lower[y], bh = upper[y];
        if (opcode == kAdd) {
          const double low = al + bl, high = ah + bh;
          const double rounded_low = step_down(low), rounded_high = step_up(high);
          lower[target] = std::isnan(low)          ? -kInfinity
                          : al >= 0.0 && bl >= 0.0 ? numpy_maximum(rounded_low, 0.0)
                                                   : rounded_low;
          upper[target] = std::isnan(high)         ? kInfinity
                          : ah <= 0.0 && bh <= 0.0 ? numpy_minimum(rounded_high, 0.0)
                                                   : rounded_high;
        } else if (opcode == kMultiply) {
          const double ll = endpoint_product(al, bl), lu = endpoint_product(al, bh);
          const double ul = endpoint_product(ah, bl), uu = endpoint_product(ah, bh);
          if (std::isnan(ll) || std::isnan(lu) || std::isnan(ul) || std::isnan(uu)) {
            lower[target] = -kInfinity;
            upper[target] = kInfinity;
          } else {
            lower[target] = step_down(numpy_minimum(numpy_minimum(ll, lu), numpy_minimum(ul, uu)));
            upper[target] = step_up(numpy_maximum(numpy_maximum(ll, lu), numpy_maximum(ul, uu)));
          }
        } else {
          const double difference_lower = al - bh, difference_upper = ah - bl;
          double low = std::isnan(difference_lower) ? -kInfinity : step_down(difference_lower);
          double high = std::isnan(difference_upper) ? kInfinity : step_up(difference_upper);
          if (opcode == kSubtractSame && std::isfinite(al) && std::isfinite(ah)) low = high = 0.0;
          lower[target] = low;
          upper[target] = high;
        }
      }
    }
  }
}

bool identical(const std::vector<double>& first, const std::vector<double>& second,
               bool any_nan = false) {
  if (first.size() != second.size()) return false;
  for (std::size_t index = 0; index < first.size(); ++index) {
    if (any_nan && std::isnan(first[index]) && std::isnan(second[index])) continue;
    if (!same(first[index], second[index])) return false;
  }
  return true;
}

bool unchanged(const Program& first, const Program& second) {
  return identical(first.lower, second.lower, true) && identical(first.upper, second.upper, true);
}

void check_reference(Program& program, bool any_nan = false) {
  std::vector<double> expected_lower, expected_upper;
  reference(program, expected_lower, expected_upper);
  PHX_CHECK(execute(program) == PHX_MC_OK);
  PHX_CHECK(identical(program.lower, expected_lower, any_nan));
  PHX_CHECK(identical(program.upper, expected_upper, any_nan));
}

Program base_program() {
  Program program;
  program.values({{1.0, 2.0}, {-1.0, 3.0}, {0.5, 0.5}, {2.0, 2.0}, {4.0, 5.0}, {-2.0, -1.0}});
  program.slots(4);
  program.values({{7.0, 7.0}, {8.0, 8.0}});
  program.parameter(kEpsilon);
  program.index({1, 0, 5, 3});
  program.row(kAdd, 6, 2, 0, -1, 2, 0, 0);
  program.row(kMultiply, 8, 2, 6, -1, 0, 2, 0);
  return program;
}

void arithmetic_and_reductions() {
  Program program;
  const std::int64_t a = program.values({{1.0, 2.0},
                                         {kLargest, kLargest},
                                         {-kInfinity, -kInfinity},
                                         {kSmallest, kSmallest},
                                         {-0.0, -0.0}});
  const std::int64_t b = program.values({{0x1p-60, 0x1p-60},
                                         {kLargest, kLargest},
                                         {-1.0, 1.0},
                                         {kSmallest, kSmallest},
                                         {-0.0, -0.0}});
  const std::int64_t out = program.slots(5);
  program.row(kAdd, out, 5, a, -1, b, -1, 0);
  const std::int64_t subtract = program.slots(2);
  program.row(kSubtract, subtract, 2, a, -1, b, -1, 0);
  const std::int64_t multiplied = program.slots(2);
  program.row(kMultiply, multiplied, 2, a, -1, b, -1, 0);
  const std::int64_t negated = program.slots(2);
  program.row(kNegate, negated, 2, a, -1, -1, -1, 0);
  const std::int64_t gathered = program.slots(3);
  program.row(kGather, gathered, 3, a, program.index({4, 0, 3}), -1, -1, 0);
  const std::int64_t terms = program.values({{1.0, 1.0}, {2.0, 2.0}, {3.0, 3.0}});
  const std::int64_t reduced = program.slots(1);
  const double gamma = 3.0 * kEpsilon / (1.0 - 3.0 * kEpsilon);
  program.row(kReduceSum, reduced, 1, terms, -1, -1, program.parameter(gamma), 3);
  check_reference(program);
  PHX_CHECK(same(program.lower[out], 1.0 - 0x1p-53));
  PHX_CHECK(same(program.upper[out], 2.0 + 0x1p-51));
  PHX_CHECK(same(program.lower[out + 1], kLargest) && same(program.upper[out + 1], kInfinity));
  PHX_CHECK(same(program.lower[out + 2], -kInfinity) && same(program.upper[out + 2], -kLargest));
  PHX_CHECK(same(program.lower[out + 3], kSmallest) &&
            same(program.upper[out + 3], 3.0 * kSmallest));
  PHX_CHECK(same(program.lower[subtract], steps_down(1.0 - kSmallest, 1)));
  PHX_CHECK(same(program.lower[multiplied], steps_down(0x1p-60, 1)));
  PHX_CHECK(same(program.lower[negated], -2.0) && same(program.upper[negated], -1.0));
  PHX_CHECK(same(program.lower[gathered], -0.0) && same(program.upper[gathered], -0.0));
  PHX_CHECK(program.lower[reduced] < 6.0 && program.upper[reduced] > 6.0);

  Program same_subtract;
  const std::int64_t input = same_subtract.values({{-1.0, 2.0}, {-kInfinity, 1.0}});
  const std::int64_t result = same_subtract.slots(2);
  same_subtract.row(kSubtractSame, result, 2, input, -1, input, -1, 0);
  check_reference(same_subtract);
  PHX_CHECK(same(same_subtract.lower[result], 0.0) && same(same_subtract.upper[result], 0.0));
  PHX_CHECK(same(same_subtract.lower[result + 1], -kInfinity));
  PHX_CHECK(same(same_subtract.upper[result + 1], kInfinity));
}

// An exact zero endpoint times an unbounded side contributes 0 (IEEE 1788),
// matching the host interval multiply: [0, 0] * [1, inf] stays a tight
// enclosure of 0 and [0, 1] * [1, inf] = [0, inf] up to outward rounding,
// instead of the whole line from 0 * inf = NaN.
void zero_times_unbounded_multiply() {
  Program program;
  const std::int64_t a = program.values({{0.0, 0.0}, {0.0, 1.0}, {-kInfinity, 0.0}, {kNaN, kNaN}});
  const std::int64_t b =
      program.values({{1.0, kInfinity}, {1.0, kInfinity}, {0.0, 0.0}, {0.0, kInfinity}});
  const std::int64_t out = program.slots(4);
  program.row(kMultiply, out, 4, a, -1, b, -1, 0);
  check_reference(program);
  PHX_CHECK(same(program.lower[out], -kSmallest) && same(program.upper[out], kSmallest));
  PHX_CHECK(same(program.lower[out + 1], -kSmallest) && same(program.upper[out + 1], kInfinity));
  PHX_CHECK(same(program.lower[out + 2], -kSmallest) && same(program.upper[out + 2], kSmallest));
  PHX_CHECK(same(program.lower[out + 3], -kInfinity) && same(program.upper[out + 3], kInfinity));
}

// The opcodes are the rigorous elementary kernels (test_elementary owns their
// numerical contract); here they must match them bit for bit inside programs.
void trigonometric_enclosures() {
  Program program;
  const double below_two_pi = step_down(kTwoPi);
  const std::int64_t input = program.values({{0.0, 0.0},
                                             {-kInfinity, kInfinity},
                                             {kNaN, kNaN},
                                             {1e300, 1e300},
                                             {0.0, kTwoPi},
                                             {0.0, below_two_pi},
                                             {0.1, 0.2},
                                             {kInfinity, kInfinity}});
  const std::int64_t sine = program.slots(8);
  program.row(kSine, sine, 8, input, -1, -1, -1, 0);
  const std::int64_t cosine = program.slots(8);
  program.row(kCosine, cosine, 8, input, -1, -1, -1, 0);
  check_reference(program, true);
  PHX_CHECK(same(program.lower[sine], 0.0) && same(program.upper[sine], 0.0));
  PHX_CHECK(same(program.lower[cosine], 1.0) && same(program.upper[cosine], 1.0));
  for (std::int64_t element : {1, 4, 5, 7}) {
    PHX_CHECK(same(program.lower[sine + element], -1.0));
    PHX_CHECK(same(program.upper[sine + element], 1.0));
    PHX_CHECK(same(program.lower[cosine + element], -1.0));
    PHX_CHECK(same(program.upper[cosine + element], 1.0));
  }
  // A NaN endpoint gives the whole line.
  PHX_CHECK(program.lower[sine + 2] == -kInfinity && program.upper[sine + 2] == kInfinity);
  PHX_CHECK(program.lower[cosine + 2] == -kInfinity && program.upper[cosine + 2] == kInfinity);
  // A huge point keeps a tight enclosure from the exact argument reduction.
  PHX_CHECK(program.lower[sine + 3] > -1.0 && program.upper[sine + 3] < 1.0);
  PHX_CHECK(bits(program.upper[sine + 3]) - bits(program.lower[sine + 3]) <= 2 ||
            bits(program.lower[sine + 3]) - bits(program.upper[sine + 3]) <= 2);
  for (std::int64_t element = 0; element < 8; ++element) {
    const double lo = program.lower[input + element], hi = program.upper[input + element];
    if (!std::isfinite(lo) || !std::isfinite(hi)) continue;
    for (int sample = 0; sample <= 8; ++sample) {
      const double x = lo + (hi - lo) * (static_cast<double>(sample) / 8.0);
      const auto point_sine = phx::mc::elementary::sin(x, x);
      const auto point_cosine = phx::mc::elementary::cos(x, x);
      PHX_CHECK(program.lower[sine + element] <= point_sine.lower);
      PHX_CHECK(point_sine.upper <= program.upper[sine + element]);
      PHX_CHECK(program.lower[cosine + element] <= point_cosine.lower);
      PHX_CHECK(point_cosine.upper <= program.upper[cosine + element]);
    }
  }
}

void tangent_enclosures() {
  Program program;
  const double half_pi = kPi / 2.0;
  const std::int64_t input = program.values({{-1.0, 1.0},
                                             {0.1, 0.2},
                                             {1.5, half_pi},
                                             {1.5, step_up(half_pi)},
                                             {step_up(half_pi), 3.0},
                                             {0.0, 0.0},
                                             {-0.0, -0.0},
                                             {1e300, 1e300},
                                             {-kInfinity, 0.0},
                                             {kNaN, 1.0},
                                             {2.0, 1.0}});
  const std::int64_t out = program.slots(11);
  const std::int64_t indexed = program.index({10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0});
  program.row(kTan, out, 11, input, indexed, -1, -1, 0);
  PHX_CHECK(execute(program) == PHX_MC_OK);
  for (std::int64_t k = 0; k < 11; ++k) {
    const std::int64_t source = input + 10 - k;
    const auto expected = phx::mc::elementary::tan(program.lower[source], program.upper[source]);
    PHX_CHECK(same(program.lower[out + k], expected.lower));
    PHX_CHECK(same(program.upper[out + k], expected.upper));
  }
  PHX_CHECK(program.lower[out + 7] == -kInfinity && program.upper[out + 7] == kInfinity);

  Program invalid;
  const std::int64_t value = invalid.values({{0.0, 1.0}});
  const std::int64_t target = invalid.slots(1);
  invalid.row(kTan, target, 1, value, -1, 0, -1, 0);
  const Program before = invalid;
  PHX_CHECK(execute(invalid) == PHX_MC_INVALID_INPUT);
  PHX_CHECK(unchanged(invalid, before));
}

void unary_interval_enclosures() {
  Program program;
  const std::int64_t input =
      program.values({{-1.0, 2.0}, {4.0, 9.0}, {-4.0, -1.0}, {1.0, 4.0}, {-1.0, 1.0}});
  const std::int64_t square = program.slots(5);
  program.row(kSquare, square, 5, input, -1, -1, -1, 0);
  const std::int64_t root = program.slots(5);
  program.row(kSqrt, root, 5, input, -1, -1, -1, 0);
  const std::int64_t reciprocal = program.slots(5);
  program.row(kReciprocal, reciprocal, 5, input, -1, -1, -1, 0);
  PHX_CHECK(execute(program) == PHX_MC_OK);
  PHX_CHECK(program.lower[square] == 0.0 && program.upper[square] >= 4.0);
  PHX_CHECK(program.lower[square + 1] <= 16.0 && program.upper[square + 1] >= 81.0);
  PHX_CHECK(program.lower[root] <= 0.0 && program.upper[root] >= std::sqrt(2.0));
  PHX_CHECK(program.lower[root + 2] == -kInfinity);
  PHX_CHECK(program.upper[root + 2] == kInfinity);
  PHX_CHECK(program.lower[reciprocal] == -kInfinity);
  PHX_CHECK(program.upper[reciprocal] == kInfinity);
  PHX_CHECK(program.lower[reciprocal + 1] <= 1.0 / 9.0);
  PHX_CHECK(program.upper[reciprocal + 1] >= 1.0 / 4.0);
}

// Shared vectors with tests/unit/geometry (host interpreter): comparisons
// decide only on certain endpoint order; select returns a decided branch's
// enclosure exactly and the hull of both when undecided, infinite endpoints
// included.
void compare_and_select() {
  Program program;
  const std::int64_t left = program.values(
      {{2.0, 3.0}, {0.0, 1.0}, {0.0, 1.0}, {1.0, 1.0}, {-kInfinity, 0.0}, {-1.0, 1.0}});
  const std::int64_t right = program.values(
      {{0.0, 1.0}, {1.0, 2.0}, {0.5, 0.5}, {1.0, 1.0}, {0.0, kInfinity}, {0.0, 0.0}});
  const std::int64_t greater = program.slots(6);
  program.row(kCompare, greater, 6, left, -1, right, -1, 0);
  const std::int64_t at_least = program.slots(6);
  program.row(kCompare, at_least, 6, left, -1, right, -1, 1);
  const std::int64_t select = program.slots(6);
  program.row(kSelect, select, 6, greater, -1, left, -1, right - left);
  PHX_CHECK(execute(program) == PHX_MC_OK);
  const double expected_greater[6][2] = {{1, 1}, {0, 0}, {0, 1}, {0, 0}, {0, 0}, {0, 1}};
  const double expected_at_least[6][2] = {{1, 1}, {0, 1}, {0, 1}, {1, 1}, {0, 1}, {0, 1}};
  // case0 = left, case1 = right.
  const double expected_select[6][2] = {{0.0, 1.0}, {0.0, 1.0},        {0.0, 1.0},
                                        {1.0, 1.0}, {-kInfinity, 0.0}, {-1.0, 1.0}};
  for (int k = 0; k < 6; ++k) {
    PHX_CHECK(program.lower[greater + k] == expected_greater[k][0]);
    PHX_CHECK(program.upper[greater + k] == expected_greater[k][1]);
    PHX_CHECK(program.lower[at_least + k] == expected_at_least[k][0]);
    PHX_CHECK(program.upper[at_least + k] == expected_at_least[k][1]);
    PHX_CHECK(program.lower[select + k] == expected_select[k][0]);
    PHX_CHECK(program.upper[select + k] == expected_select[k][1]);
  }
  // Invalid strictness flags and case blocks reaching the output are refused.
  Program invalid;
  const std::int64_t value = invalid.values({{0.0, 1.0}, {1.0, 2.0}});
  const std::int64_t out = invalid.slots(1);
  invalid.row(kCompare, out, 1, value, -1, value + 1, -1, 2);
  PHX_CHECK(execute(invalid) == PHX_MC_INVALID_INPUT);
  Program reaching;
  const std::int64_t cases = reaching.values({{0.0, 1.0}, {1.0, 2.0}});
  const std::int64_t target = reaching.slots(2);
  reaching.row(kSelect, target, 2, cases, -1, cases, -1, 1);
  PHX_CHECK(execute(reaching) == PHX_MC_INVALID_INPUT);
}

// Shared vectors with tests/unit/geometry (host interpreter): endpointwise and
// exact, infinite endpoints included.
void maximum_and_minimum() {
  Program program;
  const std::int64_t left =
      program.values({{-1.0, 2.0}, {-kInfinity, 0.5}, {3.0, kInfinity}, {-2.0, -1.0}});
  const std::int64_t right =
      program.values({{0.0, 1.0}, {1e-12, 1e-12}, {-kInfinity, 4.0}, {-3.0, 5.0}});
  const std::int64_t high = program.slots(4);
  program.row(kMaximum, high, 4, left, -1, right, -1, 0);
  const std::int64_t low = program.slots(4);
  program.row(kMinimum, low, 4, left, -1, right, -1, 0);
  PHX_CHECK(execute(program) == PHX_MC_OK);
  const double expected_high[4][2] = {{0.0, 2.0}, {1e-12, 0.5}, {3.0, kInfinity}, {-2.0, 5.0}};
  const double expected_low[4][2] = {
      {-1.0, 1.0}, {-kInfinity, 1e-12}, {-kInfinity, 4.0}, {-3.0, -1.0}};
  for (int k = 0; k < 4; ++k) {
    PHX_CHECK(program.lower[high + k] == expected_high[k][0]);
    PHX_CHECK(program.upper[high + k] == expected_high[k][1]);
    PHX_CHECK(program.lower[low + k] == expected_low[k][0]);
    PHX_CHECK(program.upper[low + k] == expected_low[k][1]);
  }
}

// The exp and log opcodes are the rigorous elementary kernels: exp(0) = 1
// exactly, exp(-inf) = 0, and log sends a nonpositive endpoint to the matching
// infinity.
void exponential_and_logarithm() {
  Program program;
  const std::int64_t input =
      program.values({{0.0, 1.0}, {-kInfinity, 0.0}, {-1.0, 2.0}, {1.0, kInfinity}, {-2.0, -1.0}});
  const std::int64_t exponential = program.slots(5);
  program.row(kExp, exponential, 5, input, -1, -1, -1, 0);
  const std::int64_t logarithm = program.slots(5);
  program.row(kLog, logarithm, 5, input, -1, -1, -1, 0);
  PHX_CHECK(execute(program) == PHX_MC_OK);
  const double lows[5] = {0.0, -kInfinity, -1.0, 1.0, -2.0};
  const double highs[5] = {1.0, 0.0, 2.0, kInfinity, -1.0};
  for (int k = 0; k < 5; ++k) {
    const auto exp_expected = phx::mc::elementary::exp(lows[k], highs[k]);
    const auto log_expected = phx::mc::elementary::log(lows[k], highs[k]);
    PHX_CHECK(same(program.lower[exponential + k], exp_expected.lower));
    PHX_CHECK(same(program.upper[exponential + k], exp_expected.upper));
    PHX_CHECK(same(program.lower[logarithm + k], log_expected.lower));
    PHX_CHECK(same(program.upper[logarithm + k], log_expected.upper));
  }
  PHX_CHECK(same(program.lower[exponential], 1.0));
  PHX_CHECK(same(program.lower[exponential + 1], 0.0) && same(program.upper[exponential + 1], 1.0));
  PHX_CHECK(same(program.lower[logarithm + 3], 0.0) && program.upper[logarithm + 3] == kInfinity);
  PHX_CHECK(program.lower[logarithm + 4] == -kInfinity &&
            program.upper[logarithm + 4] == kInfinity);
}

// Host interpreter conventions (_comparison, interval_absolute,
// _ValueIdentity): eq decides on equal points and disjoint operands only, abs
// rounds both endpoints outward, winner flags are [decided, winner] pairs.
void branch_opcodes() {
  Program program;
  const std::int64_t left =
      program.values({{1.0, 1.0}, {0.0, 1.0}, {0.0, 1.0}, {2.0, 3.0}, {-0.0, -0.0}, {kNaN, 1.0}});
  const std::int64_t right =
      program.values({{1.0, 1.0}, {0.5, 0.5}, {2.0, 3.0}, {0.0, 1.0}, {0.0, 0.0}, {0.0, 1.0}});
  const std::int64_t equal = program.slots(6);
  program.row(kEqual, equal, 6, left, -1, right, -1, 0);
  const std::int64_t unequal = program.slots(6);
  program.row(kEqual, unequal, 6, left, -1, right, -1, 1);
  const std::int64_t magnitude_input =
      program.values({{-2.0, -1.0}, {-1.0, 3.0}, {kNaN, 1.0}, {-kInfinity, 0.0}, {0.5, 4.0}});
  const std::int64_t magnitude = program.slots(5);
  program.row(kAbsolute, magnitude, 5, magnitude_input, -1, -1, -1, 0);
  const std::int64_t first = program.values({{0.0, 1.0}, {2.0, 3.0}, {0.0, 2.0}, {kNaN, 1.0}});
  const std::int64_t second = program.values({{2.0, 3.0}, {0.0, 1.0}, {1.0, 3.0}, {0.0, 0.0}});
  const std::int64_t least = program.slots(8);
  program.row(kExtremumPair, least, 4, first, -1, second, -1, 0);
  const std::int64_t most = program.slots(8);
  program.row(kExtremumPair, most, 4, first, -1, second, -1, 1);
  // Three outputs of three lanes; lane 2 repeats lane 0's identity.
  const std::int64_t lanes = program.values({{0.0, 1.0},
                                             {2.0, 3.0},
                                             {0.0, 1.0},
                                             {0.0, 2.0},
                                             {1.0, 3.0},
                                             {0.0, 2.0},
                                             {0.0, kNaN},
                                             {5.0, 6.0},
                                             {0.0, kNaN}});
  const std::int64_t groups = program.index({0, 1, 0});
  const std::int64_t grouped = program.slots(9);
  program.row(kExtremumReduce, grouped, 3, lanes, -1, 3, groups, 0);
  const std::int64_t ungrouped = program.slots(9);
  program.row(kExtremumReduce, ungrouped, 3, lanes, -1, 3, -1, 0);
  const std::int64_t comparisons = program.values({{0.0, 1.0}, {0.0, 1.0}, {0.0, 1.0}, {0.0, 1.0}});
  const std::int64_t flags = program.values({{1.0, 1.0}, {1.0, 0.0}, {0.0, 0.0}, {0.0, 1.0}});
  const std::int64_t decided_equal = program.slots(4);
  program.row(kDecide, decided_equal, 4, comparisons, -1, flags, -1, 0);
  const std::int64_t decided_unequal = program.slots(4);
  program.row(kDecide, decided_unequal, 4, comparisons, -1, flags, -1, 1);
  const std::int64_t counts =
      program.values({{0.0, 2.0}, {3.0, 4.0}, {kNaN, 2.0}, {-kInfinity, kInfinity}});
  const std::int64_t attained = program.slots(4);
  program.row(kAttain, attained, 4, counts, -1, -1, -1, 0);
  PHX_CHECK(execute(program) == PHX_MC_OK);
  const auto pair = [&](std::int64_t at, double low, double high) {
    return same(program.lower[at], low) && same(program.upper[at], high);
  };
  const double expected_equal[6][2] = {{1, 1}, {0, 1}, {0, 0}, {0, 0}, {1, 1}, {0, 1}};
  for (int k = 0; k < 6; ++k) {
    PHX_CHECK(pair(equal + k, expected_equal[k][0], expected_equal[k][1]));
    PHX_CHECK(pair(unequal + k, 1.0 - expected_equal[k][1], 1.0 - expected_equal[k][0]));
  }
  PHX_CHECK(pair(magnitude, step_down(1.0), step_up(2.0)));
  // A magnitude meeting 0 keeps the exact lower end 0 (never rounded below
  // it), so a real-power base guard on |x| holds on boxes meeting x = 0.
  PHX_CHECK(pair(magnitude + 1, 0.0, step_up(3.0)));
  PHX_CHECK(pair(magnitude + 2, -kInfinity, kInfinity));
  PHX_CHECK(pair(magnitude + 3, 0.0, kInfinity));
  PHX_CHECK(pair(magnitude + 4, step_down(0.5), step_up(4.0)));
  const double expected_least[8][2] = {{1, 1}, {1, 0}, {0, 0}, {0, 0},
                                       {1, 0}, {1, 1}, {0, 0}, {0, 0}};
  const double expected_most[8][2] = {{1, 0}, {1, 1}, {0, 0}, {0, 0},
                                      {1, 1}, {1, 0}, {0, 0}, {0, 0}};
  for (int k = 0; k < 8; ++k) {
    PHX_CHECK(pair(least + k, expected_least[k][0], expected_least[k][1]));
    PHX_CHECK(pair(most + k, expected_most[k][0], expected_most[k][1]));
  }
  // Grouped: [0,1] beats [2,3] and its twin lane shares the win; [0,2] ties
  // [1,3]; a NaN representative bound decides nothing. Ungrouped, the twin
  // lanes tie each other.
  const double expected_grouped[9][2] = {{1, 1}, {1, 0}, {1, 1}, {0, 0}, {0, 0},
                                         {0, 0}, {0, 0}, {0, 0}, {0, 0}};
  for (int k = 0; k < 9; ++k) {
    PHX_CHECK(pair(grouped + k, expected_grouped[k][0], expected_grouped[k][1]));
    PHX_CHECK(pair(ungrouped + k, 0.0, 0.0));
  }
  const double expected_decided_equal[4][2] = {{1, 1}, {0, 0}, {0, 1}, {0, 1}};
  const double expected_decided_unequal[4][2] = {{0, 0}, {1, 1}, {0, 1}, {0, 1}};
  for (int k = 0; k < 4; ++k) {
    PHX_CHECK(pair(decided_equal + k, expected_decided_equal[k][0], expected_decided_equal[k][1]));
    PHX_CHECK(
        pair(decided_unequal + k, expected_decided_unequal[k][0], expected_decided_unequal[k][1]));
  }
  PHX_CHECK(pair(attained, 1.0, 2.0));
  PHX_CHECK(pair(attained + 1, 3.0, 4.0));
  PHX_CHECK(std::isnan(program.lower[attained + 2]) && program.upper[attained + 2] == 2.0);
  PHX_CHECK(pair(attained + 3, 1.0, kInfinity));

  // Maximum reductions over indexed lanes: [5,6] wins outright; a NaN lower
  // endpoint in a representative lane decides nothing.
  Program strict;
  const std::int64_t strict_lanes =
      strict.values({{0.0, 1.0}, {5.0, 6.0}, {2.0, 4.0}, {kNaN, 1.0}});
  const std::int64_t order = strict.index({2, 1, 0, 0, 3, 1});
  const std::int64_t strict_out = strict.slots(6);
  strict.row(kExtremumReduce, strict_out, 2, strict_lanes, order, 3, -1, 1);
  PHX_CHECK(execute(strict) == PHX_MC_OK);
  const double expected_strict[6][2] = {{1, 0}, {1, 1}, {1, 0}, {0, 0}, {0, 0}, {0, 0}};
  for (int k = 0; k < 6; ++k) {
    PHX_CHECK(same(strict.lower[strict_out + k], expected_strict[k][0]) &&
              same(strict.upper[strict_out + k], expected_strict[k][1]));
  }
}

void branch_opcode_validation() {
  const auto refused = [](const auto& build) {
    Program invalid;
    const std::int64_t values = invalid.values({{0.0, 1.0}, {1.0, 2.0}, {2.0, 3.0}});
    build(invalid, values);
    const Program original = invalid;
    PHX_CHECK(execute(invalid) == PHX_MC_INVALID_INPUT);
    PHX_CHECK(unchanged(invalid, original));
  };
  refused([](Program& p, std::int64_t v) { p.row(kEqual, p.slots(1), 1, v, -1, v + 1, -1, 2); });
  refused([](Program& p, std::int64_t v) { p.row(kDecide, p.slots(1), 1, v, -1, v + 1, -1, 2); });
  refused([](Program& p, std::int64_t v) { p.row(kExtremumPair, p.slots(1), 1, v, -1, v, -1, 0); });
  refused([](Program& p, std::int64_t v) {
    const std::int64_t out = p.slots(4);
    p.row(kExtremumPair, out, 2, v, -1, v, -1, 0);
    p.row(kNegate, out + 3, 1, v, -1, -1, -1, 0);  // inside the flag-pair block
  });
  refused(
      [](Program& p, std::int64_t v) { p.row(kExtremumReduce, p.slots(3), 1, v, -1, 0, -1, 0); });
  refused(
      [](Program& p, std::int64_t v) { p.row(kExtremumReduce, p.slots(3), 1, v, -1, 3, -1, 2); });
  refused(
      [](Program& p, std::int64_t v) { p.row(kExtremumReduce, p.slots(2), 1, v, -1, 3, -1, 0); });
  refused([](Program& p, std::int64_t v) {
    const std::int64_t out = p.slots(3);
    p.row(kExtremumReduce, out, 1, v, -1, 3, -1, 0);
    p.row(kNegate, out + 2, 1, v, -1, -1, -1, 0);  // inside the flag-pair block
  });
  refused([](Program& p, std::int64_t v) {
    const std::int64_t groups = p.index({0, 2, 0});
    p.row(kExtremumReduce, p.slots(3), 1, v, -1, 3, groups, 0);
  });
  refused([](Program& p, std::int64_t v) {
    const std::int64_t groups = p.index({0, 0, 1});
    p.row(kExtremumReduce, p.slots(3), 1, v, -1, 3, groups, 0);
  });
  refused([](Program& p, std::int64_t v) {
    const std::int64_t groups = p.index({0, 1});
    p.row(kExtremumReduce, p.slots(3), 1, v, -1, 3, groups, 0);
  });
  refused([](Program& p, std::int64_t v) {
    const std::int64_t lanes = p.index({0, 1, 7});
    p.row(kExtremumReduce, p.slots(3), 1, v, lanes, 3, -1, 0);
  });
  refused([](Program& p, std::int64_t v) {
    p.row(kExtremumReduce, p.slots(3), kMax, v, -1, 3, -1, 0);
  });
  refused([](Program& p, std::int64_t v) { p.row(kAttain, p.slots(1), 1, v, -1, v, -1, 0); });
  refused([](Program& p, std::int64_t v) { p.row(kAbsolute, p.slots(1), 1, v, -1, -1, -1, 1); });
  refused([](Program& p, std::int64_t v) { p.row(kAttain + 1, p.slots(1), 1, v, -1, -1, -1, 0); });
}

struct Evidence {
  std::vector<std::int64_t> events;
  std::vector<std::uint8_t> smooth, continuous;
  std::int64_t count() const { return static_cast<std::int64_t>(events.size() / 6); }
  void event(std::int64_t kind, std::int64_t test, std::int64_t size, std::int64_t a,
             std::int64_t a_index, std::int64_t boxes) {
    events.insert(events.end(), {kind, test, size, a, a_index, boxes});
  }
};

std::int32_t branches(Program& program, Evidence& evidence, std::int64_t box_count) {
  evidence.smooth.assign(static_cast<std::size_t>(box_count), 7);
  evidence.continuous.assign(static_cast<std::size_t>(box_count), 7);
  return phx_mc_interval_program_branches(
      program.rows.data(), program.count(), program.indices.data(),
      static_cast<std::int64_t>(program.indices.size()), program.parameters.data(),
      static_cast<std::int64_t>(program.parameters.size()), program.lower.data(),
      program.upper.data(), static_cast<std::int64_t>(program.lower.size()), evidence.events.data(),
      evidence.count(), box_count, evidence.smooth.data(), evidence.continuous.data());
}

// Per-box evidence after execution: each event test, per-element boxes, -1
// (every box) entries and whole-event attribution.
void branch_evidence() {
  Program program;
  const std::int64_t values =
      program.values({{-1.0, 1.0}, {0.5, 1.0}, {0.0, 2.0}, {1.0, 1.0}, {2.0, 3.0}, {kNaN, 1.0}});
  const std::int64_t negated = program.slots(6);
  program.row(kNegate, negated, 6, values, -1, -1, -1, 0);
  const std::int64_t box_of = program.index({0, 1, 2, 0, 1, 2});
  const std::int64_t mixed = program.index({-1, 2});
  const std::int64_t points = program.index({3, 4});
  using Flags = std::vector<std::uint8_t>;
  Evidence kink;  // [-1,1] meets zero (box 0); [0.5,1] does not (box 1).
  kink.event(0, 0, 2, values, -1, box_of);
  PHX_CHECK(branches(program, kink, 3) == PHX_MC_OK);
  PHX_CHECK((kink.smooth == Flags{0, 1, 1}) && (kink.continuous == Flags{1, 1, 1}));
  Evidence nonfinite;  // the negated NaN endpoint (element 5, box 2) jumps.
  nonfinite.event(1, 4, 6, negated, -1, box_of);
  PHX_CHECK(branches(program, nonfinite, 3) == PHX_MC_OK);
  PHX_CHECK((nonfinite.smooth == Flags{1, 1, 0}) && (nonfinite.continuous == Flags{1, 1, 0}));
  Evidence broadcast;  // undecided [0.5,1] on a -1 entry clears every box.
  broadcast.event(1, 3, 2, values + 1, -1, mixed);
  PHX_CHECK(branches(program, broadcast, 3) == PHX_MC_OK);
  PHX_CHECK((broadcast.smooth == Flags{0, 0, 0}) && (broadcast.continuous == Flags{0, 0, 0}));
  Evidence whole;  // [1,1] decided, [2,3] undecided: a -1 event clears every box.
  whole.event(0, 3, 2, values, points, -1);
  PHX_CHECK(branches(program, whole, 3) == PHX_MC_OK);
  PHX_CHECK((whole.smooth == Flags{0, 0, 0}) && (whole.continuous == Flags{1, 1, 1}));
  Evidence decided;  // only the point [1,1]: nothing is cleared.
  decided.event(1, 3, 1, values + 3, -1, -1);
  PHX_CHECK(branches(program, decided, 3) == PHX_MC_OK);
  PHX_CHECK((decided.smooth == Flags{1, 1, 1}) && (decided.continuous == Flags{1, 1, 1}));
  Evidence tests;
  const std::int64_t box_one = program.index({1});
  const std::int64_t box_two = program.index({2});
  tests.event(0, 1, 1, values + 2, -1, box_one);  // [0,2]: lower not positive
  tests.event(1, 2, 1, values + 2, -1, box_two);  // [0,2]: lower nonnegative, no jump
  tests.event(1, 2, 1, values + 5, -1, box_two);  // NaN lower: not nonnegative
  tests.event(0, 5, 1, values + 3, -1, box_one);  // always
  PHX_CHECK(branches(program, tests, 3) == PHX_MC_OK);
  PHX_CHECK((tests.smooth == Flags{1, 0, 0}) && (tests.continuous == Flags{1, 1, 0}));
  Evidence none;
  PHX_CHECK(branches(program, none, 2) == PHX_MC_OK);
  PHX_CHECK((none.smooth == Flags{1, 1}) && (none.continuous == Flags{1, 1}));
  PHX_CHECK(same(program.lower[negated], -1.0) && same(program.upper[negated], 1.0));

  // Invalid events are refused before any workspace or flag write.
  const auto refused = [&](std::array<std::int64_t, 6> fields, std::int64_t box_count) {
    Program copy = base_program();
    const Program original = copy;
    Evidence invalid;
    invalid.event(fields[0], fields[1], fields[2], fields[3], fields[4], fields[5]);
    PHX_CHECK(branches(copy, invalid, box_count) == PHX_MC_INVALID_INPUT);
    PHX_CHECK(unchanged(copy, original));
    PHX_CHECK(std::all_of(invalid.smooth.begin(), invalid.smooth.end(),
                          [](std::uint8_t flag) { return flag == 7; }));
  };
  const auto extent = static_cast<std::int64_t>(base_program().lower.size());
  refused({2, 0, 1, 0, -1, -1}, 1);
  refused({0, 6, 1, 0, -1, -1}, 1);
  refused({0, -1, 1, 0, -1, -1}, 1);
  refused({0, 0, -1, 0, -1, -1}, 1);
  refused({0, 0, 1, extent, -1, -1}, 1);
  refused({0, 0, 2, extent - 1, -1, -1}, 1);
  refused({0, 0, 2, 0, 3, -1}, 1);  // index range past the indices
  refused({0, 0, 1, 0, -1, 0}, 1);  // box indices[0] = 1 of one box
  refused({0, 0, 1, 0, -1, -2}, 1);
  refused({0, 0, 1, 0, -1, kMax}, 1);
  Program bad = base_program();
  bad.row(99, 0, 1, 0, -1, -1, -1, 0);
  Evidence flags;
  PHX_CHECK(branches(bad, flags, 2) == PHX_MC_INVALID_INPUT);
  PHX_CHECK((flags.smooth == Flags{7, 7}) && (flags.continuous == Flags{7, 7}));
  // Argument errors.
  Program args = base_program();
  const std::int64_t one_event[6] = {0, 0, 1, 0, -1, -1};
  std::uint8_t smooth = 7, continuous = 7;
  const auto call = [&](const std::int64_t* events, std::int64_t event_count, std::int64_t boxes,
                        std::uint8_t* s, std::uint8_t* c) {
    return phx_mc_interval_program_branches(
        args.rows.data(), args.count(), args.indices.data(),
        static_cast<std::int64_t>(args.indices.size()), args.parameters.data(),
        static_cast<std::int64_t>(args.parameters.size()), args.lower.data(), args.upper.data(),
        static_cast<std::int64_t>(args.lower.size()), events, event_count, boxes, s, c);
  };
  PHX_CHECK(call(one_event, -1, 1, &smooth, &continuous) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(call(nullptr, 1, 1, &smooth, &continuous) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(call(one_event, 1, -1, &smooth, &continuous) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(call(one_event, 1, 1, nullptr, &continuous) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(call(one_event, 1, 1, &smooth, nullptr) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(call(one_event, kMax / 6 + 1, 1, &smooth, &continuous) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(smooth == 7 && continuous == 7);
  PHX_CHECK(phx_mc_interval_program_branches(nullptr, 0, nullptr, 0, nullptr, 0, nullptr, nullptr,
                                             0, nullptr, 0, 0, nullptr, nullptr) == PHX_MC_OK);
}

// As the host interval sum: a sum of nonnegative (nonpositive) operands keeps
// its sign through outward rounding, so x*x + z*z stays a root's admissible base.
void sign_clamped_sums() {
  Program program;
  const std::int64_t first = program.values({{0.0, 1.0}, {-1.0, 0.0}, {-0.0, 1.0}, {-1.0, 2.0}});
  const std::int64_t second = program.values({{0.0, 2.0}, {-2.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}});
  const std::int64_t sums = program.slots(4);
  program.row(kAdd, sums, 4, first, -1, second, -1, 0);
  const std::int64_t terms = program.values({{0.0, 1.0}, {0.0, 0.5}, {-1.0, 0.0}, {-0.5, 0.0}});
  const std::int64_t gamma = program.parameter(4.0 * kEpsilon);
  const std::int64_t reduced = program.slots(2);
  program.row(kReduceSum, reduced, 2, terms, -1, -1, gamma, 2);
  check_reference(program);
  PHX_CHECK(same(program.lower[sums], 0.0) && program.upper[sums] > 3.0);
  PHX_CHECK(program.lower[sums + 1] < -3.0 && same(program.upper[sums + 1], 0.0));
  PHX_CHECK(same(program.lower[sums + 2], 0.0));
  PHX_CHECK(same(program.lower[sums + 3], -1.0 - kEpsilon));
  PHX_CHECK(same(program.lower[reduced], 0.0) && program.upper[reduced] > 1.5);
  PHX_CHECK(program.lower[reduced + 1] < -1.5 && same(program.upper[reduced + 1], 0.0));
}

void interval_capability_query() {
  std::uint64_t opcodes = 0;
  const std::uint64_t expected =
      (std::uint64_t{1} << kGather) | (std::uint64_t{1} << kAdd) | (std::uint64_t{1} << kSubtract) |
      (std::uint64_t{1} << kSubtractSame) | (std::uint64_t{1} << kMultiply) |
      (std::uint64_t{1} << kNegate) | (std::uint64_t{1} << kReduceSum) |
      (std::uint64_t{1} << kSine) | (std::uint64_t{1} << kCosine) | (std::uint64_t{1} << kSqrt) |
      (std::uint64_t{1} << kReciprocal) | (std::uint64_t{1} << kSquare) |
      (std::uint64_t{1} << kCompare) | (std::uint64_t{1} << kSelect) |
      (std::uint64_t{1} << kMaximum) | (std::uint64_t{1} << kMinimum) | (std::uint64_t{1} << kExp) |
      (std::uint64_t{1} << kLog) | (std::uint64_t{1} << kEqual) | (std::uint64_t{1} << kAbsolute) |
      (std::uint64_t{1} << kExtremumPair) | (std::uint64_t{1} << kExtremumReduce) |
      (std::uint64_t{1} << kDecide) | (std::uint64_t{1} << kAttain) |
      (std::uint64_t{1} << kDivideElementwise) | (std::uint64_t{1} << kAtan) |
      (std::uint64_t{1} << kPowerElementwise) | (std::uint64_t{1} << kTan);
  PHX_CHECK(phx_mc_interval_program_capabilities(&opcodes) == PHX_MC_OK);
  PHX_CHECK(opcodes == expected);
  PHX_CHECK(phx_mc_interval_program_capabilities(nullptr) == PHX_MC_INVALID_ARGUMENT);
}

Program random_program(std::mt19937_64& random) {
  Program program;
  std::uniform_real_distribution<double> finite(-3.0, 3.0);
  const std::int64_t input_count = 12;
  for (std::int64_t i = 0; i < input_count; ++i) {
    const double center = finite(random);
    const double width = std::fabs(finite(random)) * 0.125;
    program.lower.push_back(center - width);
    program.upper.push_back(center + width);
  }
  const std::int64_t indexed = program.index({3, 1, 8, 0, 5, 11});
  std::int64_t out = program.slots(6);
  program.row(kGather, out, 6, 0, indexed, -1, -1, 0);
  for (int row = 0; row < 5; ++row) {
    out = program.slots(6);
    const auto opcode = static_cast<std::int64_t>(kAdd + (random() % 4));
    if (opcode == kSubtractSame) {
      const std::int64_t source = input_count + 6 * row;
      program.row(opcode, out, 6, source, -1, source, -1, 0);
    } else {
      const std::int64_t a = input_count + 6 * row;
      const std::int64_t b = input_count + 6 * static_cast<std::int64_t>(random() % (row + 1));
      program.row(opcode, out, 6, a, -1, b, -1, 0);
    }
  }
  return program;
}

void deterministic_random_programs() {
  std::mt19937_64 random(11);
  for (int trial = 0; trial < 250; ++trial) {
    Program program = random_program(random);
    std::vector<double> expected_lower, expected_upper;
    reference(program, expected_lower, expected_upper);
    Program repeat = program;
    PHX_CHECK(execute(program) == PHX_MC_OK);
    PHX_CHECK(identical(program.lower, expected_lower));
    PHX_CHECK(identical(program.upper, expected_upper));
    PHX_CHECK(execute(repeat) == PHX_MC_OK);
    PHX_CHECK(identical(program.lower, repeat.lower));
    PHX_CHECK(identical(program.upper, repeat.upper));
  }
}

void validation_and_empty_programs() {
  Program valid = base_program();
  check_reference(valid);
  auto invalid_row = [&](std::array<std::int64_t, 8> fields) {
    Program invalid = base_program();
    invalid.rows.insert(invalid.rows.end(), fields.begin(), fields.end());
    const Program original = invalid;
    PHX_CHECK(execute(invalid) == PHX_MC_INVALID_INPUT);
    PHX_CHECK(unchanged(invalid, original));
  };
  invalid_row({0, 10, 1, 0, -1, -1, -1, 0});
  invalid_row({13, 10, 1, 0, -1, -1, -1, 0});
  invalid_row({kNegate, 11, 2, 0, -1, -1, -1, 0});
  invalid_row({kNegate, 10, -1, 0, -1, -1, -1, 0});
  invalid_row({kNegate, 9, 1, 0, -1, -1, -1, 0});
  invalid_row({kNegate, 10, 2, 9, -1, -1, -1, 0});
  invalid_row({kNegate, 10, 2, 0, 3, -1, -1, 0});
  invalid_row({kNegate, 10, 1, 0, -2, -1, -1, 0});
  invalid_row({kAdd, 10, 2, 0, -1, 9, -1, 0});
  invalid_row({kNegate, 10, 1, 0, -1, 0, -1, 0});
  invalid_row({kSine, 10, 1, 0, -1, -1, 0, 0});
  invalid_row({kReduceSum, 10, 1, 0, 0, -1, 0, 2});
  invalid_row({kReduceSum, 10, 2, 1, -1, -1, 0, 5});
  invalid_row({kReduceSum, 10, 2, 0, -1, -1, 0, kMax});
  Program bad_gamma = base_program();
  bad_gamma.parameters[0] = kNaN;
  bad_gamma.row(kReduceSum, 10, 1, 0, -1, -1, 0, 0);
  const Program original_bad_gamma = bad_gamma;
  PHX_CHECK(execute(bad_gamma) == PHX_MC_INVALID_INPUT);
  PHX_CHECK(unchanged(bad_gamma, original_bad_gamma));
  Program invalid_interval = base_program();
  invalid_interval.rows[0] = kMax / 8;
  const Program original_interval = invalid_interval;
  PHX_CHECK(execute(invalid_interval) == PHX_MC_INVALID_INPUT);
  PHX_CHECK(unchanged(invalid_interval, original_interval));

  Program constants = base_program();
  constants.rows.clear();
  const Program constant_copy = constants;
  PHX_CHECK(execute(constants) == PHX_MC_OK && unchanged(constants, constant_copy));
  Program zero_rows = base_program();
  zero_rows.rows = {kNegate,    6, 0, 6, -1, -1, -1, 0, kAdd,  6,  0, 0,  4,  0,  4,  0,
                    kReduceSum, 6, 0, 6, -1, -1, 0,  7, kSine, 12, 0, 12, -1, -1, -1, 0};
  const Program zero_copy = zero_rows;
  PHX_CHECK(execute(zero_rows) == PHX_MC_OK && unchanged(zero_rows, zero_copy));
  PHX_CHECK(phx_mc_interval_program_execute(nullptr, 0, nullptr, 0, nullptr, 0, nullptr, nullptr,
                                            0) == PHX_MC_OK);

  Program args = base_program();
  const Program original = args;
  const auto* rows = args.rows.data();
  const auto* indices = args.indices.data();
  const auto* parameters = args.parameters.data();
  auto call = [&](const std::int64_t* r, std::int64_t rc, const std::int64_t* i, std::int64_t ic,
                  const double* p, std::int64_t pc, double* lo, double* hi, std::int64_t extent) {
    return phx_mc_interval_program_execute(r, rc, i, ic, p, pc, lo, hi, extent);
  };
  const auto extent = static_cast<std::int64_t>(args.lower.size());
  PHX_CHECK(call(rows, -1, indices, 4, parameters, 1, args.lower.data(), args.upper.data(),
                 extent) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(call(rows, args.count(), indices, -1, parameters, 1, args.lower.data(),
                 args.upper.data(), extent) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(call(rows, args.count(), indices, 4, parameters, -1, args.lower.data(),
                 args.upper.data(), extent) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(call(rows, args.count(), indices, 4, parameters, 1, args.lower.data(),
                 args.upper.data(), -1) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(call(nullptr, args.count(), indices, 4, parameters, 1, args.lower.data(),
                 args.upper.data(), extent) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(call(rows, args.count(), indices, 4, parameters, 1, nullptr, args.upper.data(),
                 extent) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(call(rows, args.count(), indices, 4, parameters, 1, args.lower.data(), nullptr,
                 extent) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(call(rows, args.count(), indices, 4, parameters, 1, args.lower.data(),
                 args.upper.data(), 9) == PHX_MC_INVALID_INPUT);
  PHX_CHECK(call(rows, kMax / 8 + 1, indices, 4, parameters, 1, args.lower.data(),
                 args.upper.data(), extent) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(unchanged(args, original));
}

void prepared_ownership_and_refusal() {
  Program source;
  const auto values = source.values({{1.0, 2.0}, {3.0, 4.0}});
  const auto indices = source.index({1, 0});
  const auto gamma = source.parameter(0.25);
  const auto gathered = source.slots(2);
  source.row(kGather, gathered, 2, values, indices, -1, -1, 0);
  const auto reduced = source.slots(1);
  source.row(kReduceSum, reduced, 1, gathered, -1, -1, gamma, 2);
  Program reference_program = source;
  phx::mc::PreparedIntervalProgram prepared;
  const auto extent = static_cast<int64_t>(source.lower.size());
  PHX_CHECK(prepared.execute(source.lower.data(), source.upper.data(), extent) ==
            PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(prepared.bind(source.rows.data(), source.count(), source.indices.data(),
                          source.indices.size(), source.parameters.data(), source.parameters.size(),
                          extent) == PHX_MC_OK);
  PHX_CHECK(prepared.execute(source.lower.data(), source.upper.data(), extent - 1) ==
            PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(prepared.execute(nullptr, source.upper.data(), extent) == PHX_MC_INVALID_ARGUMENT);
  source.rows[0] = 999;
  source.indices[0] = 999;
  source.parameters[0] = -1.0;
  PHX_CHECK(execute(reference_program) == PHX_MC_OK);
  PHX_CHECK(prepared.execute(source.lower.data(), source.upper.data(), extent) == PHX_MC_OK);
  PHX_CHECK(identical(source.lower, reference_program.lower));
  PHX_CHECK(identical(source.upper, reference_program.upper));
  const Program before = source;
  PHX_CHECK(phx_mc_interval_program_execute(
                source.rows.data(), source.count(), source.indices.data(), source.indices.size(),
                source.parameters.data(), source.parameters.size(), source.lower.data(),
                source.upper.data(), extent) == PHX_MC_INVALID_INPUT);
  PHX_CHECK(prepared.bind(source.rows.data(), source.count(), source.indices.data(),
                          source.indices.size(), source.parameters.data(), source.parameters.size(),
                          extent) == PHX_MC_INVALID_INPUT);
  PHX_CHECK(prepared.execute(source.lower.data(), source.upper.data(), extent) ==
            PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(unchanged(source, before));
}

void floating_point_modes() {
  Program subnormal;
  const std::int64_t source = subnormal.values({{kSmallest, 0x1p-1060}, {0x1p-1023, 0x1p-1022}});
  const std::int64_t result = subnormal.slots(4);
  subnormal.row(kAdd, result, 2, source, -1, source, -1, 0);
  subnormal.row(kMultiply, result + 2, 2, source, -1, source, -1, 0);
  Program nearest = subnormal;
  PHX_CHECK(execute(nearest) == PHX_MC_OK);
  PHX_CHECK(same(nearest.lower[result], kSmallest));
  PHX_CHECK(same(nearest.lower[result + 2], -kSmallest));
  PHX_CHECK(same(nearest.upper[result + 2], kSmallest));

  // Branch opcodes and evidence on subnormal operands: a flushed or directed
  // caller mode must neither move the outward abs endpoints nor make
  // kSmallest look nonpositive.
  Program branchy;
  const std::int64_t tiny = branchy.values({{kSmallest, 1.0}, {-kSmallest, kSmallest}});
  const std::int64_t magnitude = branchy.slots(2);
  branchy.row(kAbsolute, magnitude, 2, tiny, -1, -1, -1, 0);
  const std::int64_t winners = branchy.slots(4);
  branchy.row(kExtremumPair, winners, 2, tiny, -1, magnitude, -1, 0);
  const std::int64_t boxes = branchy.index({0, 1});
  Evidence tiny_events;
  tiny_events.event(0, 1, 2, tiny, -1, boxes);
  Program branchy_nearest = branchy;
  Evidence nearest_events = tiny_events;
  PHX_CHECK(branches(branchy_nearest, nearest_events, 2) == PHX_MC_OK);
  PHX_CHECK((nearest_events.smooth == std::vector<std::uint8_t>{1, 0}));
  PHX_CHECK(same(branchy_nearest.lower[magnitude], step_down(kSmallest)));
  PHX_CHECK(same(branchy_nearest.lower[magnitude + 1], 0.0));
  PHX_CHECK(same(branchy_nearest.upper[magnitude + 1], step_up(kSmallest)));
  struct Hazard {
    bool flush;
    int rounding;
  };
  const std::array<Hazard, 5> hazards{{{true, FE_TONEAREST},
                                       {false, FE_UPWARD},
                                       {false, FE_DOWNWARD},
                                       {false, FE_TOWARDZERO},
                                       {true, FE_DOWNWARD}}};
  const auto initial_mode = phx::mc::floating_point_mode();
  const int initial_rounding = std::fegetround();
  for (const Hazard& hazard : hazards) {
    if (hazard.flush && !phx::mc::kFlushControl) continue;
    phx::mc::set_floating_point_mode(hazard.flush ? phx::mc::kFlushingMode
                                                  : phx::mc::kGradualNearestMode);
    PHX_CHECK(std::fesetround(hazard.rounding) == 0);
    const auto installed = phx::mc::floating_point_mode();
    Program call = subnormal;
    PHX_CHECK(execute(call) == PHX_MC_OK);
    PHX_CHECK(identical(call.lower, nearest.lower));
    PHX_CHECK(identical(call.upper, nearest.upper));
    Program branch_call = branchy;
    Evidence branch_events = tiny_events;
    PHX_CHECK(branches(branch_call, branch_events, 2) == PHX_MC_OK);
    PHX_CHECK(identical(branch_call.lower, branchy_nearest.lower));
    PHX_CHECK(identical(branch_call.upper, branchy_nearest.upper));
    PHX_CHECK(branch_events.smooth == nearest_events.smooth);
    PHX_CHECK(branch_events.continuous == nearest_events.continuous);
    Program refused_call = branchy;
    Evidence invalid_events;
    invalid_events.event(0, 9, 1, tiny, -1, -1);
    PHX_CHECK(branches(refused_call, invalid_events, 2) == PHX_MC_INVALID_INPUT);
    PHX_CHECK(unchanged(refused_call, branchy));
    // Invalid programs and arguments are refused inside the established scope.
    const std::int64_t invalid_row[8] = {99, 0, 1, 0, -1, -1, -1, 0};
    double low = 7.0, high = 7.0;
    PHX_CHECK(phx_mc_interval_program_execute(invalid_row, 1, nullptr, 0, nullptr, 0, &low, &high,
                                              1) == PHX_MC_INVALID_INPUT);
    PHX_CHECK(phx_mc_interval_program_execute(nullptr, -1, nullptr, 0, nullptr, 0, &low, &high,
                                              1) == PHX_MC_INVALID_ARGUMENT);
    PHX_CHECK(low == 7.0 && high == 7.0);
    std::uint64_t opcodes = 0;
    PHX_CHECK(phx_mc_interval_program_capabilities(&opcodes) == PHX_MC_OK && opcodes != 0);
    PHX_CHECK(phx_mc_interval_program_capabilities(nullptr) == PHX_MC_INVALID_ARGUMENT);
    PHX_CHECK(phx::mc::floating_point_mode() == installed);
    PHX_CHECK(std::fegetround() == hazard.rounding);
  }
  phx::mc::set_floating_point_mode(initial_mode);
  PHX_CHECK(std::fesetround(initial_rounding) == 0);
  PHX_CHECK(phx::mc::floating_point_mode() == initial_mode);
}

// A scope opened under a verified scope relies on that verification, and a
// program executed there gives the round-to-nearest result. A mode write in
// between ends the reliance: the verifying scope itself then answers by
// arithmetic again, and an inner scope establishes the mode and restores the
// written one.
void nested_mode_scopes() {
  Program subnormal;
  const std::int64_t source = subnormal.values({{kSmallest, 0x1p-1060}, {0x1p-1023, 0x1p-1022}});
  const std::int64_t result = subnormal.slots(4);
  subnormal.row(kAdd, result, 2, source, -1, source, -1, 0);
  subnormal.row(kMultiply, result + 2, 2, source, -1, source, -1, 0);
  Program nearest = subnormal;
  PHX_CHECK(execute(nearest) == PHX_MC_OK);
  const auto initial_mode = phx::mc::floating_point_mode();
  {
    const phx::mc::GradualNearestScope outer;
    PHX_CHECK(outer.established());
    Program inside = subnormal;
    PHX_CHECK(execute(inside) == PHX_MC_OK);
    PHX_CHECK(identical(inside.lower, nearest.lower));
    PHX_CHECK(identical(inside.upper, nearest.upper));
    if (phx::mc::kFlushControl) {
      phx::mc::set_floating_point_mode(phx::mc::kFlushingMode);
      PHX_CHECK(!phx::mc::gradual_nearest_arithmetic());
      PHX_CHECK(!outer.established());
      {
        const phx::mc::GradualNearestScope inner;
        PHX_CHECK(inner.established());
        PHX_CHECK(phx::mc::gradual_nearest_arithmetic());
      }
      PHX_CHECK(phx::mc::floating_point_mode() == phx::mc::kFlushingMode);
      Program flushed = subnormal;
      PHX_CHECK(execute(flushed) == PHX_MC_OK);
      PHX_CHECK(identical(flushed.lower, nearest.lower));
      PHX_CHECK(identical(flushed.upper, nearest.upper));
      PHX_CHECK(phx::mc::floating_point_mode() == phx::mc::kFlushingMode);
      PHX_CHECK(!outer.established());
      phx::mc::set_floating_point_mode(phx::mc::kGradualNearestMode);
      PHX_CHECK(outer.established());
      Program restored = subnormal;
      PHX_CHECK(execute(restored) == PHX_MC_OK);
      PHX_CHECK(identical(restored.lower, nearest.lower));
      PHX_CHECK(identical(restored.upper, nearest.upper));
      // A scope that was opened nested also answers by arithmetic once the
      // mode has been written under it.
      {
        const phx::mc::GradualNearestScope nested;
        PHX_CHECK(nested.established());
        phx::mc::set_floating_point_mode(phx::mc::kFlushingMode);
        PHX_CHECK(!nested.established());
        phx::mc::set_floating_point_mode(phx::mc::kGradualNearestMode);
        PHX_CHECK(nested.established());
      }
      PHX_CHECK(outer.established());
      PHX_CHECK(phx::mc::floating_point_mode() == phx::mc::kGradualNearestMode);
    }
  }
  PHX_CHECK(phx::mc::floating_point_mode() == initial_mode);
}

void batched_elementwise_arithmetic() {
  const std::int64_t rows[] = {kMultiply, 2, 1, 0, -1, 1, -1, 0, kAdd, 3, 1, 2, -1, 1, -1, 0};
  constexpr int count = 257, width = 4;
  std::vector<double> initial_lower(count * width), initial_upper(count * width);
  for (int i = 0; i < count; ++i) {
    initial_lower[i * width] = -0.1 * i;
    initial_upper[i * width] = 0.1 * (i + 1);
    initial_lower[i * width + 1] = 0.1;
    initial_upper[i * width + 1] = 0.3;
  }
  auto low1 = initial_lower, high1 = initial_upper;
  auto low4 = initial_lower, high4 = initial_upper;
  PHX_CHECK(phx_mc_interval_program_batch(rows, 2, nullptr, 0, nullptr, 0, low1.data(),
                                          high1.data(), width, count, 1) == PHX_MC_OK);
  PHX_CHECK(phx_mc_interval_program_batch(rows, 2, nullptr, 0, nullptr, 0, low4.data(),
                                          high4.data(), width, count, 4) == PHX_MC_OK);
  for (int i = 0; i < count; ++i) {
    double product_lower, product_upper, expected_lower, expected_upper;
    const int at = i * width;
    PHX_CHECK(phx_mc_interval_multiply(1, &initial_lower[at], &initial_upper[at],
                                       &initial_lower[at + 1], &initial_upper[at + 1],
                                       &product_lower, &product_upper) == PHX_MC_OK);
    PHX_CHECK(phx_mc_interval_sum(1, &product_lower, &product_upper, &initial_lower[at + 1],
                                  &initial_upper[at + 1], 0, &expected_lower,
                                  &expected_upper) == PHX_MC_OK);
    PHX_CHECK(same(low1[at + 3], expected_lower));
    PHX_CHECK(same(high1[at + 3], expected_upper));
    PHX_CHECK(same(low4[at + 3], expected_lower));
    PHX_CHECK(same(high4[at + 3], expected_upper));
  }
  const std::int64_t same_rows[] = {kSubtractSame, 1, 1, 0, -1, 0, -1, 0};
  double same_lower[] = {-3.0, 7.0, -kInfinity, 7.0};
  double same_upper[] = {4.0, 7.0, kInfinity, 7.0};
  PHX_CHECK(phx_mc_interval_program_batch(same_rows, 1, nullptr, 0, nullptr, 0, same_lower,
                                          same_upper, 2, 2, 4) == PHX_MC_OK);
  PHX_CHECK(same(same_lower[1], 0.0) && same(same_upper[1], 0.0));
  PHX_CHECK(same(same_lower[3], -kInfinity) && same(same_upper[3], kInfinity));
  const std::int64_t power_rows[] = {kPowerElementwise, 2, 1, 0, -1, 1, -1, 0};
  double power_lower[] = {-2.0, 0.0, 0.0, 0.0, -1.0, 0.5, 0.0, 0.0};
  double power_upper[] = {3.0, 0.0, 0.0, 0.0, -1.0, 0.5, 0.0, 0.0};
  PHX_CHECK(phx_mc_interval_program_batch(power_rows, 1, nullptr, 0, nullptr, 0, power_lower,
                                          power_upper, 4, 2, 1) == PHX_MC_OK);
  PHX_CHECK(same(power_lower[2], 1.0) && same(power_upper[2], 1.0));
  PHX_CHECK(same(power_lower[3], 0.0) && same(power_upper[3], 0.0));
  PHX_CHECK(same(power_lower[7], -1.0) && same(power_upper[7], -1.0));
  const std::int64_t invalid[] = {kReciprocal, 2, 1, 0, -1, -1, -1, 0};
  auto unchanged_low = initial_lower, unchanged_high = initial_upper;
  PHX_CHECK(phx_mc_interval_program_batch(invalid, 1, nullptr, 0, nullptr, 0, unchanged_low.data(),
                                          unchanged_high.data(), width, count,
                                          1) == PHX_MC_INVALID_INPUT);
  PHX_CHECK(identical(unchanged_low, initial_lower));
  PHX_CHECK(identical(unchanged_high, initial_upper));
  PHX_CHECK(phx_mc_interval_program_batch(rows, 2, nullptr, 0, nullptr, 0, unchanged_low.data(),
                                          unchanged_high.data(), width, count,
                                          0) == PHX_MC_INVALID_ARGUMENT);
}

}  // namespace

int main() {
  arithmetic_and_reductions();
  zero_times_unbounded_multiply();
  trigonometric_enclosures();
  tangent_enclosures();
  unary_interval_enclosures();
  interval_capability_query();
  compare_and_select();
  maximum_and_minimum();
  exponential_and_logarithm();
  branch_opcodes();
  branch_opcode_validation();
  branch_evidence();
  sign_clamped_sums();
  deterministic_random_programs();
  validation_and_empty_programs();
  prepared_ownership_and_refusal();
  batched_elementwise_arithmetic();
  floating_point_modes();
  nested_mode_scopes();
  return phx::mc::test::finish("test_interval_program");
}
