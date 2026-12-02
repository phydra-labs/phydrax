// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Exact Bernstein kernels, interval restriction, separation screen and the BVH
// pair stream: exact values, typed range refusals, and 1-vs-N thread identity.
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cfenv>
#include <cstdlib>
#include <new>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

#include "check.hpp"
#include "dyadic.hpp"
#include "exact_scalar.hpp"
#include "fp_hazards.hpp"
#include "phx_geom_base.h"
#include "wide_integer.hpp"

namespace {
thread_local int64_t allocation_countdown = -1;
thread_local std::size_t refused_size = 0;
std::atomic<int64_t> live_allocations{0};
}  // namespace

void* operator new(std::size_t size) {
  if (allocation_countdown == 0) {
    refused_size = size;
    allocation_countdown = -1;
    throw std::bad_alloc();
  }
  if (allocation_countdown > 0) --allocation_countdown;
  if (void* memory = std::malloc(size == 0 ? 1 : size)) {
    live_allocations.fetch_add(1, std::memory_order_relaxed);
    return memory;
  }
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* memory) noexcept {
  if (memory) live_allocations.fetch_sub(1, std::memory_order_relaxed);
  std::free(memory);
}
void operator delete[](void* memory) noexcept { ::operator delete(memory); }
void operator delete(void* memory, std::size_t) noexcept { ::operator delete(memory); }
void operator delete[](void* memory, std::size_t) noexcept { ::operator delete(memory); }

namespace {

using phx::mc::Int256;
using PairSet = std::set<std::pair<int64_t, int64_t>>;

constexpr int32_t kThreads = 4;

std::vector<std::uint8_t> words(const std::vector<int64_t>& values) {
  std::vector<std::uint8_t> out(values.size() * Int256::kBytes);
  for (std::size_t index = 0; index < values.size(); ++index) {
    Int256::from_int64(values[index]).store(out.data() + index * Int256::kBytes);
  }
  return out;
}

int64_t word(const std::vector<std::uint8_t>& bytes, std::size_t index) {
  const Int256 value = Int256::load(bytes.data() + index * Int256::kBytes);
  return static_cast<int64_t>(value.limb[0]);
}

Int256 power_of_two(int exponent) {
  Int256 out;
  out.limb[static_cast<std::size_t>(exponent / 64)] = std::uint64_t{1} << (exponent % 64);
  return out;
}

void test_wide_integer() {
  Int256 sum;
  PHX_CHECK(phx::mc::checked_add(Int256::from_int64(-5), Int256::from_int64(7), sum));
  PHX_CHECK(phx::mc::compare(sum, Int256::from_int64(2)) == 0);
  Int256 product;
  PHX_CHECK(phx::mc::checked_multiply(Int256::from_int64(-3), Int256::from_int64(-4), product));
  PHX_CHECK(phx::mc::compare(product, Int256::from_int64(12)) == 0);
  PHX_CHECK(phx::mc::checked_multiply(power_of_two(127), Int256::from_int64(-2), product));
  PHX_CHECK(product.negative());
  PHX_CHECK(!phx::mc::checked_multiply(power_of_two(128), power_of_two(127), product));
  PHX_CHECK(phx::mc::checked_multiply(power_of_two(128), power_of_two(126), product));
  PHX_CHECK(!phx::mc::checked_add(power_of_two(254), power_of_two(254), sum));
  Int256 shifted;
  PHX_CHECK(phx::mc::checked_shift_left(Int256::from_int64(-3), 100, shifted));
  PHX_CHECK(phx::mc::checked_multiply(Int256::from_int64(-3), power_of_two(100), product));
  PHX_CHECK(phx::mc::compare(shifted, product) == 0);
  PHX_CHECK(!phx::mc::checked_shift_left(Int256::from_int64(1), 255, shifted));
  PHX_CHECK(!phx::mc::checked_shift_left(Int256::from_int64(3), 254, shifted));
  PHX_CHECK(phx::mc::compare(Int256::from_int64(-1), Int256::from_int64(0)) < 0);
}

// Limb carries at their extremes, against products computed independently in
// exact integer arithmetic.
void test_wide_integer_carries() {
  constexpr std::uint64_t kOnes = ~std::uint64_t{0};
  std::uint64_t high = 0;
  PHX_CHECK(phx::mc::multiply_wide(kOnes, kOnes, high) == 1 && high == kOnes - 1);
  // (2^192 - 1)(2^63 - 1) = 2^255 - 2^192 - 2^63 + 1 propagates a carry through every limb.
  Int256 ones_192;
  ones_192.limb = {kOnes, kOnes, kOnes, 0};
  Int256 product;
  PHX_CHECK(phx::mc::checked_multiply(ones_192, Int256::from_int64(INT64_MAX), product));
  PHX_CHECK((product.limb ==
             std::array<std::uint64_t, 4>{0x8000000000000001u, kOnes, kOnes, 0x7FFFFFFFFFFFFFFEu}));
  PHX_CHECK(phx::mc::checked_multiply(ones_192, Int256::from_int64(-INT64_MAX), product));
  PHX_CHECK((product.limb ==
             std::array<std::uint64_t, 4>{0x7FFFFFFFFFFFFFFFu, 0, 0, 0x8000000000000001u}));
  Int256 ones_128;
  ones_128.limb = {kOnes, kOnes, 0, 0};
  PHX_CHECK(!phx::mc::checked_multiply(ones_128, ones_128, product));
  // (2^128 - 1)(2^126 - 1) = 2^254 - 2^128 - 2^126 + 1: each column sum overflows a
  // limb both when adding the stored partial product and when adding the incoming carry.
  Int256 ones_126;
  ones_126.limb = {kOnes, 0x3FFFFFFFFFFFFFFFu, 0, 0};
  PHX_CHECK(phx::mc::checked_multiply(ones_128, ones_126, product));
  PHX_CHECK((product.limb ==
             std::array<std::uint64_t, 4>{1, 0xC000000000000000u, kOnes - 1, 0x3FFFFFFFFFFFFFFFu}));
  PHX_CHECK(phx::mc::checked_multiply(phx::mc::wrapping_negate(ones_128), ones_126, product));
  PHX_CHECK((product.limb ==
             std::array<std::uint64_t, 4>{kOnes, 0x3FFFFFFFFFFFFFFFu, 1, 0xC000000000000000u}));
  Int256 sum;
  PHX_CHECK(phx::mc::checked_add(ones_192, Int256::from_int64(1), sum));
  PHX_CHECK(phx::mc::compare(sum, power_of_two(192)) == 0);
  PHX_CHECK(phx::mc::wrapping_negate(Int256{}).zero());

  std::int64_t signed_product = 0;
  PHX_CHECK(phx::mc::checked_multiply(INT64_MIN, std::int64_t{1}, signed_product) &&
            signed_product == INT64_MIN);
  PHX_CHECK(!phx::mc::checked_multiply(INT64_MIN, std::int64_t{-1}, signed_product));
  PHX_CHECK(
      phx::mc::checked_multiply(-(std::int64_t{1} << 32), std::int64_t{1} << 31, signed_product) &&
      signed_product == INT64_MIN);
  PHX_CHECK(
      !phx::mc::checked_multiply(std::int64_t{1} << 32, std::int64_t{1} << 31, signed_product));
  PHX_CHECK(phx::mc::checked_multiply(std::int64_t{3037000499}, std::int64_t{3037000499},
                                      signed_product) &&
            signed_product == 9223372030926249001);
  PHX_CHECK(!phx::mc::checked_multiply(std::int64_t{3037000500}, std::int64_t{3037000500},
                                       signed_product));
  std::uint64_t unsigned_product = 0;
  PHX_CHECK(phx::mc::checked_multiply(std::uint64_t{0xFFFFFFFFu}, std::uint64_t{0x100000001u},
                                      unsigned_product) &&
            unsigned_product == kOnes);
  PHX_CHECK(
      !phx::mc::checked_multiply(std::uint64_t{1} << 32, std::uint64_t{1} << 32, unsigned_product));
}

// Reference 64 x 64 -> 128-bit product from 16-bit schoolbook digits, a
// decomposition shared by none of multiply_wide's compiled routes.
std::array<std::uint64_t, 2> schoolbook_product(std::uint64_t a, std::uint64_t b) {
  std::array<std::uint64_t, 8> digits{};
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      digits[static_cast<std::size_t>(i + j)] +=
          ((a >> (16 * i)) & 0xFFFFu) * ((b >> (16 * j)) & 0xFFFFu);
    }
  }
  for (std::size_t k = 0; k + 1 < digits.size(); ++k) {
    digits[k + 1] += digits[k] >> 16;
    digits[k] &= 0xFFFFu;
  }
  std::array<std::uint64_t, 2> out{};
  for (std::size_t k = 0; k < digits.size(); ++k)
    out[k / 4] |= digits[k] << (16 * (k % 4));
  return out;
}

// Reference x * y + addend + carry_in: the schoolbook product plus two limbs with
// explicit carries.
std::array<std::uint64_t, 2> schoolbook_multiply_accumulate(std::uint64_t a, std::uint64_t b,
                                                            std::uint64_t c, std::uint64_t d) {
  std::array<std::uint64_t, 2> out = schoolbook_product(a, b);
  for (const std::uint64_t addend : {c, d}) {
    const std::uint64_t low = out[0] + addend;
    out[1] += low < addend ? 1 : 0;
    out[0] = low;
  }
  return out;
}

// Reference a + b + carry from 32-bit halves: (sum limb, carry out).
std::array<std::uint64_t, 2> halves_sum(std::uint64_t a, std::uint64_t b, std::uint64_t carry) {
  const std::uint64_t low = (a & 0xFFFFFFFFu) + (b & 0xFFFFFFFFu) + carry;
  const std::uint64_t high = (a >> 32) + (b >> 32) + (low >> 32);
  return {(high << 32) | (low & 0xFFFFFFFFu), high >> 32};
}

// The compiled add_with_carry route (compiler carry chain or portable form) equals
// the reference, including every carry out at the 2^64 - 1 boundaries.
void test_add_with_carry_matches_reference() {
  const std::vector<std::uint64_t> operands = {0,
                                               1,
                                               2,
                                               0x7FFFFFFFFFFFFFFFu,
                                               0x8000000000000000u,
                                               0xFFFFFFFFu,
                                               0x100000000u,
                                               ~std::uint64_t{0} - 1,
                                               ~std::uint64_t{0}};
  for (const std::uint64_t a : operands) {
    for (const std::uint64_t b : operands) {
      for (std::uint64_t carry_in = 0; carry_in < 2; ++carry_in) {
        std::uint64_t carry = carry_in;
        const std::uint64_t sum = phx::mc::add_with_carry(a, b, carry);
        PHX_CHECK((std::array<std::uint64_t, 2>{sum, carry} == halves_sum(a, b, carry_in)));
      }
    }
  }
  std::uint64_t carry = 1;
  PHX_CHECK(phx::mc::add_with_carry(~std::uint64_t{0}, ~std::uint64_t{0}, carry) ==
                ~std::uint64_t{0} &&
            carry == 1);
  std::mt19937_64 random(43);
  for (int trial = 0; trial < 100000; ++trial) {
    const std::uint64_t a = random();
    const std::uint64_t b = random();
    const std::uint64_t carry_in = random() & 1u;
    carry = carry_in;
    const std::uint64_t sum = phx::mc::add_with_carry(a, b, carry);
    PHX_CHECK((std::array<std::uint64_t, 2>{sum, carry} == halves_sum(a, b, carry_in)));
  }
}

// The compiled multiply_wide and multiply_accumulate routes (compiler wide multiply
// or portable split) equal the reference on boundary and random operands.
void test_multiply_wide_matches_schoolbook() {
  std::vector<std::uint64_t> operands = {0,
                                         1,
                                         2,
                                         0xFFFFFFFFu,
                                         0x100000000u,
                                         0xFFFFFFFF00000000u,
                                         0x8000000000000000u,
                                         0x7FFFFFFFFFFFFFFFu,
                                         ~std::uint64_t{0},
                                         ~std::uint64_t{0} - 1};
  for (const std::uint64_t a : operands) {
    for (const std::uint64_t b : operands) {
      std::uint64_t high = 0;
      const std::uint64_t low = phx::mc::multiply_wide(a, b, high);
      PHX_CHECK((std::array<std::uint64_t, 2>{low, high} == schoolbook_product(a, b)));
      for (const std::uint64_t c : operands) {
        const std::uint64_t d = ~c;
        const std::uint64_t fused = phx::mc::multiply_accumulate(a, b, c, d, high);
        PHX_CHECK((std::array<std::uint64_t, 2>{fused, high} ==
                   schoolbook_multiply_accumulate(a, b, c, d)));
      }
    }
  }
  // (2^64 - 1)^2 + 2 (2^64 - 1) = 2^128 - 1 is the largest fused value.
  constexpr std::uint64_t kOnes = ~std::uint64_t{0};
  std::uint64_t high = 0;
  PHX_CHECK(phx::mc::multiply_accumulate(kOnes, kOnes, kOnes, kOnes, high) == kOnes &&
            high == kOnes);
  std::mt19937_64 random(41);
  for (int trial = 0; trial < 100000; ++trial) {
    const std::uint64_t a = random();
    const std::uint64_t b = random() >> (trial % 64);
    const std::uint64_t c = random();
    const std::uint64_t d = random() >> (trial % 61);
    const std::uint64_t low = phx::mc::multiply_wide(a, b, high);
    PHX_CHECK((std::array<std::uint64_t, 2>{low, high} == schoolbook_product(a, b)));
    const std::uint64_t fused = phx::mc::multiply_accumulate(a, b, c, d, high);
    PHX_CHECK(
        (std::array<std::uint64_t, 2>{fused, high} == schoolbook_multiply_accumulate(a, b, c, d)));
  }
}

// Reference step of the host interval de Casteljau formula for one entry.
void test_interval_restrict() {
  std::mt19937_64 random(7);
  std::uniform_real_distribution<double> value(-3.0, 3.0);
  const int32_t degree = 3;
  const int64_t width = 5;
  const int64_t count = 97;
  const std::size_t entries = static_cast<std::size_t>((degree + 1) * width);
  std::vector<double> lower(static_cast<std::size_t>(count) * entries);
  std::vector<double> upper(lower.size());
  for (std::size_t index = 0; index < lower.size(); ++index) {
    const double a = value(random);
    const double b = value(random);
    lower[index] = std::min(a, b);
    upper[index] = std::max(a, b);
  }
  std::vector<double> parameters(static_cast<std::size_t>(count) * 4);
  std::vector<int32_t> sides(static_cast<std::size_t>(count));
  for (int64_t item = 0; item < count; ++item) {
    const double last = std::uniform_real_distribution<double>(0.25, 1.0)(random);
    const double ratio = std::uniform_real_distribution<double>(0.0, 0.75)(random);
    parameters[static_cast<std::size_t>(4 * item)] = last;
    parameters[static_cast<std::size_t>(4 * item + 1)] =
        item % 3 == 0 ? last : std::nextafter(last, 2.0);
    parameters[static_cast<std::size_t>(4 * item + 2)] = ratio;
    parameters[static_cast<std::size_t>(4 * item + 3)] = std::nextafter(ratio, 2.0);
    sides[static_cast<std::size_t>(item)] = static_cast<int32_t>(item % 4);
  }
  std::vector<double> one_lower(lower.size()), one_upper(lower.size());
  std::vector<double> many_lower(lower.size()), many_upper(lower.size());
  PHX_CHECK(phx_mc_interval_bernstein_restrict(count, degree, width, lower.data(), upper.data(),
                                               parameters.data(), sides.data(), one_lower.data(),
                                               one_upper.data(), 1) == PHX_MC_OK);
  PHX_CHECK(phx_mc_interval_bernstein_restrict(count, degree, width, lower.data(), upper.data(),
                                               parameters.data(), sides.data(), many_lower.data(),
                                               many_upper.data(), kThreads) == PHX_MC_OK);
  PHX_CHECK(std::memcmp(one_lower.data(), many_lower.data(), lower.size() * sizeof(double)) == 0);
  PHX_CHECK(std::memcmp(one_upper.data(), many_upper.data(), lower.size() * sizeof(double)) == 0);
  // Side mask 0 copies; every output encloses the exact restriction of the
  // midpoint net at the parameter midpoint (a containment spot check).
  for (int64_t item = 0; item < count; ++item) {
    const std::size_t base = static_cast<std::size_t>(item) * entries;
    if (sides[static_cast<std::size_t>(item)] == 0) {
      PHX_CHECK(std::equal(lower.begin() + static_cast<std::ptrdiff_t>(base),
                           lower.begin() + static_cast<std::ptrdiff_t>(base + entries),
                           one_lower.begin() + static_cast<std::ptrdiff_t>(base)));
    }
    for (std::size_t index = 0; index < entries; ++index) {
      PHX_CHECK(one_lower[base + index] <= one_upper[base + index]);
    }
  }
  // A degenerate point net restricted on the left keeps exact first rows.
  std::vector<double> point_lower = {1.0, 1.0, 1.0};
  const std::vector<double>& point_upper = point_lower;
  std::vector<double> point_parameters = {0.5, 0.5, 0.0, 0.0};
  std::vector<int32_t> point_sides = {1};
  std::vector<double> out_lower(3), out_upper(3);
  PHX_CHECK(phx_mc_interval_bernstein_restrict(1, 2, 1, point_lower.data(), point_upper.data(),
                                               point_parameters.data(), point_sides.data(),
                                               out_lower.data(), out_upper.data(), 1) == PHX_MC_OK);
  PHX_CHECK(out_lower[0] == 1.0 && out_upper[0] == 1.0);
  PHX_CHECK(out_lower[1] < 1.0 && out_upper[1] > 1.0);
  PHX_CHECK(out_lower[1] > 0.999999 && out_upper[1] < 1.000001);
}

void test_bernstein_controls() {
  // Simplex dimension 2: p(x, y) = 1 + 2x + 3y^2 at degree 2.
  // Controls in composition order (2,0,0),(1,1,0),(1,0,1),(0,2,0),(0,1,1),(0,0,2):
  // values 1, 2, 1, 3, 2, 4.
  const std::vector<int32_t> degrees = {2};
  const std::vector<int64_t> term_offsets = {0, 3};
  const std::vector<int32_t> exponents = {0, 0, 1, 0, 0, 2};
  const auto numerators = words({1, 2, 3});
  const std::vector<int64_t> control_offsets = {0, 6};
  std::vector<std::uint8_t> controls(6 * Int256::kBytes);
  std::vector<int64_t> denominators(1), extremes(2);
  std::vector<int32_t> status(1);
  PHX_CHECK(phx_mc_bernstein_controls(1, PHX_MC_BERNSTEIN_SIMPLEX, 2, degrees.data(),
                                      term_offsets.data(), exponents.data(), numerators.data(),
                                      control_offsets.data(), controls.data(), denominators.data(),
                                      extremes.data(), status.data(), 4, 1) == PHX_MC_OK);
  PHX_CHECK(status[0] == PHX_MC_OK);
  const int64_t expected[6] = {1, 2, 1, 3, 2, 4};
  for (std::size_t index = 0; index < 6; ++index) {
    PHX_CHECK(word(controls, index) == expected[index] * denominators[0]);
  }
  PHX_CHECK(extremes[0] == 0 && extremes[1] == 5);

  // Box degree (1, 2): p = x y^2 -> controls (C order): 0,0,0,0,0,1.
  const std::vector<int32_t> box_degrees = {1, 2};
  const std::vector<int32_t> box_exponents = {1, 2};
  const auto box_numerators = words({1});
  const std::vector<int64_t> box_terms = {0, 1};
  const std::vector<int64_t> box_offsets = {0, 6};
  PHX_CHECK(phx_mc_bernstein_controls(1, PHX_MC_BERNSTEIN_BOX, 2, box_degrees.data(),
                                      box_terms.data(), box_exponents.data(), box_numerators.data(),
                                      box_offsets.data(), controls.data(), denominators.data(),
                                      extremes.data(), status.data(), 4, 1) == PHX_MC_OK);
  PHX_CHECK(status[0] == PHX_MC_OK);
  for (std::size_t index = 0; index < 6; ++index) {
    PHX_CHECK(word(controls, index) == (index == 5 ? denominators[0] : 0));
  }
  // Box degree 2 on one axis: p = x -> controls 0, 1/2, 1.
  const std::vector<int32_t> line_degree = {2};
  const std::vector<int32_t> line_exponent = {1};
  const std::vector<int64_t> line_offsets = {0, 3};
  PHX_CHECK(phx_mc_bernstein_controls(1, PHX_MC_BERNSTEIN_BOX, 1, line_degree.data(),
                                      box_terms.data(), line_exponent.data(), box_numerators.data(),
                                      line_offsets.data(), controls.data(), denominators.data(),
                                      extremes.data(), status.data(), 4, 1) == PHX_MC_OK);
  PHX_CHECK(denominators[0] == 2);
  PHX_CHECK(word(controls, 0) == 0 && word(controls, 1) == 1 && word(controls, 2) == 2);

  // Prism (1, 1): p = z -> controls per triangle row (l = 0, 1): 0, 1.
  const std::vector<int32_t> prism_degree = {1, 1};
  const std::vector<int32_t> prism_exponent = {0, 0, 1};
  const std::vector<int64_t> prism_offsets = {0, 6};
  PHX_CHECK(phx_mc_bernstein_controls(
                1, PHX_MC_BERNSTEIN_PRISM, 3, prism_degree.data(), box_terms.data(),
                prism_exponent.data(), box_numerators.data(), prism_offsets.data(), controls.data(),
                denominators.data(), extremes.data(), status.data(), 4, 1) == PHX_MC_OK);
  for (std::size_t index = 0; index < 6; ++index) {
    PHX_CHECK(word(controls, index) == (index % 2 == 1 ? denominators[0] : 0));
  }

  // A numerator 2^252 times the weight 8 leaves the range: refused.
  std::vector<std::uint8_t> huge(Int256::kBytes);
  power_of_two(252).store(huge.data());
  const std::vector<int32_t> big_degree = {8};
  const std::vector<int32_t> big_exponent = {1, 0};
  const std::vector<int64_t> big_offsets = {0, 45};
  std::vector<std::uint8_t> big_controls(45 * Int256::kBytes);
  PHX_CHECK(phx_mc_bernstein_controls(1, PHX_MC_BERNSTEIN_SIMPLEX, 2, big_degree.data(),
                                      box_terms.data(), big_exponent.data(), huge.data(),
                                      big_offsets.data(), big_controls.data(), denominators.data(),
                                      extremes.data(), status.data(), 4, 1) == PHX_MC_OK);
  PHX_CHECK(status[0] == PHX_MC_RANGE_ERROR);
  // A control count disagreeing with the degree is an argument error.
  const std::vector<int64_t> wrong_offsets = {0, 5};
  PHX_CHECK(phx_mc_bernstein_controls(1, PHX_MC_BERNSTEIN_SIMPLEX, 2, degrees.data(),
                                      term_offsets.data(), exponents.data(), numerators.data(),
                                      wrong_offsets.data(), controls.data(), denominators.data(),
                                      extremes.data(), status.data(), 4,
                                      1) == PHX_MC_INVALID_ARGUMENT);

  // Thread invariance over a random batch.
  std::mt19937_64 random(11);
  const int64_t count = 203;
  std::vector<int32_t> batch_degrees;
  std::vector<int64_t> batch_terms = {0};
  std::vector<int32_t> batch_exponents;
  std::vector<int64_t> batch_numerators;
  std::vector<int64_t> batch_controls = {0};
  for (int64_t item = 0; item < count; ++item) {
    const int32_t degree = static_cast<int32_t>(1 + random() % 5);
    batch_degrees.push_back(degree);
    const int terms = static_cast<int>(1 + random() % 6);
    for (int term = 0; term < terms; ++term) {
      const int32_t a = static_cast<int32_t>(random() % (degree + 1));
      const int32_t b = static_cast<int32_t>(random() % (degree + 1 - a));
      batch_exponents.push_back(a);
      batch_exponents.push_back(b);
      batch_numerators.push_back(static_cast<int64_t>(random() % 2001) - 1000);
    }
    batch_terms.push_back(batch_terms.back() + terms);
    batch_controls.push_back(batch_controls.back() + (degree + 1) * (degree + 2) / 2);
  }
  const auto batch_words = words(batch_numerators);
  const std::size_t total = static_cast<std::size_t>(batch_controls.back());
  std::vector<std::uint8_t> one(total * Int256::kBytes), many(total * Int256::kBytes);
  std::vector<int64_t> one_den(count), many_den(count), one_ext(2 * count), many_ext(2 * count);
  std::vector<int32_t> one_status(count), many_status(count);
  PHX_CHECK(phx_mc_bernstein_controls(
                count, PHX_MC_BERNSTEIN_SIMPLEX, 2, batch_degrees.data(), batch_terms.data(),
                batch_exponents.data(), batch_words.data(), batch_controls.data(), one.data(),
                one_den.data(), one_ext.data(), one_status.data(), 4, 1) == PHX_MC_OK);
  PHX_CHECK(phx_mc_bernstein_controls(
                count, PHX_MC_BERNSTEIN_SIMPLEX, 2, batch_degrees.data(), batch_terms.data(),
                batch_exponents.data(), batch_words.data(), batch_controls.data(), many.data(),
                many_den.data(), many_ext.data(), many_status.data(), 4, kThreads) == PHX_MC_OK);
  PHX_CHECK(one == many && one_den == many_den && one_ext == many_ext && one_status == many_status);
}

// Dense degree-(6, 6, 6) box polynomials: 1024-bit words carry numerators near
// 2^600 exactly (the controls are the small ones shifted by 600 bits), and
// numerators near 2^1000 are refused at that width.
void test_wide_box_controls() {
  using Wide = phx::mc::WideInt<16>;
  std::mt19937_64 random(29);
  const std::vector<int32_t> degrees = {6, 6, 6};
  std::vector<int32_t> exponents;
  std::vector<int64_t> small;
  for (int32_t a = 0; a <= 6; ++a) {
    for (int32_t b = 0; b <= 6; ++b) {
      for (int32_t c = 0; c <= 6; ++c) {
        exponents.insert(exponents.end(), {a, b, c});
        small.push_back(static_cast<int64_t>(random() % 2001) - 1000);
      }
    }
  }
  const std::vector<int64_t> terms = {0, static_cast<int64_t>(small.size())};
  const std::vector<int64_t> offsets = {0, 343};
  const auto encode = [&](int shift) {
    std::vector<std::uint8_t> out(small.size() * Wide::kBytes);
    for (std::size_t index = 0; index < small.size(); ++index) {
      Wide value;
      PHX_CHECK(phx::mc::checked_shift_left(Wide::from_int64(small[index]), shift, value));
      value.store(out.data() + index * Wide::kBytes);
    }
    return out;
  };
  const auto run = [&](const std::vector<std::uint8_t>& numerators, int32_t parallelism,
                       std::vector<std::uint8_t>& controls, int64_t& denominator,
                       std::vector<int64_t>& extremes) {
    controls.assign(343 * Wide::kBytes, 0);
    extremes.assign(2, -1);
    int32_t status = -1;
    PHX_CHECK(phx_mc_bernstein_controls(1, PHX_MC_BERNSTEIN_BOX, 3, degrees.data(), terms.data(),
                                        exponents.data(), numerators.data(), offsets.data(),
                                        controls.data(), &denominator, extremes.data(), &status, 16,
                                        parallelism) == PHX_MC_OK);
    return status;
  };
  std::vector<std::uint8_t> base, shifted, threaded;
  std::vector<int64_t> base_extremes, shifted_extremes, threaded_extremes;
  int64_t base_denominator = 0, shifted_denominator = 0, threaded_denominator = 0;
  PHX_CHECK(run(encode(0), 1, base, base_denominator, base_extremes) == PHX_MC_OK);
  PHX_CHECK(run(encode(600), 1, shifted, shifted_denominator, shifted_extremes) == PHX_MC_OK);
  PHX_CHECK(run(encode(600), kThreads, threaded, threaded_denominator, threaded_extremes) ==
            PHX_MC_OK);
  PHX_CHECK(shifted == threaded && shifted_extremes == threaded_extremes);
  PHX_CHECK(base_denominator == shifted_denominator && base_extremes == shifted_extremes);
  for (std::size_t index = 0; index < 343; ++index) {
    Wide expected;
    PHX_CHECK(
        phx::mc::checked_shift_left(Wide::load(base.data() + index * Wide::kBytes), 600, expected));
    PHX_CHECK(phx::mc::compare(expected, Wide::load(shifted.data() + index * Wide::kBytes)) == 0);
  }
  PHX_CHECK(run(encode(1000), 1, shifted, shifted_denominator, shifted_extremes) ==
            PHX_MC_RANGE_ERROR);
}

void test_blossoms() {
  // Degree-2 triangle net; the identity corners return the net itself and the
  // subtriangle (0,0),(1/2,0),(0,1/2) (scale 2) scales value at corner 0.
  const std::vector<int32_t> degrees = {2, 2};
  const std::vector<int64_t> offsets = {0, 6, 12};
  const auto controls = words({5, -1, 4, 2, 7, 3, 5, -1, 4, 2, 7, 3});
  const auto corners = words({1, 0, 0, 0, 1, 0, 0, 0, 1, 2, 0, 0, 1, 1, 0, 1, 0, 1});
  std::vector<std::uint8_t> one(12 * Int256::kBytes), many(12 * Int256::kBytes);
  std::vector<int64_t> one_ext(4), many_ext(4);
  std::vector<int32_t> one_status(2), many_status(2);
  PHX_CHECK(phx_mc_simplex_bernstein_blossoms(2, 3, degrees.data(), offsets.data(), controls.data(),
                                              corners.data(), one.data(), one_ext.data(),
                                              one_status.data(), 4, 1) == PHX_MC_OK);
  PHX_CHECK(phx_mc_simplex_bernstein_blossoms(2, 3, degrees.data(), offsets.data(), controls.data(),
                                              corners.data(), many.data(), many_ext.data(),
                                              many_status.data(), 4, kThreads) == PHX_MC_OK);
  PHX_CHECK(one == many && one_ext == many_ext && one_status == many_status);
  PHX_CHECK(one_status[0] == PHX_MC_OK && one_status[1] == PHX_MC_OK);
  const int64_t net[6] = {5, -1, 4, 2, 7, 3};
  for (std::size_t index = 0; index < 6; ++index)
    PHX_CHECK(word(one, index) == net[index]);
  PHX_CHECK(one_ext[0] == 1 && one_ext[1] == 4);
  // Corner multiplicity (2,0,0) of the second item: corner 0 twice = 4 * net[(2,0,0)].
  PHX_CHECK(word(one, 6) == 4 * 5);
  // (1,1,0): blossom(c0, c1) = sum over weights: 2*(1*net200 + 1*net110) = 2*(5 - 1).
  PHX_CHECK(word(one, 7) == 2 * (5 - 1));
  // Overflowing corner weights are refused.
  std::vector<std::uint8_t> big_corners(9 * Int256::kBytes);
  for (std::size_t index = 0; index < 9; ++index)
    power_of_two(200).store(big_corners.data() + index * Int256::kBytes);
  PHX_CHECK(phx_mc_simplex_bernstein_blossoms(1, 3, degrees.data(), offsets.data(), controls.data(),
                                              big_corners.data(), one.data(), one_ext.data(),
                                              one_status.data(), 4, 1) == PHX_MC_OK);
  PHX_CHECK(one_status[0] == PHX_MC_RANGE_ERROR);
}

void test_bisect() {
  // Line group of degree 2 (slots 0, 1): x = (0, 4, 8) in index order (2,0),(1,1),(0,2).
  const std::vector<int32_t> indices = {2, 0, 1, 1, 0, 2};
  const auto nets = words({0, 4, 8, 0, 4, 8});
  std::vector<std::uint8_t> left(6 * Int256::kBytes), right(6 * Int256::kBytes);
  std::vector<std::uint8_t> left_many(6 * Int256::kBytes), right_many(6 * Int256::kBytes);
  int32_t exponent = -1;
  int32_t exponent_many = -1;
  std::vector<int32_t> status(2), status_many(2);
  PHX_CHECK(phx_mc_bernstein_bisect(2, 3, 2, 1, indices.data(), 0, 1, nets.data(), left.data(),
                                    right.data(), &exponent, status.data(), 4, 1) == PHX_MC_OK);
  PHX_CHECK(phx_mc_bernstein_bisect(2, 3, 2, 1, indices.data(), 0, 1, nets.data(), left_many.data(),
                                    right_many.data(), &exponent_many, status_many.data(), 4,
                                    kThreads) == PHX_MC_OK);
  PHX_CHECK(left == left_many && right == right_many && exponent == exponent_many);
  PHX_CHECK(exponent == 2 && status[0] == PHX_MC_OK);
  // Left half on [0, 1/2]: (0, 2, 4) -> numerators over 4: 0, 8, 16.
  PHX_CHECK(word(left, 0) == 0 && word(left, 1) == 8 && word(left, 2) == 16);
  // Right half on [1/2, 1]: (4, 6, 8) -> 16, 24, 32.
  PHX_CHECK(word(right, 0) == 16 && word(right, 1) == 24 && word(right, 2) == 32);
  // An incomplete line is invalid input.
  const std::vector<int32_t> broken = {2, 0, 1, 1, 1, 1};
  PHX_CHECK(phx_mc_bernstein_bisect(1, 3, 2, 1, broken.data(), 0, 1, nets.data(), left.data(),
                                    right.data(), &exponent, status.data(), 4,
                                    1) == PHX_MC_INVALID_INPUT);
  // Values that double past the range are refused.
  std::vector<std::uint8_t> huge(3 * Int256::kBytes);
  for (std::size_t index = 0; index < 3; ++index)
    power_of_two(254).store(huge.data() + index * Int256::kBytes);
  PHX_CHECK(phx_mc_bernstein_bisect(1, 3, 2, 1, indices.data(), 0, 1, huge.data(), left.data(),
                                    right.data(), &exponent, status.data(), 4, 1) == PHX_MC_OK);
  PHX_CHECK(status[0] == PHX_MC_RANGE_ERROR);
}

void test_separation_screen() {
  // Pair 0: first above z = 2, second below z = 1 -> separated along +z.
  // Pair 1: overlapping -> not separated. Pair 2: touching -> undecided.
  const std::vector<int64_t> first_offsets = {0, 2, 4, 5};
  const std::vector<int64_t> second_offsets = {0, 2, 4, 5};
  const std::vector<double> first = {0, 0, 2, 1, 1, 3, 0, 0, 0, 1, 1, 1, 0, 0, 1};
  const std::vector<double> second = {0, 0, 0, 1, 1, 1, 0, 0, 0.5, 1, 1, 2, 0, 0, 1};
  const std::vector<double> normals = {0, 0, 1, 0, 0, 1, 0, 0, 1};
  std::vector<int8_t> one(3), many(3);
  PHX_CHECK(phx_mc_separation_screen(3, 3, first_offsets.data(), first.data(), first.data(),
                                     second_offsets.data(), second.data(), second.data(),
                                     normals.data(), one.data(), 1) == PHX_MC_OK);
  PHX_CHECK(phx_mc_separation_screen(3, 3, first_offsets.data(), first.data(), first.data(),
                                     second_offsets.data(), second.data(), second.data(),
                                     normals.data(), many.data(), kThreads) == PHX_MC_OK);
  PHX_CHECK(one == many);
  PHX_CHECK(one[0] == PHX_MC_SEPARATION_SEPARATED);
  PHX_CHECK(one[1] == PHX_MC_SEPARATION_NOT_SEPARATED);
  PHX_CHECK(one[2] == PHX_MC_SEPARATION_UNDECIDED);
}

struct Tree {
  std::vector<double> node_min, node_max, node_size;
  std::vector<int64_t> left, right, leaf, leaf_items;
  std::vector<double> item_min, item_max;
  int64_t leaf_width = 2;

  phx_mc_bvh_tree_view view() const {
    return {static_cast<int64_t>(leaf.size()),
            static_cast<int64_t>(leaf_items.size()) / leaf_width,
            leaf_width,
            static_cast<int64_t>(item_min.size()) / 2,
            node_min.data(),
            node_max.data(),
            node_size.data(),
            left.data(),
            right.data(),
            leaf.data(),
            leaf_items.data(),
            item_min.data(),
            item_max.data()};
  }
};

// Median-split tree over 2D boxes with two items per leaf.
Tree build_tree(const std::vector<double>& lo, const std::vector<double>& hi) {
  Tree tree;
  tree.item_min = lo;
  tree.item_max = hi;
  const auto build = [&](auto&& self, std::vector<int64_t> items) -> int64_t {
    const int64_t node = static_cast<int64_t>(tree.leaf.size());
    tree.leaf.push_back(-1);
    tree.left.push_back(-1);
    tree.right.push_back(-1);
    double box[4] = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    for (const int64_t item : items) {
      for (int axis = 0; axis < 2; ++axis) {
        box[axis] = std::min(box[axis], lo[static_cast<std::size_t>(2 * item + axis)]);
        box[2 + axis] = std::max(box[2 + axis], hi[static_cast<std::size_t>(2 * item + axis)]);
      }
    }
    tree.node_min.insert(tree.node_min.end(), {box[0], box[1]});
    tree.node_max.insert(tree.node_max.end(), {box[2], box[3]});
    tree.node_size.push_back((box[2] - box[0]) + (box[3] - box[1]));
    if (items.size() <= 2) {
      tree.leaf[static_cast<std::size_t>(node)] = static_cast<int64_t>(tree.leaf_items.size()) / 2;
      tree.leaf_items.push_back(items[0]);
      tree.leaf_items.push_back(items.size() > 1 ? items[1] : -1);
      return node;
    }
    const int axis = (box[2] - box[0]) >= (box[3] - box[1]) ? 0 : 1;
    std::sort(items.begin(), items.end(), [&](int64_t a, int64_t b) {
      return lo[static_cast<std::size_t>(2 * a + axis)] <
             lo[static_cast<std::size_t>(2 * b + axis)];
    });
    const std::size_t half = items.size() / 2;
    const int64_t l = self(
        self,
        std::vector<int64_t>(items.begin(), items.begin() + static_cast<std::ptrdiff_t>(half)));
    const int64_t r = self(
        self, std::vector<int64_t>(items.begin() + static_cast<std::ptrdiff_t>(half), items.end()));
    tree.left[static_cast<std::size_t>(node)] = l;
    tree.right[static_cast<std::size_t>(node)] = r;
    return node;
  };
  std::vector<int64_t> items(lo.size() / 2);
  for (std::size_t item = 0; item < items.size(); ++item)
    items[item] = static_cast<int64_t>(item);
  build(build, items);
  return tree;
}

std::vector<std::pair<int64_t, int64_t>> drain(const Tree& a, const Tree& b, int32_t parallelism,
                                               int64_t item_block, int64_t node_block,
                                               std::vector<int64_t>& block_sizes) {
  const phx_mc_bvh_tree_view first = a.view();
  const phx_mc_bvh_tree_view second = b.view();
  phx_mc_bvh_pair_stream* stream = nullptr;
  PHX_CHECK(phx_mc_bvh_pair_stream_create(&first, &second, 2, 1, 0.0, 0.0, item_block, node_block,
                                          parallelism, &stream) == PHX_MC_OK);
  std::vector<std::pair<int64_t, int64_t>> pairs;
  const int64_t capacity = std::max<int64_t>(item_block, 4);
  std::vector<int64_t> first_items(static_cast<std::size_t>(capacity)),
      second_items(static_cast<std::size_t>(capacity)), ends(3);
  while (true) {
    int64_t blocks = 0;
    PHX_CHECK(phx_mc_bvh_pair_stream_next(stream, capacity, 3, first_items.data(),
                                          second_items.data(), ends.data(), &blocks) == PHX_MC_OK);
    if (blocks == 0) break;
    int64_t start = 0;
    for (int64_t block = 0; block < blocks; ++block) {
      const int64_t stop = ends[static_cast<std::size_t>(block)];
      block_sizes.push_back(stop - start);
      for (int64_t index = start; index < stop; ++index) {
        pairs.emplace_back(first_items[static_cast<std::size_t>(index)],
                           second_items[static_cast<std::size_t>(index)]);
      }
      start = stop;
    }
  }
  phx_mc_bvh_pair_stream_free(stream);
  return pairs;
}

void test_bvh_pair_stream() {
  std::mt19937_64 random(3);
  std::uniform_real_distribution<double> position(0.0, 10.0);
  std::uniform_real_distribution<double> extent(0.05, 1.0);
  const auto boxes = [&](std::size_t count, std::vector<double>& lo, std::vector<double>& hi) {
    for (std::size_t item = 0; item < count; ++item) {
      for (int axis = 0; axis < 2; ++axis) {
        const double start = position(random);
        lo.push_back(start);
        hi.push_back(start + extent(random));
      }
    }
  };
  std::vector<double> lo_a, hi_a, lo_b, hi_b;
  boxes(301, lo_a, hi_a);
  boxes(257, lo_b, hi_b);
  const Tree a = build_tree(lo_a, hi_a);
  const Tree b = build_tree(lo_b, hi_b);
  std::set<std::pair<int64_t, int64_t>> brute;
  for (int64_t i = 0; i < 301; ++i) {
    for (int64_t j = 0; j < 257; ++j) {
      bool overlap = true;
      for (int axis = 0; axis < 2; ++axis) {
        const double e = std::min(hi_a[static_cast<std::size_t>(2 * i + axis)],
                                  hi_b[static_cast<std::size_t>(2 * j + axis)]) -
                         std::max(lo_a[static_cast<std::size_t>(2 * i + axis)],
                                  lo_b[static_cast<std::size_t>(2 * j + axis)]);
        overlap = overlap && e >= 0.0;
      }
      if (overlap) brute.emplace(i, j);
    }
  }
  std::vector<int64_t> sizes_one, sizes_many, sizes_small;
  const auto one = drain(a, b, 1, 1 << 20, 1 << 16, sizes_one);
  // Coincident boxes: one leaf-pair chunk holds 40000 candidate pairs, so the
  // pair tests run on the worker pool; the order stays the serial order.
  std::vector<double> lo_c, hi_c;
  for (int item = 0; item < 200; ++item) {
    lo_c.insert(lo_c.end(), {0.0, 0.0});
    hi_c.insert(hi_c.end(), {1.0, 1.0});
  }
  const Tree c = build_tree(lo_c, hi_c);
  std::vector<int64_t> dense_one_sizes, dense_many_sizes;
  const auto dense_one = drain(c, c, 1, 1 << 20, 1 << 16, dense_one_sizes);
  const auto dense_many = drain(c, c, kThreads, 1 << 20, 1 << 16, dense_many_sizes);
  PHX_CHECK(dense_one.size() == 40000);
  PHX_CHECK(dense_one == dense_many && dense_one_sizes == dense_many_sizes);
  const auto many = drain(a, b, kThreads, 1 << 20, 1 << 16, sizes_many);
  PHX_CHECK(one == many && sizes_one == sizes_many);
  PHX_CHECK(PairSet(one.begin(), one.end()) == brute);
  PHX_CHECK(one.size() == brute.size());
  // Small blocks bound every yield and keep the pair set.
  const auto small = drain(a, b, 1, 8, 3, sizes_small);
  PHX_CHECK(PairSet(small.begin(), small.end()) == brute);
  PHX_CHECK(small.size() == brute.size());
  PHX_CHECK(*std::max_element(sizes_small.begin(), sizes_small.end()) <= 8);
}

void test_rounded_quotient_zero_sign() {
  using phx::mc::Dyadic;
  using phx::mc::exact::rounded_quotient;
  for (double denominator : {1.0, -1.0, 3.0, -3.0}) {
    const double zero = rounded_quotient(Dyadic(0.0), Dyadic(denominator));
    PHX_CHECK(zero == 0.0 && !std::signbit(zero));
  }
  const double tiny = std::numeric_limits<double>::denorm_min();
  const double negative_underflow = rounded_quotient(Dyadic(-tiny), Dyadic(4.0));
  const double negative_underflow_reversed = rounded_quotient(Dyadic(tiny), Dyadic(-4.0));
  PHX_CHECK(negative_underflow == 0.0 && std::signbit(negative_underflow));
  PHX_CHECK(negative_underflow_reversed == 0.0 && std::signbit(negative_underflow_reversed));
  PHX_CHECK(rounded_quotient(Dyadic(tiny), Dyadic(1.0)) == tiny);
  PHX_CHECK(rounded_quotient(Dyadic(-tiny), Dyadic(1.0)) == -tiny);
  PHX_CHECK(rounded_quotient(Dyadic(1.0), Dyadic(2.0)) == 0.5);
  PHX_CHECK(rounded_quotient(Dyadic(1.0), Dyadic(-2.0)) == -0.5);
  // IEEE-754 bit patterns independently obtained from Python Fraction -> float.
  PHX_CHECK(std::bit_cast<uint64_t>(rounded_quotient(Dyadic(1.0), Dyadic(3.0))) ==
            UINT64_C(0x3fd5555555555555));
  PHX_CHECK(std::bit_cast<uint64_t>(rounded_quotient(Dyadic(-1.0), Dyadic(3.0))) ==
            UINT64_C(0xbfd5555555555555));
  PHX_CHECK(std::bit_cast<uint64_t>(rounded_quotient(Dyadic(tiny) * Dyadic(3.0), Dyadic(2.0))) ==
            UINT64_C(2));
  PHX_CHECK(std::bit_cast<uint64_t>(rounded_quotient(Dyadic(-tiny) * Dyadic(3.0), Dyadic(2.0))) ==
            UINT64_C(0x8000000000000002));
  bool refused = false;
  try {
    (void)rounded_quotient(Dyadic(0.0), Dyadic(0.0));
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  PHX_CHECK(refused);
}

void test_interval_containment() {
  using phx::mc::Dyadic;
  const double tiny = std::numeric_limits<double>::denorm_min();
  const double inputs[][4] = {{0, tiny, 0, .5}, {-tiny, 0, 0, .5}, {-tiny, tiny, -.5, .5},
                              {.1, .2, .3, .4}, {-3, -1, 2, 7},    {1e-300, 2e-300, .1, .2}};
  const int original = std::fegetround();
  PHX_CHECK(std::fesetround(FE_UPWARD) == 0);
  for (const auto& in : inputs) {
    double lo = 9, hi = 9;
    PHX_CHECK(phx_mc_interval_multiply(1, in, in + 1, in + 2, in + 3, &lo, &hi) == PHX_MC_OK);
    PHX_CHECK(std::fegetround() == FE_UPWARD);
    for (int a = 0; a < 2; ++a) {
      for (int b = 2; b < 4; ++b) {
        const Dyadic exact = Dyadic(in[a]) * Dyadic(in[b]);
        PHX_CHECK((exact - Dyadic(lo)).sign() >= 0);
        PHX_CHECK((Dyadic(hi) - exact).sign() >= 0);
      }
    }
  }
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double zero = 0, one = 1, negative = -1;
  for (int subtract : {0, 1}) {
    for (bool lower_nan : {false, true}) {
      double lo = 9, hi = 9;
      PHX_CHECK(phx_mc_interval_sum(1, lower_nan ? &nan : &zero, lower_nan ? &negative : &nan,
                                    &zero, &one, subtract, &lo, &hi) == PHX_MC_OK);
      PHX_CHECK(lo == -INFINITY && hi == INFINITY);
      PHX_CHECK(std::fegetround() == FE_UPWARD);
    }
  }
  PHX_CHECK(std::fesetround(original) == 0);
}

bool same_bits(const std::vector<double>& first, const std::vector<double>& second) {
  return first.size() == second.size() &&
         std::memcmp(first.data(), second.data(), first.size() * sizeof(double)) == 0;
}

// Every kernel entry gives its round-to-nearest, gradual-underflow result
// under hazardous caller modes, and rejects a negative subnormal tolerance
// before reading the caller's mode.
void test_floating_point_hazards() {
  const double tiny = std::numeric_limits<double>::denorm_min();
  const std::vector<double> a_lo = {0, -tiny, -tiny, .1, -3, 1e-300, 0x1p-1060};
  const std::vector<double> a_hi = {tiny, 0, tiny, .2, -1, 2e-300, 0x1p-1059};
  const std::vector<double> b_lo = {0, 0, -.5, .3, 2, .1, -0x1p-1060};
  const std::vector<double> b_hi = {.5, .5, .5, .4, 7, .2, 0x1p-1061};
  const int64_t intervals = static_cast<int64_t>(a_lo.size());
  const auto multiply = [&](std::vector<double>& lo, std::vector<double>& hi) {
    lo.assign(a_lo.size(), 9.0);
    hi.assign(a_lo.size(), 9.0);
    return phx_mc_interval_multiply(intervals, a_lo.data(), a_hi.data(), b_lo.data(), b_hi.data(),
                                    lo.data(), hi.data());
  };
  const auto sum = [&](int32_t subtract, std::vector<double>& lo, std::vector<double>& hi) {
    lo.assign(a_lo.size(), 9.0);
    hi.assign(a_lo.size(), 9.0);
    return phx_mc_interval_sum(intervals, a_lo.data(), a_hi.data(), b_lo.data(), b_hi.data(),
                               subtract, lo.data(), hi.data());
  };
  std::vector<double> product_lo, product_hi, sum_lo, sum_hi, difference_lo, difference_hi;
  PHX_CHECK(multiply(product_lo, product_hi) == PHX_MC_OK);
  PHX_CHECK(sum(0, sum_lo, sum_hi) == PHX_MC_OK);
  PHX_CHECK(sum(1, difference_lo, difference_hi) == PHX_MC_OK);
  PHX_CHECK(product_lo[4] == -21.0 && product_hi[4] == -2.0);
  PHX_CHECK(sum_lo[4] == -1.0 && sum_hi[4] == 6.0);
  PHX_CHECK(difference_lo[4] == -10.0 && difference_hi[4] == -3.0);

  const std::vector<double> net = {1.0, 1.0, 1.0, 0.5, 0.25, 0x1p-1060};
  const std::vector<double> parameters = {0.5, 0.5, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0};
  const std::vector<int32_t> sides = {1, 3};
  const auto restrict_nets = [&](std::vector<double>& lo, std::vector<double>& hi) {
    lo.assign(net.size(), 9.0);
    hi.assign(net.size(), 9.0);
    return phx_mc_interval_bernstein_restrict(2, 2, 1, net.data(), net.data(), parameters.data(),
                                              sides.data(), lo.data(), hi.data(), 1);
  };
  std::vector<double> restricted_lo, restricted_hi;
  PHX_CHECK(restrict_nets(restricted_lo, restricted_hi) == PHX_MC_OK);
  PHX_CHECK(restricted_lo[0] == 1.0 && restricted_hi[0] == 1.0);

  const std::vector<int64_t> offsets = {0, 2, 4, 5};
  const std::vector<double> first = {0, 0, 2, 1, 1, 3, 0, 0, 0, 1, 1, 1, 0, 0, 1};
  const std::vector<double> second = {0, 0, 0, 1, 1, 1, 0, 0, 0.5, 1, 1, 2, 0, 0, 1};
  const std::vector<double> normals = {0, 0, 1, 0, 0, 1, 0, 0, 1};
  const auto screen = [&](std::vector<int8_t>& decisions) {
    decisions.assign(3, 9);
    return phx_mc_separation_screen(3, 3, offsets.data(), first.data(), first.data(),
                                    offsets.data(), second.data(), second.data(), normals.data(),
                                    decisions.data(), 1);
  };
  std::vector<int8_t> screened;
  PHX_CHECK(screen(screened) == PHX_MC_OK);
  PHX_CHECK(screened ==
            std::vector<int8_t>({PHX_MC_SEPARATION_SEPARATED, PHX_MC_SEPARATION_NOT_SEPARATED,
                                 PHX_MC_SEPARATION_UNDECIDED}));

  std::mt19937_64 random(11);
  std::uniform_real_distribution<double> position(0.0, 4.0);
  std::vector<double> box_lo, box_hi;
  for (int item = 0; item < 24; ++item) {
    for (int axis = 0; axis < 2; ++axis) {
      const double start = position(random);
      box_lo.push_back(start);
      box_hi.push_back(start + 0.75);
    }
  }
  const Tree tree = build_tree(box_lo, box_hi);
  std::vector<int64_t> pair_sizes;
  const auto pairs = drain(tree, tree, 1, 8, 3, pair_sizes);
  PHX_CHECK(pairs.size() >= 24);
  const phx_mc_bvh_tree_view view = tree.view();
  const auto create_negative = [&](double absolute, double relative) {
    phx_mc_bvh_pair_stream* stream = nullptr;
    const int32_t status =
        phx_mc_bvh_pair_stream_create(&view, &view, 2, 1, absolute, relative, 8, 3, 1, &stream);
    PHX_CHECK(stream == nullptr);
    phx_mc_bvh_pair_stream_free(stream);
    return status;
  };
  PHX_CHECK(create_negative(-0x1p-1074, 0.0) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(create_negative(0.0, -0x1p-1074) == PHX_MC_INVALID_ARGUMENT);

  phx::mc::test::under_floating_point_hazards([&](const phx::mc::test::FloatingPointHazard&) {
    std::vector<double> lo, hi;
    PHX_CHECK(multiply(lo, hi) == PHX_MC_OK);
    PHX_CHECK(same_bits(lo, product_lo) && same_bits(hi, product_hi));
    PHX_CHECK(sum(0, lo, hi) == PHX_MC_OK);
    PHX_CHECK(same_bits(lo, sum_lo) && same_bits(hi, sum_hi));
    PHX_CHECK(sum(1, lo, hi) == PHX_MC_OK);
    PHX_CHECK(same_bits(lo, difference_lo) && same_bits(hi, difference_hi));
    PHX_CHECK(restrict_nets(lo, hi) == PHX_MC_OK);
    PHX_CHECK(same_bits(lo, restricted_lo) && same_bits(hi, restricted_hi));
    std::vector<int8_t> decisions;
    PHX_CHECK(screen(decisions) == PHX_MC_OK);
    PHX_CHECK(decisions == screened);
    std::vector<int64_t> sizes;
    PHX_CHECK(drain(tree, tree, 1, 8, 3, sizes) == pairs);
    PHX_CHECK(sizes == pair_sizes);
    PHX_CHECK(create_negative(-0x1p-1074, 0.0) == PHX_MC_INVALID_ARGUMENT);
    PHX_CHECK(create_negative(0.0, -0x1p-1074) == PHX_MC_INVALID_ARGUMENT);
  });
}

void test_boundary_sizes_and_exponents() {
  double output = 23;
  int32_t exponent = 23, status = 23;
  int64_t extremes[2] = {23, 23}, denominator = 23;
  const int64_t offsets[2] = {0, 1};
  const int32_t degrees[2] = {0, 0};
  const int32_t indices[2] = {INT32_MAX, 1};
  auto bytes = words({23});
  const auto original = bytes;
  PHX_CHECK(phx_mc_interval_bernstein_restrict(0, 3, int64_t{1} << 62, nullptr, nullptr, nullptr,
                                               nullptr, &output, &output,
                                               1) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(output == 23);
  PHX_CHECK(phx_mc_simplex_bernstein_blossoms(0, 1 << 30, nullptr, offsets, nullptr, nullptr,
                                              bytes.data(), extremes, &status, 4,
                                              1) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(phx_mc_bernstein_bisect(0, int64_t{1} << 55, 2, INT32_MAX, indices, 0, 1, nullptr,
                                    bytes.data(), bytes.data(), &exponent, &status, 4,
                                    1) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(phx_mc_bernstein_bisect(1, 1, 2, 1, indices, 0, 1, bytes.data(), bytes.data(),
                                    bytes.data(), &exponent, &status, 4,
                                    1) == PHX_MC_INVALID_INPUT);
  PHX_CHECK(bytes == original && exponent == 23 && status == 23 && extremes[0] == 23);
  const int32_t prism_exponents[3] = {INT32_MAX, INT32_MAX, 0};
  PHX_CHECK(phx_mc_bernstein_controls(1, PHX_MC_BERNSTEIN_PRISM, 3, degrees, offsets,
                                      prism_exponents, original.data(), offsets, bytes.data(),
                                      &denominator, extremes, &status, 4, 1) == PHX_MC_OK);
  PHX_CHECK(status == PHX_MC_INVALID_INPUT && bytes == original && denominator == 23);
  // A million-part constant polynomial needs linear storage, not a million stack frames.
  const int32_t dimension = 1000000;
  const std::vector<int32_t> constant_exponents(static_cast<std::size_t>(dimension), 0);
  PHX_CHECK(phx_mc_bernstein_controls(1, PHX_MC_BERNSTEIN_SIMPLEX, dimension, degrees, offsets,
                                      constant_exponents.data(), original.data(), offsets,
                                      bytes.data(), &denominator, extremes, &status, 4,
                                      1) == PHX_MC_OK);
  PHX_CHECK(status == PHX_MC_OK && bytes == original && denominator == 1);
}

void test_bvh_structure_and_failure() {
  Tree leaf = build_tree({0, 0}, {1, 1});
  auto leaf_view = leaf.view();
  auto create = [&](const phx_mc_bvh_tree_view& a, phx_mc_bvh_pair_stream** stream) {
    return phx_mc_bvh_pair_stream_create(&a, &leaf_view, 2, 1, 0, 0, 4, 1, 1, stream);
  };
  Tree malformed = leaf;
  malformed.leaf[0] = -1;
  malformed.left[0] = malformed.right[0] = 0;
  auto view = malformed.view();
  phx_mc_bvh_pair_stream* stream = nullptr;
  PHX_CHECK(create(view, &stream) == PHX_MC_INVALID_ARGUMENT && stream == nullptr);
  malformed = build_tree({0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1, 1});
  malformed.leaf[1] = -1;
  malformed.left[1] = 0;
  malformed.right[1] = 2;
  view = malformed.view();
  PHX_CHECK(create(view, &stream) == PHX_MC_INVALID_ARGUMENT && stream == nullptr);
  malformed.left[1] = malformed.right[1] = 2;
  view = malformed.view();
  PHX_CHECK(create(view, &stream) == PHX_MC_INVALID_ARGUMENT && stream == nullptr);
  view = leaf_view;
  view.leaf_count = 0;
  view.leaf_width = INT64_MAX;
  PHX_CHECK(create(view, &stream) == PHX_MC_INVALID_ARGUMENT && stream == nullptr);
  PHX_CHECK(phx_mc_bvh_pair_stream_create(&leaf_view, &leaf_view, 2, 1, 0, 0, INT64_MAX, 1, 1,
                                          &stream) == PHX_MC_INVALID_ARGUMENT &&
            stream == nullptr);
  // Iteratively built comb: every internal node owns a leaf and the next link.
  constexpr int64_t depth = 100000;
  Tree deep;
  deep.leaf_width = 1;
  deep.item_min = {0, 0};
  deep.item_max = {1, 1};
  deep.node_min.assign(static_cast<std::size_t>(2 * (2 * depth + 1)), 0);
  deep.node_max.assign(deep.node_min.size(), 1);
  deep.node_size.assign(static_cast<std::size_t>(2 * depth + 1), 2);
  deep.left.assign(deep.node_size.size(), -1);
  deep.right = deep.left;
  deep.leaf.assign(deep.node_size.size(), -1);
  deep.leaf_items.assign(static_cast<std::size_t>(depth + 1), 0);
  // Last link is the final leaf; side leaves start at depth + 1.
  for (int64_t i = 0; i < depth; ++i) {
    deep.left[static_cast<std::size_t>(i)] = depth + 1 + i;
    deep.right[static_cast<std::size_t>(i)] = i + 1;
    deep.leaf[static_cast<std::size_t>(depth + 1 + i)] = i;
  }
  deep.leaf[static_cast<std::size_t>(depth)] = depth;
  view = deep.view();
  PHX_CHECK(create(view, &stream) == PHX_MC_OK);
  phx_mc_bvh_pair_stream_free(stream);

  const Tree dense = build_tree(std::vector<double>(32, 0), std::vector<double>(32, 1));
  const auto dense_view = dense.view();
  int64_t first[4], second[4], ends[1], blocks;
  // Every allocation on the complete multi-level traversal is failed in turn,
  // including flags.assign and pending-block splitting. Retry must stay terminal.
  bool reached_success = false, failed_flags = false;
  int64_t failures = 0;
  for (int64_t fail_at = 0; !reached_success; ++fail_at) {
    const auto baseline = live_allocations.load();
    PHX_CHECK(create(dense_view, &stream) == PHX_MC_OK);
    allocation_countdown = fail_at;
    refused_size = 0;
    int32_t result;
    do {
      result = phx_mc_bvh_pair_stream_next(stream, 4, 1, first, second, ends, &blocks);
    } while (result == PHX_MC_OK && blocks != 0);
    allocation_countdown = -1;
    if (result == PHX_MC_ALLOCATION_FAILURE) {
      ++failures;
      failed_flags = failed_flags || refused_size == 4;
      PHX_CHECK(phx_mc_bvh_pair_stream_next(stream, 4, 1, first, second, ends, &blocks) ==
                PHX_MC_ALLOCATION_FAILURE);
    } else {
      PHX_CHECK(result == PHX_MC_OK);
      reached_success = true;
    }
    phx_mc_bvh_pair_stream_free(stream);
    PHX_CHECK(live_allocations.load() == baseline);
  }
  PHX_CHECK(failed_flags && failures > 20);
  PHX_CHECK(create(leaf_view, &stream) == PHX_MC_OK);
  blocks = 23;
  PHX_CHECK(phx_mc_bvh_pair_stream_next(stream, 3, 1, first, second, ends, &blocks) ==
            PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(blocks == 23);
  PHX_CHECK(phx_mc_bvh_pair_stream_next(stream, 4, 1, first, second, ends, &blocks) == PHX_MC_OK);
  PHX_CHECK(blocks == 1 && ends[0] == 1 && first[0] == 0 && second[0] == 0);
  phx_mc_bvh_pair_stream_free(stream);
}

template <std::size_t Limbs>
void test_multichunk_exact() {
  using Wide = phx::mc::WideInt<Limbs>;
  constexpr std::size_t count = 65, rows = 3;
  const int32_t indices[] = {2, 0, 1, 1, 0, 2};
  std::vector<int32_t> degrees(count, 2), exponents(count, 1), status(count), other_status(count);
  std::vector<int64_t> offsets(count + 1), terms(count + 1), extremes(2 * count),
      other_extremes(2 * count), denominators(count), other_denominators(count);
  std::vector<uint8_t> nets(count * rows * Wide::kBytes), numerators(count * Wide::kBytes),
      corners(count * 4 * Wide::kBytes);
  for (std::size_t i = 0; i < count; ++i) {
    offsets[i + 1] = static_cast<int64_t>((i + 1) * rows);
    terms[i + 1] = static_cast<int64_t>(i + 1);
    Wide value = Wide::from_int64(4);
    if (i % 3 == 1) {
      value = Wide{};
      value.limb[Limbs - 1] = uint64_t{1} << 62;
    }
    value.store(numerators.data() + i * Wide::kBytes);
    for (std::size_t r = 0; r < rows; ++r)
      value.store(nets.data() + (i * rows + r) * Wide::kBytes);
    Wide::from_int64(2).store(corners.data() + (4 * i) * Wide::kBytes);
    Wide::from_int64(2).store(corners.data() + (4 * i + 3) * Wide::kBytes);
  }
  for (int operation = 0; operation < 3; ++operation) {
    std::vector<uint8_t> one(nets.size(), 0), many(nets.size(), 0), right(nets.size(), 0),
        right_many(nets.size(), 0);
    int32_t exponent = -1, other_exponent = -1;
    auto run = [&](int threads, std::vector<uint8_t>& out, std::vector<uint8_t>& out_right,
                   std::vector<int32_t>& statuses, std::vector<int64_t>& ext,
                   std::vector<int64_t>& den, int32_t& exp) {
      if (operation == 0)
        return phx_mc_bernstein_controls(count, PHX_MC_BERNSTEIN_BOX, 1, degrees.data(),
                                         terms.data(), exponents.data(), numerators.data(),
                                         offsets.data(), out.data(), den.data(), ext.data(),
                                         statuses.data(), Limbs, threads);
      if (operation == 1)
        return phx_mc_simplex_bernstein_blossoms(count, 2, degrees.data(), offsets.data(),
                                                 nets.data(), corners.data(), out.data(),
                                                 ext.data(), statuses.data(), Limbs, threads);
      return phx_mc_bernstein_bisect(count, rows, 2, 1, indices, 0, 1, nets.data(), out.data(),
                                     out_right.data(), &exp, statuses.data(), Limbs, threads);
    };
    PHX_CHECK(run(1, one, right, status, extremes, denominators, exponent) == PHX_MC_OK);
    PHX_CHECK(run(kThreads, many, right_many, other_status, other_extremes, other_denominators,
                  other_exponent) == PHX_MC_OK);
    PHX_CHECK(status == other_status && one == many && right == right_many);
    PHX_CHECK(extremes == other_extremes && denominators == other_denominators);
    PHX_CHECK(exponent == other_exponent);
    for (std::size_t i = 0; i < count; ++i) {
      PHX_CHECK(status[i] == (i % 3 == 1 ? PHX_MC_RANGE_ERROR : PHX_MC_OK));
      if (status[i] != PHX_MC_OK) continue;
      for (std::size_t r = 0; r < rows; ++r) {
        const int64_t expected = operation == 0 ? static_cast<int64_t>(4 * r) : 16;
        PHX_CHECK(phx::mc::compare(Wide::load(one.data() + (i * rows + r) * Wide::kBytes),
                                   Wide::from_int64(expected)) == 0);
      }
    }
  }
}

}  // namespace

int main() {
  test_wide_integer();
  test_wide_integer_carries();
  test_add_with_carry_matches_reference();
  test_multiply_wide_matches_schoolbook();
  test_interval_restrict();
  test_bernstein_controls();
  test_wide_box_controls();
  test_blossoms();
  test_bisect();
  test_separation_screen();
  test_bvh_pair_stream();
  test_rounded_quotient_zero_sign();
  test_interval_containment();
  test_floating_point_hazards();
  test_boundary_sizes_and_exponents();
  test_bvh_structure_and_failure();
  test_multichunk_exact<4>();
  test_multichunk_exact<8>();
  test_multichunk_exact<16>();
  test_multichunk_exact<32>();
  test_multichunk_exact<64>();
  return phx::mc::test::finish("test_exact_kernels");
}
