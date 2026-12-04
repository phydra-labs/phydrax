//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Exact JAX-compatible Threefry2x32 (20-round) counter-based PRNG.
// Bit-identical to JAX `jax.random` (`threefry2x32` with
// `jax_threefry_partitionable=True`): `key`, `fold_in`, `split`, `bits`,
// `uniform` (float32/float64), and `randint` (int32/int64).
#pragma once

#include <bit>
#include <cstdint>
#include <utility>

namespace phx::compute {

struct ThreefryKey {
  uint32_t k0 = 0;
  uint32_t k1 = 0;

  constexpr bool operator==(const ThreefryKey&) const noexcept = default;
};

// Construct a raw Threefry2x32 key from a 64-bit integer seed, matching
// `jax.random.key_data(jax.random.key(seed))` = [seed >> 32, seed & 0xffffffff].
constexpr ThreefryKey threefry_key(uint64_t seed) noexcept {
  return ThreefryKey{
      static_cast<uint32_t>(seed >> 32u),
      static_cast<uint32_t>(seed & 0xFFFFFFFFu),
  };
}

namespace threefry_detail {

constexpr uint32_t rotl32(uint32_t x, unsigned int r) noexcept {
  return (x << r) | (x >> (32u - r));
}

constexpr void apply_round(uint32_t& x0, uint32_t& x1, unsigned int r) noexcept {
  x0 += x1;
  x1 = rotl32(x1, r);
  x1 ^= x0;
}

}  // namespace threefry_detail

// Full 20-round Threefry2x32 cipher matching `jax._src.random.threefry2x32`.
constexpr std::pair<uint32_t, uint32_t> threefry2x32(ThreefryKey key, uint32_t x0,
                                                     uint32_t x1) noexcept {
  const uint32_t ks0 = key.k0;
  const uint32_t ks1 = key.k1;
  const uint32_t ks2 = ks0 ^ ks1 ^ 0x1BD11BDAu;

  x0 += ks0;
  x1 += ks1;

  // Rounds 1..4
  threefry_detail::apply_round(x0, x1, 13u);
  threefry_detail::apply_round(x0, x1, 15u);
  threefry_detail::apply_round(x0, x1, 26u);
  threefry_detail::apply_round(x0, x1, 6u);
  x0 += ks1;
  x1 += ks2 + 1u;

  // Rounds 5..8
  threefry_detail::apply_round(x0, x1, 17u);
  threefry_detail::apply_round(x0, x1, 29u);
  threefry_detail::apply_round(x0, x1, 16u);
  threefry_detail::apply_round(x0, x1, 24u);
  x0 += ks2;
  x1 += ks0 + 2u;

  // Rounds 9..12
  threefry_detail::apply_round(x0, x1, 13u);
  threefry_detail::apply_round(x0, x1, 15u);
  threefry_detail::apply_round(x0, x1, 26u);
  threefry_detail::apply_round(x0, x1, 6u);
  x0 += ks0;
  x1 += ks1 + 3u;

  // Rounds 13..16
  threefry_detail::apply_round(x0, x1, 17u);
  threefry_detail::apply_round(x0, x1, 29u);
  threefry_detail::apply_round(x0, x1, 16u);
  threefry_detail::apply_round(x0, x1, 24u);
  x0 += ks1;
  x1 += ks2 + 4u;

  // Rounds 17..20
  threefry_detail::apply_round(x0, x1, 13u);
  threefry_detail::apply_round(x0, x1, 15u);
  threefry_detail::apply_round(x0, x1, 26u);
  threefry_detail::apply_round(x0, x1, 6u);
  x0 += ks2;
  x1 += ks0 + 5u;

  return {x0, x1};
}

// Matches `jax.random.fold_in(key, data)` (casts data to uint32).
constexpr ThreefryKey fold_in(ThreefryKey key, uint32_t data) noexcept {
  const auto [r0, r1] = threefry2x32(key, 0u, data);
  return ThreefryKey{r0, r1};
}

// Matches `jax.random.split(key, n)[index]` under partitionable Threefry.
constexpr ThreefryKey split_at(ThreefryKey key, uint64_t index) noexcept {
  const uint32_t hi = static_cast<uint32_t>(index >> 32u);
  const uint32_t lo = static_cast<uint32_t>(index & 0xFFFFFFFFu);
  const auto [r0, r1] = threefry2x32(key, hi, lo);
  return ThreefryKey{r0, r1};
}

// Matches `jax.random.bits(key, (n,), dtype=jnp.uint32)[index]`.
constexpr uint32_t random_bits32(ThreefryKey key, uint64_t index) noexcept {
  const uint32_t hi = static_cast<uint32_t>(index >> 32u);
  const uint32_t lo = static_cast<uint32_t>(index & 0xFFFFFFFFu);
  const auto [b0, b1] = threefry2x32(key, hi, lo);
  return b0 ^ b1;
}

// Matches `jax.random.bits(key, (n,), dtype=jnp.uint64)[index]`.
constexpr uint64_t random_bits64(ThreefryKey key, uint64_t index) noexcept {
  const uint32_t hi = static_cast<uint32_t>(index >> 32u);
  const uint32_t lo = static_cast<uint32_t>(index & 0xFFFFFFFFu);
  const auto [b0, b1] = threefry2x32(key, hi, lo);
  return (static_cast<uint64_t>(b0) << 32u) | static_cast<uint64_t>(b1);
}

// Uniform float32 in [0, 1), bit-identical to `jax.random.uniform(..., dtype=jnp.float32)`.
inline float uniform_f32(ThreefryKey key, uint64_t index) noexcept {
  const uint32_t bits = random_bits32(key, index);
  const uint32_t float_bits = (bits >> 9u) | 0x3F800000u;
  return std::bit_cast<float>(float_bits) - 1.0f;
}

// Uniform float64 in [0, 1), bit-identical to `jax.random.uniform(..., dtype=jnp.float64)`.
inline double uniform_f64(ThreefryKey key, uint64_t index) noexcept {
  const uint64_t bits = random_bits64(key, index);
  const uint64_t float_bits = (bits >> 12u) | 0x3FF0000000000000ULL;
  return std::bit_cast<double>(float_bits) - 1.0;
}

// Uniform int32 in [minval, maxval), matching `jax.random.randint(..., dtype=jnp.int32)`.
// Returns minval when maxval <= minval.
constexpr int32_t randint_i32(ThreefryKey key, uint64_t index, int32_t minval,
                              int32_t maxval) noexcept {
  if (maxval <= minval) return minval;
  const ThreefryKey k1 = split_at(key, 0u);
  const ThreefryKey k2 = split_at(key, 1u);
  const uint32_t higher = random_bits32(k1, index);
  const uint32_t lower = random_bits32(k2, index);
  const uint32_t span = static_cast<uint32_t>(maxval) - static_cast<uint32_t>(minval);
  uint32_t multiplier = (uint32_t{1} << 16u) % span;
  multiplier = static_cast<uint32_t>(multiplier * multiplier) % span;
  const uint32_t offset =
      static_cast<uint32_t>((higher % span) * multiplier + (lower % span)) % span;
  return static_cast<int32_t>(static_cast<uint32_t>(minval) + offset);
}

// Uniform int64 in [minval, maxval), matching `jax.random.randint(..., dtype=jnp.int64)`.
// Returns minval when maxval <= minval.
constexpr int64_t randint(ThreefryKey key, uint64_t index, int64_t minval,
                          int64_t maxval) noexcept {
  if (maxval <= minval) return minval;
  const ThreefryKey k1 = split_at(key, 0u);
  const ThreefryKey k2 = split_at(key, 1u);
  const uint64_t higher = random_bits64(k1, index);
  const uint64_t lower = random_bits64(k2, index);
  const uint64_t span = static_cast<uint64_t>(maxval) - static_cast<uint64_t>(minval);
  uint64_t multiplier = (uint64_t{1} << 32u) % span;
  multiplier = static_cast<uint64_t>(multiplier * multiplier) % span;
  const uint64_t offset =
      static_cast<uint64_t>((higher % span) * multiplier + (lower % span)) % span;
  return static_cast<int64_t>(static_cast<uint64_t>(minval) + offset);
}

}  // namespace phx::compute
