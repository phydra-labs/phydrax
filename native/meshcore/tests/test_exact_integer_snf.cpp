// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#include <cstdint>
#include <cstring>
#include <vector>

#include "check.hpp"
#include "phx_algebraic_cert.h"
#include "wide_integer.hpp"

namespace {

template <std::size_t N>
std::vector<uint8_t> pack_int64s(const std::vector<int64_t>& vals) {
  std::vector<uint8_t> out(vals.size() * 8 * N, 0);
  for (std::size_t i = 0; i < vals.size(); ++i) {
    const auto w = phx::mc::WideInt<N>::from_int64(vals[i]);
    w.store(out.data() + i * 8 * N);
  }
  return out;
}

template <std::size_t N>
int64_t unpack_int64(const uint8_t* ptr) {
  const auto w = phx::mc::WideInt<N>::load(ptr);
  return static_cast<int64_t>(w.limb[0]);
}

void test_snf_basic_and_replay() {
  // A = [[0, -6, 0], [4, 0, 0]] -> D = [[2, 0, 0], [0, 12, 0]], rank = 2.
  const std::vector<int64_t> a_vals = {0, -6, 0, 4, 0, 0};
  const auto a_bytes = pack_int64s<4>(a_vals);
  const int64_t rows = 2;
  const int64_t cols = 3;
  const std::size_t wb = 32;

  std::vector<uint8_t> diag(rows * cols * wb, 0);
  std::vector<uint8_t> left(rows * rows * wb, 0);
  std::vector<uint8_t> right(cols * cols * wb, 0);
  std::vector<uint8_t> left_inv(rows * rows * wb, 0);
  std::vector<uint8_t> right_inv(cols * cols * wb, 0);
  int64_t rank = -1;
  int64_t trace_count = 0;
  std::vector<int32_t> trace_meta(64 * 3, 0);
  std::vector<uint8_t> trace_factors(64 * wb, 0);
  phx_mc_snf_work_limits limits{256, 1000, 16, 0, 0, 0, 0};
  phx_mc_snf_work_stats stats{};

  const int32_t st = phx_mc_exact_integer_snf(
      rows, cols, 4, a_bytes.data(), 1, 1, 1, -1, nullptr, nullptr, &limits, diag.data(),
      left.data(), right.data(), left_inv.data(), right_inv.data(), &rank, 64, &trace_count,
      trace_meta.data(), trace_factors.data(), &stats);
  PHX_CHECK(st == PHX_MC_OK);
  PHX_CHECK(rank == 2);
  PHX_CHECK(stats.limit_hit == PHX_MC_SNF_LIMIT_NONE);
  PHX_CHECK(unpack_int64<4>(diag.data() + 0 * wb) == 2);
  PHX_CHECK(unpack_int64<4>(diag.data() + 4 * wb) == 12);
  PHX_CHECK(trace_count > 0);

  // Verify U * A * V == D via phx_mc_exact_integer_matmul.
  std::vector<uint8_t> ua(rows * cols * wb, 0);
  std::vector<uint8_t> uav(rows * cols * wb, 0);
  PHX_CHECK(phx_mc_exact_integer_matmul(rows, rows, cols, 4, left.data(), a_bytes.data(), nullptr,
                                        ua.data(), nullptr) == PHX_MC_OK);
  PHX_CHECK(phx_mc_exact_integer_matmul(rows, cols, cols, 4, ua.data(), right.data(), nullptr,
                                        uav.data(), nullptr) == PHX_MC_OK);
  PHX_CHECK(uav == diag);

  // Verify U * U^-1 == I and V * V^-1 == I.
  std::vector<uint8_t> ll(rows * rows * wb, 0);
  std::vector<uint8_t> rr(cols * cols * wb, 0);
  PHX_CHECK(phx_mc_exact_integer_matmul(rows, rows, rows, 4, left.data(), left_inv.data(), nullptr,
                                        ll.data(), nullptr) == PHX_MC_OK);
  PHX_CHECK(phx_mc_exact_integer_matmul(cols, cols, cols, 4, right.data(), right_inv.data(),
                                        nullptr, rr.data(), nullptr) == PHX_MC_OK);
  for (int64_t i = 0; i < rows; ++i) {
    for (int64_t j = 0; j < rows; ++j) {
      PHX_CHECK(unpack_int64<4>(ll.data() + (i * rows + j) * wb) == (i == j ? 1 : 0));
    }
  }
  for (int64_t i = 0; i < cols; ++i) {
    for (int64_t j = 0; j < cols; ++j) {
      PHX_CHECK(unpack_int64<4>(rr.data() + (i * cols + j) * wb) == (i == j ? 1 : 0));
    }
  }

  // Replay recorded trace and check identical outputs.
  std::vector<uint8_t> diag2(rows * cols * wb, 0);
  std::vector<uint8_t> left2(rows * rows * wb, 0);
  std::vector<uint8_t> right2(cols * cols * wb, 0);
  std::vector<uint8_t> left_inv2(rows * rows * wb, 0);
  std::vector<uint8_t> right_inv2(cols * cols * wb, 0);
  int64_t rank2 = -1;
  phx_mc_snf_work_stats stats2{};
  const int32_t st2 = phx_mc_exact_integer_snf(
      rows, cols, 4, a_bytes.data(), 1, 1, 0, trace_count, trace_meta.data(), trace_factors.data(),
      &limits, diag2.data(), left2.data(), right2.data(), left_inv2.data(), right_inv2.data(),
      &rank2, 0, nullptr, nullptr, nullptr, &stats2);
  PHX_CHECK(st2 == PHX_MC_OK);
  PHX_CHECK(rank2 == rank);
  PHX_CHECK(diag2 == diag && left2 == left && right2 == right);
  PHX_CHECK(left_inv2 == left_inv && right_inv2 == right_inv);

  // Replay recorded trace with record_trace=1 must charge retain_trace only once.
  {
    int64_t tcount_replay = 0;
    std::vector<int32_t> tmeta_replay(64 * 3, 0);
    std::vector<uint8_t> tfac_replay(64 * wb, 0);
    phx_mc_snf_work_stats stats_rec{};
    const int32_t st_rec = phx_mc_exact_integer_snf(
        rows, cols, 4, a_bytes.data(), 1, 1, 1, trace_count, trace_meta.data(),
        trace_factors.data(), &limits, diag2.data(), left2.data(), right2.data(), left_inv2.data(),
        right_inv2.data(), &rank2, 64, &tcount_replay, tmeta_replay.data(), tfac_replay.data(),
        &stats_rec);
    PHX_CHECK(st_rec == PHX_MC_OK);
    PHX_CHECK(tcount_replay == trace_count);
    PHX_CHECK(stats_rec.trace_entries == 4 * trace_count);
    PHX_CHECK(stats_rec.trace_entries == stats2.trace_entries);
  }

  // Negative work_limits must be rejected with PHX_MC_INVALID_ARGUMENT.
  {
    phx_mc_snf_work_limits bad_limits{-1, 1000, 16, 0, 0, 0, 0};
    PHX_CHECK(phx_mc_exact_integer_snf(rows, cols, 4, a_bytes.data(), 0, 0, 0, -1, nullptr, nullptr,
                                       &bad_limits, diag2.data(), left2.data(), right2.data(),
                                       nullptr, nullptr, &rank2, 0, nullptr, nullptr, nullptr,
                                       nullptr) == PHX_MC_INVALID_ARGUMENT);
    PHX_CHECK(phx_mc_exact_integer_matmul(rows, rows, cols, 4, left.data(), a_bytes.data(),
                                          &bad_limits, ua.data(),
                                          nullptr) == PHX_MC_INVALID_ARGUMENT);
  }

  // Empty replay on non-Smith input must fail with PHX_MC_INVALID_INPUT.
  const int32_t st_bad = phx_mc_exact_integer_snf(
      rows, cols, 4, a_bytes.data(), 0, 0, 0, 0, nullptr, nullptr, nullptr, diag2.data(),
      left2.data(), right2.data(), nullptr, nullptr, &rank2, 0, nullptr, nullptr, nullptr, nullptr);
  PHX_CHECK(st_bad == PHX_MC_INVALID_INPUT);
}

void test_snf_work_limits_and_overflow() {
  // Work limit hit: max_operations = 5.
  {
    const auto a_bytes = pack_int64s<4>({2, 4, 6, 8});
    std::vector<uint8_t> diag(4 * 32), l(4 * 32), r(4 * 32);
    int64_t rank = 0;
    phx_mc_snf_work_limits limits{1000, 5, 64, 0, 0, 0, 0};
    phx_mc_snf_work_stats stats{};
    const int32_t st = phx_mc_exact_integer_snf(
        2, 2, 4, a_bytes.data(), 0, 0, 0, -1, nullptr, nullptr, &limits, diag.data(), l.data(),
        r.data(), nullptr, nullptr, &rank, 0, nullptr, nullptr, nullptr, &stats);
    PHX_CHECK(st == PHX_MC_CAPACITY_EXCEEDED);
    PHX_CHECK(stats.limit_hit == PHX_MC_SNF_LIMIT_OPERATIONS);
  }
  // Checked limb overflow on matmul: 2^200 * 2^200 overflows Int256 (limbs=4), fits in limbs=8!
  {
    phx::mc::WideInt<4> big4 = phx::mc::WideInt<4>::from_uint64(1);
    PHX_CHECK(phx::mc::checked_shift_left(big4, 200, big4));
    std::vector<uint8_t> b4(32), out4(32);
    big4.store(b4.data());
    PHX_CHECK(phx_mc_exact_integer_matmul(1, 1, 1, 4, b4.data(), b4.data(), nullptr, out4.data(),
                                          nullptr) == PHX_MC_RANGE_ERROR);

    phx::mc::WideInt<8> big8 = phx::mc::WideInt<8>::from_uint64(1);
    PHX_CHECK(phx::mc::checked_shift_left(big8, 200, big8));
    std::vector<uint8_t> b8(64), out8(64);
    big8.store(b8.data());
    PHX_CHECK(phx_mc_exact_integer_matmul(1, 1, 1, 8, b8.data(), b8.data(), nullptr, out8.data(),
                                          nullptr) == PHX_MC_OK);
    phx::mc::WideInt<8> expected = phx::mc::WideInt<8>::from_uint64(1);
    PHX_CHECK(phx::mc::checked_shift_left(expected, 400, expected));
    PHX_CHECK(phx::mc::compare(phx::mc::WideInt<8>::load(out8.data()), expected) == 0);
  }
}

void test_snf_negative_mixed_offender() {
  // Matrix requiring divisibility offender fixup and mixed-sign floor division.
  const std::vector<int64_t> a_vals = {
      2,  4,  4,   //
      -6, 6,  12,  //
      10, -4, -16,
  };
  const auto a_bytes = pack_int64s<4>(a_vals);
  std::vector<uint8_t> diag(9 * 32), l(9 * 32), r(9 * 32);
  int64_t rank = -1;
  int64_t tcount = 0;
  std::vector<int32_t> tmeta(256 * 3);
  std::vector<uint8_t> tfac(256 * 32);
  const int32_t st = phx_mc_exact_integer_snf(
      3, 3, 4, a_bytes.data(), 0, 0, 1, -1, nullptr, nullptr, nullptr, diag.data(), l.data(),
      r.data(), nullptr, nullptr, &rank, 256, &tcount, tmeta.data(), tfac.data(), nullptr);
  PHX_CHECK(st == PHX_MC_OK);
  PHX_CHECK(rank == 3);
  PHX_CHECK(unpack_int64<4>(diag.data() + 0 * 32) == 2);
  PHX_CHECK(unpack_int64<4>(diag.data() + 4 * 32) == 6);
  PHX_CHECK(unpack_int64<4>(diag.data() + 8 * 32) == 12);
}

}  // namespace

int main() {
  test_snf_basic_and_replay();
  test_snf_work_limits_and_overflow();
  test_snf_negative_mixed_offender();
  return 0;
}
