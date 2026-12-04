//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Unit tests for Castagnoli CRC-32C and ASTM E2807 E57 page verification.
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "check.hpp"
#include "phx_geom_base.h"

namespace {

// Independent bit-by-bit reference implementation of reflected Castagnoli CRC-32C.
uint32_t crc32c_bit_ref(const uint8_t* data, std::size_t length, uint32_t init_crc) {
  constexpr uint32_t kPoly = 0x82F63B78u;
  uint32_t crc = init_crc ^ 0xFFFFFFFFu;
  for (std::size_t i = 0; i < length; ++i) {
    crc ^= data[i];
    for (int bit = 0; bit < 8; ++bit) {
      crc = (crc >> 1) ^ ((crc & 1u) != 0u ? kPoly : 0u);
    }
  }
  return crc ^ 0xFFFFFFFFu;
}

void test_rfc3720_vectors() {
  // Standard check value: "123456789" -> 0xE3069283.
  const uint8_t digits[9] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
  uint32_t crc = 0;
  PHX_CHECK(phx_mc_crc32c(digits, 9, 0, &crc) == PHX_MC_OK);
  PHX_CHECK(crc == 0xE3069283u);

  // Empty buffer preserves init_crc.
  PHX_CHECK(phx_mc_crc32c(nullptr, 0, 0, &crc) == PHX_MC_OK);
  PHX_CHECK(crc == 0u);
  PHX_CHECK(phx_mc_crc32c(nullptr, 0, 0x12345678u, &crc) == PHX_MC_OK);
  PHX_CHECK(crc == 0x12345678u);

  // RFC 3720 Section B.4 test vectors (32 bytes each):
  // 1) 32 bytes of zeros -> 0x8A9136AA
  std::array<uint8_t, 32> zeros{};
  PHX_CHECK(phx_mc_crc32c(zeros.data(), 32, 0, &crc) == PHX_MC_OK);
  PHX_CHECK(crc == 0x8A9136AAu);

  // 2) 32 bytes of 0xFF -> 0x62A8AB43
  std::array<uint8_t, 32> ones{};
  ones.fill(0xFFu);
  PHX_CHECK(phx_mc_crc32c(ones.data(), 32, 0, &crc) == PHX_MC_OK);
  PHX_CHECK(crc == 0x62A8AB43u);

  // 3) 32 bytes 0x00..0x1F -> 0x46DD794E
  std::array<uint8_t, 32> asc{};
  for (std::size_t i = 0; i < 32; ++i)
    asc[i] = static_cast<uint8_t>(i);
  PHX_CHECK(phx_mc_crc32c(asc.data(), 32, 0, &crc) == PHX_MC_OK);
  PHX_CHECK(crc == 0x46DD794Eu);

  // 4) 32 bytes 0x1F..0x00 -> 0x113FDB5C
  std::array<uint8_t, 32> desc{};
  for (std::size_t i = 0; i < 32; ++i)
    desc[i] = static_cast<uint8_t>(31u - i);
  PHX_CHECK(phx_mc_crc32c(desc.data(), 32, 0, &crc) == PHX_MC_OK);
  PHX_CHECK(crc == 0x113FDB5Cu);
}

void test_streaming_and_lengths() {
  std::vector<uint8_t> buf(1033);
  for (std::size_t i = 0; i < buf.size(); ++i) {
    buf[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
  }
  for (std::size_t len : {std::size_t{0}, std::size_t{1}, std::size_t{7}, std::size_t{8},
                          std::size_t{9}, std::size_t{15}, std::size_t{16}, std::size_t{63},
                          std::size_t{64}, std::size_t{65}, std::size_t{1024}, std::size_t{1033}}) {
    uint32_t actual = 0;
    PHX_CHECK(phx_mc_crc32c(buf.data(), static_cast<int64_t>(len), 0, &actual) == PHX_MC_OK);
    PHX_CHECK(actual == crc32c_bit_ref(buf.data(), len, 0));

    // Streaming in 2 and 3 chunks at unaligned offsets must produce identical bits.
    if (len >= 3) {
      const std::size_t s1 = len / 3;
      const std::size_t s2 = (2 * len) / 3;
      uint32_t c = 0;
      PHX_CHECK(phx_mc_crc32c(buf.data(), static_cast<int64_t>(s1), 0, &c) == PHX_MC_OK);
      PHX_CHECK(phx_mc_crc32c(buf.data() + s1, static_cast<int64_t>(s2 - s1), c, &c) == PHX_MC_OK);
      PHX_CHECK(phx_mc_crc32c(buf.data() + s2, static_cast<int64_t>(len - s2), c, &c) == PHX_MC_OK);
      PHX_CHECK(c == actual);
    }
  }

  // Invalid argument refusals.
  uint32_t out = 0;
  PHX_CHECK(phx_mc_crc32c(buf.data(), -1, 0, &out) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(phx_mc_crc32c(nullptr, 4, 0, &out) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(phx_mc_crc32c(buf.data(), 4, 0, nullptr) == PHX_MC_INVALID_ARGUMENT);
}

void test_e57_verify_pages() {
  constexpr int64_t kPageSize = 1024;
  constexpr int64_t kPages = 7;
  std::vector<uint8_t> file(static_cast<std::size_t>(kPageSize * kPages));
  for (int64_t p = 0; p < kPages; ++p) {
    uint8_t* page = file.data() + static_cast<std::size_t>(p * kPageSize);
    for (int64_t j = 0; j < kPageSize - 4; ++j) {
      page[j] = static_cast<uint8_t>((p * 37 + j * 13 + 5) & 0xFF);
    }
    const uint32_t crc = crc32c_bit_ref(page, static_cast<std::size_t>(kPageSize - 4), 0);
    // Big-endian CRC-32C trailer per ASTM E2807.
    page[kPageSize - 4] = static_cast<uint8_t>((crc >> 24) & 0xFFu);
    page[kPageSize - 3] = static_cast<uint8_t>((crc >> 16) & 0xFFu);
    page[kPageSize - 2] = static_cast<uint8_t>((crc >> 8) & 0xFFu);
    page[kPageSize - 1] = static_cast<uint8_t>(crc & 0xFFu);
  }

  int64_t bad_page = 99;
  PHX_CHECK(phx_mc_e57_verify_pages(file.data(), static_cast<int64_t>(file.size()), kPageSize,
                                    &bad_page) == PHX_MC_OK);
  PHX_CHECK(bad_page == -1);

  // Empty 0-byte buffer passes cleanly.
  PHX_CHECK(phx_mc_e57_verify_pages(nullptr, 0, kPageSize, &bad_page) == PHX_MC_OK);
  PHX_CHECK(bad_page == -1);

  // Flip a single payload bit in page 4 -> detects page 4.
  file[static_cast<std::size_t>(4 * kPageSize + 511)] ^= 0x04u;
  PHX_CHECK(phx_mc_e57_verify_pages(file.data(), static_cast<int64_t>(file.size()), kPageSize,
                                    &bad_page) == PHX_MC_OK);
  PHX_CHECK(bad_page == 4);

  // Flip a bit in page 0 as well -> reports earliest bad page (0).
  file[static_cast<std::size_t>(kPageSize - 1)] ^= 0x01u;
  PHX_CHECK(phx_mc_e57_verify_pages(file.data(), static_cast<int64_t>(file.size()), kPageSize,
                                    &bad_page) == PHX_MC_OK);
  PHX_CHECK(bad_page == 0);

  // Invalid argument refusals.
  PHX_CHECK(phx_mc_e57_verify_pages(file.data(), static_cast<int64_t>(file.size()) - 1, kPageSize,
                                    &bad_page) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(phx_mc_e57_verify_pages(file.data(), 4, 4, &bad_page) == PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(phx_mc_e57_verify_pages(nullptr, kPageSize, kPageSize, &bad_page) ==
            PHX_MC_INVALID_ARGUMENT);
  PHX_CHECK(phx_mc_e57_verify_pages(file.data(), kPageSize, kPageSize, nullptr) ==
            PHX_MC_INVALID_ARGUMENT);
}

}  // namespace

int main() {
  test_rfc3720_vectors();
  test_streaming_and_lengths();
  test_e57_verify_pages();
  return phx::mc::test::finish("test_crc32c");
}
