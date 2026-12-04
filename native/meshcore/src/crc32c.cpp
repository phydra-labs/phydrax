//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Reflected Castagnoli CRC-32C (polynomial 0x82F63B78) and ASTM E2807 E57
// page verification. Uses hardware CRC32C instructions on ARMv8 and x86-64
// SSE4.2 when enabled at compile time, with a portable constexpr slicing-by-8
// fallback.
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#include "capi_guard.hpp"
#include "phx_geom_base.h"

#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#elif defined(__SSE4_2__) && (defined(__x86_64__) || defined(_M_X64))
#include <nmmintrin.h>
#endif

namespace {

static_assert(std::endian::native == std::endian::little,
              "CRC-32C fast paths require little-endian byte order");

#if !defined(__ARM_FEATURE_CRC32) && \
    !(defined(__SSE4_2__) && (defined(__x86_64__) || defined(_M_X64)))

constexpr uint32_t kCastagnoliPoly = 0x82F63B78u;

constexpr std::array<std::array<uint32_t, 256>, 8> make_slicing_tables() noexcept {
  std::array<std::array<uint32_t, 256>, 8> tables{};
  for (uint32_t i = 0; i < 256u; ++i) {
    uint32_t crc = i;
    for (int bit = 0; bit < 8; ++bit) {
      crc = (crc >> 1) ^ ((crc & 1u) != 0u ? kCastagnoliPoly : 0u);
    }
    tables[0][i] = crc;
  }
  for (std::size_t slice = 1; slice < 8; ++slice) {
    for (std::size_t i = 0; i < 256; ++i) {
      const uint32_t prev = tables[slice - 1][i];
      tables[slice][i] = (prev >> 8) ^ tables[0][prev & 0xFFu];
    }
  }
  return tables;
}

constexpr auto kCrc32cTables = make_slicing_tables();

#endif

uint32_t crc32c_update(uint32_t crc, const uint8_t* data, std::size_t length) noexcept {
  std::size_t pos = 0;
#if defined(__ARM_FEATURE_CRC32)
  while (pos + 8 <= length) {
    uint64_t word = 0;
    std::memcpy(&word, data + pos, sizeof(word));
    crc = __crc32cd(crc, word);
    pos += 8;
  }
  while (pos < length) {
    crc = __crc32cb(crc, data[pos]);
    ++pos;
  }
#elif defined(__SSE4_2__) && (defined(__x86_64__) || defined(_M_X64))
  while (pos + 8 <= length) {
    uint64_t word = 0;
    std::memcpy(&word, data + pos, sizeof(word));
    crc = static_cast<uint32_t>(_mm_crc32_u64(static_cast<uint64_t>(crc), word));
    pos += 8;
  }
  while (pos < length) {
    crc = _mm_crc32_u8(crc, data[pos]);
    ++pos;
  }
#else
  while (pos + 8 <= length) {
    uint64_t word = 0;
    std::memcpy(&word, data + pos, sizeof(word));
    const uint32_t lo = static_cast<uint32_t>(word) ^ crc;
    const uint32_t hi = static_cast<uint32_t>(word >> 32);
    crc = kCrc32cTables[7][lo & 0xFFu] ^ kCrc32cTables[6][(lo >> 8) & 0xFFu] ^
          kCrc32cTables[5][(lo >> 16) & 0xFFu] ^ kCrc32cTables[4][(lo >> 24) & 0xFFu] ^
          kCrc32cTables[3][hi & 0xFFu] ^ kCrc32cTables[2][(hi >> 8) & 0xFFu] ^
          kCrc32cTables[1][(hi >> 16) & 0xFFu] ^ kCrc32cTables[0][(hi >> 24) & 0xFFu];
    pos += 8;
  }
  while (pos < length) {
    crc = kCrc32cTables[0][(crc ^ data[pos]) & 0xFFu] ^ (crc >> 8);
    ++pos;
  }
#endif
  return crc;
}

}  // namespace

extern "C" {

int32_t phx_mc_crc32c(const uint8_t* data, int64_t length, uint32_t init_crc, uint32_t* out_crc) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_crc == nullptr || length < 0 || !phx::mc::addressable(length, 1, sizeof(uint8_t)) ||
        (length > 0 && data == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const uint32_t state =
        crc32c_update(init_crc ^ 0xFFFFFFFFu, data, static_cast<std::size_t>(length));
    *out_crc = state ^ 0xFFFFFFFFu;
    return PHX_MC_OK;
  });
}

int32_t phx_mc_e57_verify_pages(const uint8_t* data, int64_t length, int64_t page_size,
                                int64_t* out_bad_page) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_bad_page == nullptr || length < 0 || page_size <= 4 ||
        !phx::mc::addressable(length, 1, sizeof(uint8_t)) || (length % page_size) != 0 ||
        (length > 0 && data == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const int64_t page_count = length / page_size;
    const std::size_t payload_len = static_cast<std::size_t>(page_size - 4);
    for (int64_t page = 0; page < page_count; ++page) {
      const uint8_t* page_ptr =
          data + static_cast<std::size_t>(page) * static_cast<std::size_t>(page_size);
      const uint32_t actual = crc32c_update(0xFFFFFFFFu, page_ptr, payload_len) ^ 0xFFFFFFFFu;
      const uint8_t* trailer = page_ptr + payload_len;
      const uint32_t expected =
          (static_cast<uint32_t>(trailer[0]) << 24) | (static_cast<uint32_t>(trailer[1]) << 16) |
          (static_cast<uint32_t>(trailer[2]) << 8) | static_cast<uint32_t>(trailer[3]);
      if (actual != expected) {
        *out_bad_page = page;
        return PHX_MC_OK;
      }
    }
    *out_bad_page = -1;
    return PHX_MC_OK;
  });
}

}  // extern "C"
