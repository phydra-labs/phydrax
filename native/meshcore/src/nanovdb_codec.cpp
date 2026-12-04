// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Native NanoVDB (.nvdb) 5-4-3 sparse voxel binary tree packer, header decoder,
// voxel sampler, 32-byte alignment, and exact IEEE-802.3 CRC32 (none/partial/full).

#include "mesh_io_codecs.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "flat_hash.hpp"
#include "floating_point_mode.hpp"

namespace phx::mc::mesh_io {

namespace {

constexpr uint64_t kNanoVdbMagic = 0x304244566F6E614EULL;
constexpr uint32_t kNanoVdbVersionMajor = 32U;
constexpr uint32_t kNanoVdbVersionMinor = 6U;
constexpr uint32_t kNanoVdbVersionPatch = 0U;
constexpr uint32_t kNanoVdbVersion =
    (kNanoVdbVersionMajor << 21) | (kNanoVdbVersionMinor << 10) | kNanoVdbVersionPatch;
constexpr uint16_t kNanoVdbCodecNone = 0U;
constexpr uint64_t kNanoVdbAlignment = 32ULL;
constexpr uint64_t kFileHeaderSize = 16ULL;
constexpr uint64_t kFileMetadataSize = 176ULL;
constexpr uint64_t kGridDataSize = 672ULL;
constexpr uint64_t kTreeDataSize = 64ULL;
constexpr uint32_t kDefaultGridFlags = (1U << 1) | (1U << 2) | (1U << 3) | (1U << 4) | (1U << 5);

constexpr int32_t kLeafDim = 8;
constexpr int32_t kLowerDim = 16;
constexpr int32_t kUpperDim = 32;
constexpr uint64_t kLeafTotal = 512ULL;
constexpr uint64_t kLowerTotal = 4096ULL;
constexpr uint64_t kUpperTotal = 32768ULL;

inline uint64_t align32(uint64_t sz) noexcept {
  return (sz + (kNanoVdbAlignment - 1ULL)) & ~(kNanoVdbAlignment - 1ULL);
}

inline uint64_t fnv1a_64(const char* data, int64_t length) noexcept {
  uint64_t h = 14695981039346656037ULL;
  for (int64_t i = 0; i < length; ++i) {
    h ^= static_cast<uint8_t>(data[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

// Standard IEEE-802.3 CRC32 (matches zlib.crc32 bit-for-bit).
inline uint32_t ieee_crc32(const uint8_t* data, std::size_t length) noexcept {
  static const std::array<uint32_t, 256> kTable = []() {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256U; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) {
        c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
      }
      t[i] = c;
    }
    return t;
  }();
  uint32_t crc = 0xFFFFFFFFU;
  for (std::size_t i = 0; i < length; ++i) {
    crc = kTable[(crc ^ data[i]) & 0xFFU] ^ (crc >> 8);
  }
  return crc ^ 0xFFFFFFFFU;
}

inline int32_t align_coord_down(int32_t v, uint32_t mask_low_bits) noexcept {
  return static_cast<int32_t>(static_cast<uint32_t>(v) & ~mask_low_bits);
}

inline uint64_t coord_to_root_key(int32_t x, int32_t y, int32_t z) noexcept {
  constexpr uint64_t kMask21 = (1ULL << 21) - 1ULL;
  const uint64_t kx = static_cast<uint64_t>(x >> 12) & kMask21;
  const uint64_t ky = static_cast<uint64_t>(y >> 12) & kMask21;
  const uint64_t kz = static_cast<uint64_t>(z >> 12) & kMask21;
  return (kx << 42) | (ky << 21) | kz;
}

struct ValueLayout {
  uint64_t scalar_bytes = 0;
  uint64_t channels = 0;
  uint64_t root_hdr_bytes = 0;
  uint64_t internal_stats_bytes = 0;
  uint64_t leaf_stats_bytes = 0;
  uint64_t tile_stride = 0;
  uint64_t upper_node_size = 0;
  uint64_t lower_node_size = 0;
  uint64_t leaf_node_size = 0;
};

bool get_value_layout(uint32_t grid_type, ValueLayout& out) noexcept {
  switch (grid_type) {
    case PHX_MC_NANOVDB_FLOAT32:
      out.scalar_bytes = 4;
      out.channels = 1;
      out.root_hdr_bytes = 64;
      out.internal_stats_bytes = 32;
      out.leaf_stats_bytes = 16;
      out.tile_stride = 8;
      break;
    case PHX_MC_NANOVDB_FLOAT64:
      out.scalar_bytes = 8;
      out.channels = 1;
      out.root_hdr_bytes = 96;
      out.internal_stats_bytes = 32;
      out.leaf_stats_bytes = 48;
      out.tile_stride = 8;
      break;
    case PHX_MC_NANOVDB_VEC3F:
      out.scalar_bytes = 4;
      out.channels = 3;
      out.root_hdr_bytes = 96;
      out.internal_stats_bytes = 32;
      out.leaf_stats_bytes = 48;
      out.tile_stride = 16;
      break;
    default:
      return false;
  }
  out.upper_node_size = align32(32ULL + 2ULL * (kUpperTotal / 8ULL) + out.internal_stats_bytes +
                                kUpperTotal * out.tile_stride);
  out.lower_node_size = align32(32ULL + 2ULL * (kLowerTotal / 8ULL) + out.internal_stats_bytes +
                                kLowerTotal * out.tile_stride);
  out.leaf_node_size = align32(16ULL + (kLeafTotal / 8ULL) + out.leaf_stats_bytes +
                               kLeafTotal * out.scalar_bytes * out.channels);
  return true;
}

bool valid_grid_class(uint32_t grid_class) noexcept {
  return grid_class == 0U || grid_class == 1U || grid_class == 2U || grid_class == 3U ||
         grid_class == 7U;
}

template <class T>
inline void write_le(uint8_t* dst, std::size_t& off, T value) noexcept {
  std::memcpy(dst + off, &value, sizeof(T));
  off += sizeof(T);
}

template <class T>
inline void write_le_at(uint8_t* dst, std::size_t off, T value) noexcept {
  std::memcpy(dst + off, &value, sizeof(T));
}

struct NodeStats {
  double s_min = 0.0;
  double s_max = 0.0;
  double v_min[3] = {0.0, 0.0, 0.0};
  double v_max[3] = {0.0, 0.0, 0.0};
  double avg = 0.0;
  double std_dev = 0.0;
  bool empty = true;
};

NodeStats compute_stats_for_indices(uint32_t grid_type, const void* values_raw,
                                    const std::vector<int64_t>& indices) {
  NodeStats st{};
  if (indices.empty()) return st;
  st.empty = false;
  const std::size_t n = indices.size();
  if (grid_type == PHX_MC_NANOVDB_FLOAT32) {
    const auto* vals = static_cast<const float*>(values_raw);
    double mn = static_cast<double>(vals[indices[0]]);
    double mx = mn;
    double sum = 0.0;
    for (const int64_t idx : indices) {
      const double v = static_cast<double>(vals[idx]);
      if (v < mn) mn = v;
      if (v > mx) mx = v;
      sum += v;
    }
    const double mean = sum / static_cast<double>(n);
    double sq = 0.0;
    for (const int64_t idx : indices) {
      const double d = static_cast<double>(vals[idx]) - mean;
      sq += d * d;
    }
    st.s_min = mn;
    st.s_max = mx;
    st.avg = mean;
    st.std_dev = std::sqrt(sq / static_cast<double>(n));
  } else if (grid_type == PHX_MC_NANOVDB_FLOAT64) {
    const auto* vals = static_cast<const double*>(values_raw);
    double mn = vals[indices[0]];
    double mx = mn;
    double sum = 0.0;
    for (const int64_t idx : indices) {
      const double v = vals[idx];
      if (v < mn) mn = v;
      if (v > mx) mx = v;
      sum += v;
    }
    const double mean = sum / static_cast<double>(n);
    double sq = 0.0;
    for (const int64_t idx : indices) {
      const double d = vals[idx] - mean;
      sq += d * d;
    }
    st.s_min = mn;
    st.s_max = mx;
    st.avg = mean;
    st.std_dev = std::sqrt(sq / static_cast<double>(n));
  } else {  // VEC3F
    const auto* vals = static_cast<const float*>(values_raw);
    for (int c = 0; c < 3; ++c) {
      st.v_min[c] = static_cast<double>(vals[indices[0] * 3 + c]);
      st.v_max[c] = st.v_min[c];
    }
    double sum_mag = 0.0;
    for (const int64_t idx : indices) {
      const double x = static_cast<double>(vals[idx * 3 + 0]);
      const double y = static_cast<double>(vals[idx * 3 + 1]);
      const double z = static_cast<double>(vals[idx * 3 + 2]);
      if (x < st.v_min[0]) st.v_min[0] = x;
      if (y < st.v_min[1]) st.v_min[1] = y;
      if (z < st.v_min[2]) st.v_min[2] = z;
      if (x > st.v_max[0]) st.v_max[0] = x;
      if (y > st.v_max[1]) st.v_max[1] = y;
      if (z > st.v_max[2]) st.v_max[2] = z;
      sum_mag += std::sqrt(x * x + y * y + z * z);
    }
    const double mean = sum_mag / static_cast<double>(n);
    double sq = 0.0;
    for (const int64_t idx : indices) {
      const double x = static_cast<double>(vals[idx * 3 + 0]);
      const double y = static_cast<double>(vals[idx * 3 + 1]);
      const double z = static_cast<double>(vals[idx * 3 + 2]);
      const double d = std::sqrt(x * x + y * y + z * z) - mean;
      sq += d * d;
    }
    st.avg = mean;
    st.std_dev = std::sqrt(sq / static_cast<double>(n));
  }
  return st;
}

void write_stats(uint8_t* dst, std::size_t off, uint32_t grid_type, const NodeStats& st) noexcept {
  if (st.empty) return;
  if (grid_type == PHX_MC_NANOVDB_FLOAT32) {
    write_le(dst, off, static_cast<float>(st.s_min));
    write_le(dst, off, static_cast<float>(st.s_max));
    write_le(dst, off, static_cast<float>(st.avg));
    write_le(dst, off, static_cast<float>(st.std_dev));
  } else if (grid_type == PHX_MC_NANOVDB_FLOAT64) {
    write_le(dst, off, st.s_min);
    write_le(dst, off, st.s_max);
    write_le(dst, off, st.avg);
    write_le(dst, off, st.std_dev);
  } else {
    write_le(dst, off, static_cast<float>(st.v_min[0]));
    write_le(dst, off, static_cast<float>(st.v_min[1]));
    write_le(dst, off, static_cast<float>(st.v_min[2]));
    write_le(dst, off, static_cast<float>(st.v_max[0]));
    write_le(dst, off, static_cast<float>(st.v_max[1]));
    write_le(dst, off, static_cast<float>(st.v_max[2]));
    write_le(dst, off, static_cast<float>(st.avg));
    write_le(dst, off, static_cast<float>(st.std_dev));
  }
}

void fill_internal_bg(uint8_t* table_ptr, uint64_t total, uint32_t grid_type,
                      const double background[3]) noexcept {
  if (grid_type == PHX_MC_NANOVDB_FLOAT32) {
    const float bg = static_cast<float>(background[0]);
    if (bg == 0.0f) return;
    for (uint64_t i = 0; i < total; ++i) {
      write_le_at(table_ptr, static_cast<std::size_t>(i * 8ULL), bg);
    }
  } else if (grid_type == PHX_MC_NANOVDB_FLOAT64) {
    const double bg = background[0];
    if (bg == 0.0) return;
    for (uint64_t i = 0; i < total; ++i) {
      write_le_at(table_ptr, static_cast<std::size_t>(i * 8ULL), bg);
    }
  } else {
    const float b0 = static_cast<float>(background[0]);
    const float b1 = static_cast<float>(background[1]);
    const float b2 = static_cast<float>(background[2]);
    if (b0 == 0.0f && b1 == 0.0f && b2 == 0.0f) return;
    for (uint64_t i = 0; i < total; ++i) {
      const std::size_t p = static_cast<std::size_t>(i * 16ULL);
      write_le_at(table_ptr, p + 0U, b0);
      write_le_at(table_ptr, p + 4U, b1);
      write_le_at(table_ptr, p + 8U, b2);
    }
  }
}

struct RawRootTile {
  char raw[32];
};
static_assert(sizeof(RawRootTile) == 32 && alignof(RawRootTile) == 1);

inline void read_grid_value(const char* ptr, uint32_t grid_type, double out_val[3]) noexcept {
  if (grid_type == PHX_MC_NANOVDB_FLOAT32) {
    out_val[0] = static_cast<double>(read_le<float>(ptr));
    out_val[1] = 0.0;
    out_val[2] = 0.0;
  } else if (grid_type == PHX_MC_NANOVDB_FLOAT64) {
    out_val[0] = read_le<double>(ptr);
    out_val[1] = 0.0;
    out_val[2] = 0.0;
  } else {
    out_val[0] = static_cast<double>(read_le<float>(ptr + 0U));
    out_val[1] = static_cast<double>(read_le<float>(ptr + 4U));
    out_val[2] = static_cast<double>(read_le<float>(ptr + 8U));
  }
}

bool require_buffer_range_u64(uint64_t offset, uint64_t length, uint64_t lower, uint64_t upper,
                              const char* label, std::string& err) {
  uint64_t end = 0;
  if (offset < lower || !checked_add_u64(offset, length, end) || end > upper) {
    err = std::string("Corrupt NanoVDB ") + label + " offset or size exceeds buffer bounds.";
    return false;
  }
  return true;
}

}  // namespace

int32_t nanovdb_encode(const char* name, int64_t name_length, uint32_t grid_type,
                       uint32_t grid_class, int32_t checksum_mode, const double voxel_size[3],
                       const double origin[3], const double background[3], int64_t voxel_count,
                       const int32_t* coords_i32, const void* values_raw, int64_t max_bytes,
                       std::string& out_bytes, std::string& out_err) {
  out_bytes.clear();
  out_err.clear();
  ValueLayout layout{};
  if (name == nullptr || name_length <= 0 || name_length > 255 ||
      !get_value_layout(grid_type, layout) || !valid_grid_class(grid_class) ||
      (checksum_mode < 0 || checksum_mode > 2) || voxel_size == nullptr || origin == nullptr ||
      background == nullptr || voxel_count < 0 || max_bytes <= 0 ||
      (voxel_count > 0 && (coords_i32 == nullptr || values_raw == nullptr))) {
    out_err = "Invalid NanoVDB encode arguments.";
    return PHX_MC_INVALID_ARGUMENT;
  }
  const GradualNearestScope fp_mode;
  if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;

  using Key3 = std::array<int32_t, 3>;

  // 1. Group active voxels into 8x8x8 Leaf nodes.
  FlatHashMap<Key3, std::size_t> leaf_map;
  std::vector<Key3> leaf_keys;
  std::vector<std::vector<int64_t>> leaf_voxel_indices;
  for (int64_t i = 0; i < voxel_count; ++i) {
    const int32_t x = coords_i32[i * 3 + 0];
    const int32_t y = coords_i32[i * 3 + 1];
    const int32_t z = coords_i32[i * 3 + 2];
    const Key3 lk{align_coord_down(x, 7U), align_coord_down(y, 7U), align_coord_down(z, 7U)};
    auto it = leaf_map.find(lk);
    if (it == leaf_map.end()) {
      const std::size_t idx = leaf_keys.size();
      leaf_map.emplace(lk, idx);
      leaf_keys.push_back(lk);
      leaf_voxel_indices.emplace_back(1U, i);
    } else {
      leaf_voxel_indices[it->second].push_back(i);
    }
  }

  // Sort leaves lexicographically by origin (x, y, z).
  std::vector<std::size_t> leaf_perm(leaf_keys.size());
  for (std::size_t i = 0; i < leaf_perm.size(); ++i)
    leaf_perm[i] = i;
  std::sort(leaf_perm.begin(), leaf_perm.end(),
            [&](std::size_t a, std::size_t b) { return leaf_keys[a] < leaf_keys[b]; });

  std::vector<Key3> sorted_leaf_keys(leaf_keys.size());
  std::vector<std::vector<int64_t>> sorted_leaf_voxels(leaf_keys.size());
  for (std::size_t i = 0; i < leaf_perm.size(); ++i) {
    sorted_leaf_keys[i] = leaf_keys[leaf_perm[i]];
    sorted_leaf_voxels[i] = std::move(leaf_voxel_indices[leaf_perm[i]]);
  }

  // Deduplicate voxels within each leaf (last-write-wins) while preserving input order of
  // surviving unique voxels so mVoxelCount and node statistics match the encoded values.
  std::vector<uint8_t> keep_voxel(static_cast<std::size_t>(voxel_count), uint8_t{0});
  std::array<int64_t, kLeafTotal> slot_last{};
  std::vector<int64_t> dedup_leaf;
  for (std::size_t lf_i = 0; lf_i < sorted_leaf_voxels.size(); ++lf_i) {
    auto& vidxs = sorted_leaf_voxels[lf_i];
    slot_last.fill(-1);
    for (const int64_t idx : vidxs) {
      const uint32_t fx = static_cast<uint32_t>(coords_i32[idx * 3 + 0] & (kLeafDim - 1));
      const uint32_t fy = static_cast<uint32_t>(coords_i32[idx * 3 + 1] & (kLeafDim - 1));
      const uint32_t fz = static_cast<uint32_t>(coords_i32[idx * 3 + 2] & (kLeafDim - 1));
      slot_last[(fx << 6) | (fy << 3) | fz] = idx;
    }
    dedup_leaf.clear();
    dedup_leaf.reserve(vidxs.size());
    for (const int64_t idx : vidxs) {
      const uint32_t fx = static_cast<uint32_t>(coords_i32[idx * 3 + 0] & (kLeafDim - 1));
      const uint32_t fy = static_cast<uint32_t>(coords_i32[idx * 3 + 1] & (kLeafDim - 1));
      const uint32_t fz = static_cast<uint32_t>(coords_i32[idx * 3 + 2] & (kLeafDim - 1));
      if (slot_last[(fx << 6) | (fy << 3) | fz] == idx) {
        dedup_leaf.push_back(idx);
        keep_voxel[static_cast<std::size_t>(idx)] = 1;
      }
    }
    vidxs.swap(dedup_leaf);
  }

  // 2. Group leaves into 16x16x16 Lower nodes (aligned to 128).
  FlatHashMap<Key3, std::size_t> lower_map;
  std::vector<Key3> lower_keys;
  std::vector<std::vector<std::size_t>> lower_children_tmp;
  for (std::size_t lf_i = 0; lf_i < sorted_leaf_keys.size(); ++lf_i) {
    const Key3& lk = sorted_leaf_keys[lf_i];
    const Key3 lo_k{align_coord_down(lk[0], 127U), align_coord_down(lk[1], 127U),
                    align_coord_down(lk[2], 127U)};
    auto it = lower_map.find(lo_k);
    if (it == lower_map.end()) {
      const std::size_t idx = lower_keys.size();
      lower_map.emplace(lo_k, idx);
      lower_keys.push_back(lo_k);
      lower_children_tmp.emplace_back(1U, lf_i);
    } else {
      lower_children_tmp[it->second].push_back(lf_i);
    }
  }
  std::vector<std::size_t> lower_perm(lower_keys.size());
  for (std::size_t i = 0; i < lower_perm.size(); ++i)
    lower_perm[i] = i;
  std::sort(lower_perm.begin(), lower_perm.end(),
            [&](std::size_t a, std::size_t b) { return lower_keys[a] < lower_keys[b]; });

  std::vector<Key3> sorted_lower_keys(lower_keys.size());
  std::vector<std::vector<std::size_t>> sorted_lower_children(lower_keys.size());
  for (std::size_t i = 0; i < lower_perm.size(); ++i) {
    sorted_lower_keys[i] = lower_keys[lower_perm[i]];
    sorted_lower_children[i] = std::move(lower_children_tmp[lower_perm[i]]);
  }

  // 3. Group lowers into 32x32x32 Upper nodes (aligned to 4096), sorted by root key!
  FlatHashMap<Key3, std::size_t> upper_map;
  std::vector<Key3> upper_keys;
  std::vector<std::vector<std::size_t>> upper_children_tmp;
  for (std::size_t lo_i = 0; lo_i < sorted_lower_keys.size(); ++lo_i) {
    const Key3& lo_k = sorted_lower_keys[lo_i];
    const Key3 uk{align_coord_down(lo_k[0], 4095U), align_coord_down(lo_k[1], 4095U),
                  align_coord_down(lo_k[2], 4095U)};
    auto it = upper_map.find(uk);
    if (it == upper_map.end()) {
      const std::size_t idx = upper_keys.size();
      upper_map.emplace(uk, idx);
      upper_keys.push_back(uk);
      upper_children_tmp.emplace_back(1U, lo_i);
    } else {
      upper_children_tmp[it->second].push_back(lo_i);
    }
  }
  std::vector<std::size_t> upper_perm(upper_keys.size());
  for (std::size_t i = 0; i < upper_perm.size(); ++i)
    upper_perm[i] = i;
  std::sort(upper_perm.begin(), upper_perm.end(), [&](std::size_t a, std::size_t b) {
    return coord_to_root_key(upper_keys[a][0], upper_keys[a][1], upper_keys[a][2]) <
           coord_to_root_key(upper_keys[b][0], upper_keys[b][1], upper_keys[b][2]);
  });

  std::vector<Key3> sorted_upper_keys(upper_keys.size());
  std::vector<std::vector<std::size_t>> sorted_upper_children(upper_keys.size());
  for (std::size_t i = 0; i < upper_perm.size(); ++i) {
    sorted_upper_keys[i] = upper_keys[upper_perm[i]];
    sorted_upper_children[i] = std::move(upper_children_tmp[upper_perm[i]]);
  }

  // 4. Compute exact byte sizes & check against max_bytes BEFORE allocating!
  const uint64_t leaf_count = static_cast<uint64_t>(sorted_leaf_keys.size());
  const uint64_t lower_count = static_cast<uint64_t>(sorted_lower_keys.size());
  const uint64_t upper_count = static_cast<uint64_t>(sorted_upper_keys.size());

  uint64_t root_tiles_bytes = 0;
  uint64_t root_raw_size = 0;
  uint64_t upper_bytes = 0;
  uint64_t lower_bytes = 0;
  uint64_t leaf_bytes = 0;
  if (!checked_mul_u64(upper_count, 32ULL, root_tiles_bytes) ||
      !checked_add_u64(layout.root_hdr_bytes, root_tiles_bytes, root_raw_size) ||
      !checked_mul_u64(upper_count, layout.upper_node_size, upper_bytes) ||
      !checked_mul_u64(lower_count, layout.lower_node_size, lower_bytes) ||
      !checked_mul_u64(leaf_count, layout.leaf_node_size, leaf_bytes)) {
    out_err = "Encoded NanoVDB byte size overflow.";
    return PHX_MC_RANGE_ERROR;
  }
  const uint64_t root_byte_size = align32(root_raw_size);
  const uint64_t root_rel = kTreeDataSize;
  uint64_t upper_rel = 0;
  uint64_t lower_rel = 0;
  uint64_t leaf_rel = 0;
  uint64_t tree_total = 0;
  uint64_t grid_size = 0;
  uint64_t file_prefix = kFileHeaderSize + kFileMetadataSize + static_cast<uint64_t>(name_length);
  uint64_t total_payload = 0;
  if (!checked_add_u64(root_rel, root_byte_size, upper_rel) ||
      !checked_add_u64(upper_rel, upper_bytes, lower_rel) ||
      !checked_add_u64(lower_rel, lower_bytes, leaf_rel) ||
      !checked_add_u64(leaf_rel, leaf_bytes, tree_total) ||
      !checked_add_u64(kGridDataSize, tree_total, grid_size) ||
      !checked_add_u64(file_prefix, grid_size, total_payload)) {
    out_err = "Encoded NanoVDB byte size overflow.";
    return PHX_MC_RANGE_ERROR;
  }
  if (total_payload > static_cast<uint64_t>(max_bytes)) {
    out_err = "Encoded NanoVDB payload (" + std::to_string(total_payload) +
              " bytes) exceeds policy maximum_bytes (" + std::to_string(max_bytes) + ").";
    return PHX_MC_RANGE_ERROR;
  }

  // 5. Compute global index/world bounds and global stats.
  int32_t idx_min[3] = {0, 0, 0};
  int32_t idx_max[3] = {0, 0, 0};
  if (voxel_count > 0) {
    for (int a = 0; a < 3; ++a) {
      idx_min[a] = coords_i32[a];
      idx_max[a] = coords_i32[a];
    }
    for (int64_t i = 1; i < voxel_count; ++i) {
      for (int a = 0; a < 3; ++a) {
        const int32_t c = coords_i32[i * 3 + a];
        if (c < idx_min[a]) idx_min[a] = c;
        if (c > idx_max[a]) idx_max[a] = c;
      }
    }
  }
  double w_min[3] = {};
  double w_max[3] = {};
  for (int a = 0; a < 3; ++a) {
    w_min[a] = origin[a] + voxel_size[a] * static_cast<double>(idx_min[a]);
    w_max[a] = origin[a] + voxel_size[a] * static_cast<double>(idx_max[a]);
  }
  std::vector<int64_t> all_indices;
  all_indices.reserve(static_cast<std::size_t>(voxel_count));
  for (int64_t i = 0; i < voxel_count; ++i) {
    if (keep_voxel[static_cast<std::size_t>(i)] != 0) {
      all_indices.push_back(i);
    }
  }
  const uint64_t unique_voxel_count = static_cast<uint64_t>(all_indices.size());
  const NodeStats root_stats = compute_stats_for_indices(grid_type, values_raw, all_indices);

  // 6. Allocate exact zero-initialized output buffer.
  out_bytes.assign(static_cast<std::size_t>(total_payload), '\0');
  auto* buf = reinterpret_cast<uint8_t*>(out_bytes.data());

  // 6a. FileHeader (16 bytes)
  std::size_t off = 0;
  write_le(buf, off, kNanoVdbMagic);
  write_le(buf, off, kNanoVdbVersion);
  write_le(buf, off, uint16_t{1});
  write_le(buf, off, kNanoVdbCodecNone);

  // 6b. FileMetaData (176 bytes)
  write_le(buf, off, grid_size);
  write_le(buf, off, grid_size);
  write_le(buf, off, fnv1a_64(name, name_length));
  write_le(buf, off, unique_voxel_count);
  write_le(buf, off, grid_type);
  write_le(buf, off, grid_class);
  for (int a = 0; a < 3; ++a)
    write_le(buf, off, w_min[a]);
  for (int a = 0; a < 3; ++a)
    write_le(buf, off, w_max[a]);
  for (int a = 0; a < 3; ++a)
    write_le(buf, off, idx_min[a]);
  for (int a = 0; a < 3; ++a)
    write_le(buf, off, idx_max[a]);
  for (int a = 0; a < 3; ++a)
    write_le(buf, off, voxel_size[a]);
  write_le(buf, off, static_cast<uint32_t>(name_length));
  write_le(buf, off, static_cast<uint32_t>(leaf_count));
  write_le(buf, off, static_cast<uint32_t>(lower_count));
  write_le(buf, off, static_cast<uint32_t>(upper_count));
  write_le(buf, off, uint32_t{1});
  write_le(buf, off, uint32_t{0});
  write_le(buf, off, uint32_t{0});
  write_le(buf, off, uint32_t{0});
  write_le(buf, off, kNanoVdbCodecNone);
  write_le(buf, off, uint16_t{0});
  write_le(buf, off, kNanoVdbVersion);

  // 6c. Name bytes
  std::memcpy(buf + off, name, static_cast<std::size_t>(name_length));
  off += static_cast<std::size_t>(name_length);

  uint8_t* grid_base = buf + off;
  std::size_t goff = 0;

  // 6d. GridData (672 bytes)
  write_le(grid_base, goff, kNanoVdbMagic);
  write_le(grid_base, goff, uint64_t{0});  // checksum placeholder at grid_base + 8
  write_le(grid_base, goff, kNanoVdbVersion);
  write_le(grid_base, goff, kDefaultGridFlags);
  write_le(grid_base, goff, uint32_t{0});
  write_le(grid_base, goff, uint32_t{1});
  write_le(grid_base, goff, grid_size);
  std::memcpy(grid_base + goff, name, static_cast<std::size_t>(name_length));
  goff += 256U;

  // Map (264 bytes)
  const double sx = voxel_size[0];
  const double sy = voxel_size[1];
  const double sz = voxel_size[2];
  const double mat_d[9] = {sx, 0.0, 0.0, 0.0, sy, 0.0, 0.0, 0.0, sz};
  const double inv_d[9] = {1.0 / sx, 0.0, 0.0, 0.0, 1.0 / sy, 0.0, 0.0, 0.0, 1.0 / sz};
  for (int i = 0; i < 9; ++i)
    write_le(grid_base, goff, static_cast<float>(mat_d[i]));
  for (int i = 0; i < 9; ++i)
    write_le(grid_base, goff, static_cast<float>(inv_d[i]));
  for (int i = 0; i < 3; ++i)
    write_le(grid_base, goff, static_cast<float>(origin[i]));
  write_le(grid_base, goff, 0.0f);
  for (int i = 0; i < 9; ++i)
    write_le(grid_base, goff, mat_d[i]);
  for (int i = 0; i < 9; ++i)
    write_le(grid_base, goff, inv_d[i]);
  for (int i = 0; i < 3; ++i)
    write_le(grid_base, goff, origin[i]);
  write_le(grid_base, goff, 0.0);

  for (int a = 0; a < 3; ++a)
    write_le(grid_base, goff, w_min[a]);
  for (int a = 0; a < 3; ++a)
    write_le(grid_base, goff, w_max[a]);
  for (int a = 0; a < 3; ++a)
    write_le(grid_base, goff, voxel_size[a]);
  write_le(grid_base, goff, grid_class);
  write_le(grid_base, goff, grid_type);
  write_le(grid_base, goff, int64_t{0});
  write_le(grid_base, goff, uint32_t{0});
  write_le(grid_base, goff, uint32_t{0});
  write_le(grid_base, goff, uint64_t{0});
  write_le(grid_base, goff, uint64_t{0});

  // 6e. TreeData (64 bytes at grid_base + 672)
  uint8_t* tree_base = grid_base + kGridDataSize;
  std::size_t toff = 0;
  write_le(tree_base, toff, leaf_rel);
  write_le(tree_base, toff, lower_rel);
  write_le(tree_base, toff, upper_rel);
  write_le(tree_base, toff, root_rel);
  write_le(tree_base, toff, static_cast<uint32_t>(leaf_count));
  write_le(tree_base, toff, static_cast<uint32_t>(lower_count));
  write_le(tree_base, toff, static_cast<uint32_t>(upper_count));
  write_le(tree_base, toff, uint32_t{0});
  write_le(tree_base, toff, uint32_t{0});
  write_le(tree_base, toff, uint32_t{0});
  write_le(tree_base, toff, unique_voxel_count);

  // 6f. RootData header + sorted RootTiles
  uint8_t* root_base = tree_base + root_rel;
  std::size_t roff = 0;
  for (int a = 0; a < 3; ++a)
    write_le(root_base, roff, idx_min[a]);
  for (int a = 0; a < 3; ++a)
    write_le(root_base, roff, idx_max[a]);
  write_le(root_base, roff, static_cast<uint32_t>(upper_count));
  if (grid_type == PHX_MC_NANOVDB_FLOAT32) {
    write_le(root_base, roff, static_cast<float>(background[0]));
    write_stats(root_base, roff, grid_type, root_stats);
  } else if (grid_type == PHX_MC_NANOVDB_FLOAT64) {
    roff += 4U;
    write_le(root_base, roff, background[0]);
    write_stats(root_base, roff, grid_type, root_stats);
  } else {
    write_le(root_base, roff, static_cast<float>(background[0]));
    write_le(root_base, roff, static_cast<float>(background[1]));
    write_le(root_base, roff, static_cast<float>(background[2]));
    write_stats(root_base, roff, grid_type, root_stats);
  }
  uint8_t* tile_base = root_base + layout.root_hdr_bytes;
  for (uint64_t u_idx = 0; u_idx < upper_count; ++u_idx) {
    const Key3& uk = sorted_upper_keys[static_cast<std::size_t>(u_idx)];
    const uint64_t key64 = coord_to_root_key(uk[0], uk[1], uk[2]);
    const int64_t child_rel =
        static_cast<int64_t>((upper_rel + u_idx * layout.upper_node_size) - root_rel);
    std::size_t tp = static_cast<std::size_t>(u_idx * 32ULL);
    write_le(tile_base, tp, key64);
    write_le(tile_base, tp, child_rel);
    write_le(tile_base, tp, uint32_t{0});
    if (grid_type == PHX_MC_NANOVDB_FLOAT32) {
      write_le(tile_base, tp, static_cast<float>(background[0]));
    } else if (grid_type == PHX_MC_NANOVDB_FLOAT64) {
      tp += 4U;
      write_le(tile_base, tp, background[0]);
    } else {
      write_le(tile_base, tp, static_cast<float>(background[0]));
      write_le(tile_base, tp, static_cast<float>(background[1]));
      write_le(tile_base, tp, static_cast<float>(background[2]));
    }
  }

  // Precompute per-leaf bounding boxes for fast internal node aggregation.
  std::vector<Key3> leaf_bmin(sorted_leaf_keys.size());
  std::vector<Key3> leaf_bmax(sorted_leaf_keys.size());
  for (std::size_t lf_i = 0; lf_i < sorted_leaf_keys.size(); ++lf_i) {
    const auto& vidxs = sorted_leaf_voxels[lf_i];
    Key3 mn = {coords_i32[vidxs[0] * 3 + 0], coords_i32[vidxs[0] * 3 + 1],
               coords_i32[vidxs[0] * 3 + 2]};
    Key3 mx = mn;
    for (std::size_t k = 1; k < vidxs.size(); ++k) {
      for (int a = 0; a < 3; ++a) {
        const int32_t c = coords_i32[vidxs[k] * 3 + a];
        if (c < mn[a]) mn[a] = c;
        if (c > mx[a]) mx[a] = c;
      }
    }
    leaf_bmin[lf_i] = mn;
    leaf_bmax[lf_i] = mx;
  }

  // 6g. UpperInternalNodes
  std::vector<int64_t> node_voxel_scratch;
  for (uint64_t u_idx = 0; u_idx < upper_count; ++u_idx) {
    const uint64_t this_rel = upper_rel + u_idx * layout.upper_node_size;
    uint8_t* node_ptr = tree_base + this_rel;
    int32_t u_min[3] = {std::numeric_limits<int32_t>::max(), std::numeric_limits<int32_t>::max(),
                        std::numeric_limits<int32_t>::max()};
    int32_t u_max[3] = {std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::min(),
                        std::numeric_limits<int32_t>::min()};
    node_voxel_scratch.clear();
    uint8_t* cmask_ptr = node_ptr + 32U + (kUpperTotal / 8ULL);
    uint8_t* stats_ptr = node_ptr + 32U + 2ULL * (kUpperTotal / 8ULL);
    uint8_t* tbl_ptr = stats_ptr + layout.internal_stats_bytes;
    fill_internal_bg(tbl_ptr, kUpperTotal, grid_type, background);

    for (const std::size_t lo_i : sorted_upper_children[static_cast<std::size_t>(u_idx)]) {
      const Key3& lo_k = sorted_lower_keys[lo_i];
      const int64_t child_rel = static_cast<int64_t>(
          (lower_rel + static_cast<uint64_t>(lo_i) * layout.lower_node_size) - this_rel);
      const uint32_t lx = static_cast<uint32_t>((lo_k[0] >> 7) & (kUpperDim - 1));
      const uint32_t ly = static_cast<uint32_t>((lo_k[1] >> 7) & (kUpperDim - 1));
      const uint32_t lz = static_cast<uint32_t>((lo_k[2] >> 7) & (kUpperDim - 1));
      const uint32_t slot = (lx << 10) | (ly << 5) | lz;
      const std::size_t word_off = static_cast<std::size_t>(slot >> 6) * 8U;
      uint64_t word = 0;
      std::memcpy(&word, cmask_ptr + word_off, 8U);
      word |= (uint64_t{1} << (slot & 63U));
      std::memcpy(cmask_ptr + word_off, &word, 8U);
      write_le_at(tbl_ptr, static_cast<std::size_t>(slot * layout.tile_stride), child_rel);

      for (const std::size_t lf_i : sorted_lower_children[lo_i]) {
        const auto& lv = sorted_leaf_voxels[lf_i];
        node_voxel_scratch.insert(node_voxel_scratch.end(), lv.begin(), lv.end());
        for (int a = 0; a < 3; ++a) {
          if (leaf_bmin[lf_i][a] < u_min[a]) u_min[a] = leaf_bmin[lf_i][a];
          if (leaf_bmax[lf_i][a] > u_max[a]) u_max[a] = leaf_bmax[lf_i][a];
        }
      }
    }
    std::size_t h_off = 0;
    for (int a = 0; a < 3; ++a)
      write_le(node_ptr, h_off, u_min[a]);
    for (int a = 0; a < 3; ++a)
      write_le(node_ptr, h_off, u_max[a]);
    write_le(node_ptr, h_off, uint64_t{0});
    write_stats(stats_ptr, 0U, grid_type,
                compute_stats_for_indices(grid_type, values_raw, node_voxel_scratch));
  }

  // 6h. LowerInternalNodes
  for (uint64_t lo_idx = 0; lo_idx < lower_count; ++lo_idx) {
    const uint64_t this_rel = lower_rel + lo_idx * layout.lower_node_size;
    uint8_t* node_ptr = tree_base + this_rel;
    int32_t lo_min[3] = {std::numeric_limits<int32_t>::max(), std::numeric_limits<int32_t>::max(),
                         std::numeric_limits<int32_t>::max()};
    int32_t lo_max[3] = {std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::min(),
                         std::numeric_limits<int32_t>::min()};
    node_voxel_scratch.clear();
    uint8_t* cmask_ptr = node_ptr + 32U + (kLowerTotal / 8ULL);
    uint8_t* stats_ptr = node_ptr + 32U + 2ULL * (kLowerTotal / 8ULL);
    uint8_t* tbl_ptr = stats_ptr + layout.internal_stats_bytes;
    fill_internal_bg(tbl_ptr, kLowerTotal, grid_type, background);

    for (const std::size_t lf_i : sorted_lower_children[static_cast<std::size_t>(lo_idx)]) {
      const Key3& lk = sorted_leaf_keys[lf_i];
      const int64_t child_rel = static_cast<int64_t>(
          (leaf_rel + static_cast<uint64_t>(lf_i) * layout.leaf_node_size) - this_rel);
      const uint32_t lx = static_cast<uint32_t>((lk[0] >> 3) & (kLowerDim - 1));
      const uint32_t ly = static_cast<uint32_t>((lk[1] >> 3) & (kLowerDim - 1));
      const uint32_t lz = static_cast<uint32_t>((lk[2] >> 3) & (kLowerDim - 1));
      const uint32_t slot = (lx << 8) | (ly << 4) | lz;
      const std::size_t word_off = static_cast<std::size_t>(slot >> 6) * 8U;
      uint64_t word = 0;
      std::memcpy(&word, cmask_ptr + word_off, 8U);
      word |= (uint64_t{1} << (slot & 63U));
      std::memcpy(cmask_ptr + word_off, &word, 8U);
      write_le_at(tbl_ptr, static_cast<std::size_t>(slot * layout.tile_stride), child_rel);

      const auto& lv = sorted_leaf_voxels[lf_i];
      node_voxel_scratch.insert(node_voxel_scratch.end(), lv.begin(), lv.end());
      for (int a = 0; a < 3; ++a) {
        if (leaf_bmin[lf_i][a] < lo_min[a]) lo_min[a] = leaf_bmin[lf_i][a];
        if (leaf_bmax[lf_i][a] > lo_max[a]) lo_max[a] = leaf_bmax[lf_i][a];
      }
    }
    std::size_t h_off = 0;
    for (int a = 0; a < 3; ++a)
      write_le(node_ptr, h_off, lo_min[a]);
    for (int a = 0; a < 3; ++a)
      write_le(node_ptr, h_off, lo_max[a]);
    write_le(node_ptr, h_off, uint64_t{0});
    write_stats(stats_ptr, 0U, grid_type,
                compute_stats_for_indices(grid_type, values_raw, node_voxel_scratch));
  }

  // 6i. LeafData blocks
  for (uint64_t lf_idx = 0; lf_idx < leaf_count; ++lf_idx) {
    uint8_t* node_ptr = tree_base + leaf_rel + lf_idx * layout.leaf_node_size;
    const std::size_t li = static_cast<std::size_t>(lf_idx);
    const Key3& mn = leaf_bmin[li];
    const Key3& mx = leaf_bmax[li];
    std::size_t h_off = 0;
    write_le(node_ptr, h_off, mn[0]);
    write_le(node_ptr, h_off, mn[1]);
    write_le(node_ptr, h_off, mn[2]);
    write_le(node_ptr, h_off, static_cast<uint8_t>(mx[0] - mn[0]));
    write_le(node_ptr, h_off, static_cast<uint8_t>(mx[1] - mn[1]));
    write_le(node_ptr, h_off, static_cast<uint8_t>(mx[2] - mn[2]));
    write_le(node_ptr, h_off, uint8_t{0});

    uint8_t* vmask_ptr = node_ptr + 16U;
    uint8_t* stats_ptr = node_ptr + 16U + 64U;
    uint8_t* vals_ptr = stats_ptr + layout.leaf_stats_bytes;

    // Prefill background values
    if (grid_type == PHX_MC_NANOVDB_FLOAT32) {
      const float bg = static_cast<float>(background[0]);
      if (bg != 0.0f) {
        for (uint64_t s = 0; s < kLeafTotal; ++s) {
          write_le_at(vals_ptr, static_cast<std::size_t>(s * 4ULL), bg);
        }
      }
    } else if (grid_type == PHX_MC_NANOVDB_FLOAT64) {
      const double bg = background[0];
      if (bg != 0.0) {
        for (uint64_t s = 0; s < kLeafTotal; ++s) {
          write_le_at(vals_ptr, static_cast<std::size_t>(s * 8ULL), bg);
        }
      }
    } else {
      const float b0 = static_cast<float>(background[0]);
      const float b1 = static_cast<float>(background[1]);
      const float b2 = static_cast<float>(background[2]);
      if (b0 != 0.0f || b1 != 0.0f || b2 != 0.0f) {
        for (uint64_t s = 0; s < kLeafTotal; ++s) {
          const std::size_t p = static_cast<std::size_t>(s * 12ULL);
          write_le_at(vals_ptr, p + 0U, b0);
          write_le_at(vals_ptr, p + 4U, b1);
          write_le_at(vals_ptr, p + 8U, b2);
        }
      }
    }

    const auto& vidxs = sorted_leaf_voxels[li];
    for (const int64_t idx : vidxs) {
      const uint32_t fx = static_cast<uint32_t>(coords_i32[idx * 3 + 0] & (kLeafDim - 1));
      const uint32_t fy = static_cast<uint32_t>(coords_i32[idx * 3 + 1] & (kLeafDim - 1));
      const uint32_t fz = static_cast<uint32_t>(coords_i32[idx * 3 + 2] & (kLeafDim - 1));
      const uint32_t slot = (fx << 6) | (fy << 3) | fz;
      const std::size_t word_off = static_cast<std::size_t>(slot >> 6) * 8U;
      uint64_t word = 0;
      std::memcpy(&word, vmask_ptr + word_off, 8U);
      word |= (uint64_t{1} << (slot & 63U));
      std::memcpy(vmask_ptr + word_off, &word, 8U);
      if (grid_type == PHX_MC_NANOVDB_FLOAT32) {
        const float v = static_cast<const float*>(values_raw)[idx];
        write_le_at(vals_ptr, static_cast<std::size_t>(slot * 4U), v);
      } else if (grid_type == PHX_MC_NANOVDB_FLOAT64) {
        const double v = static_cast<const double*>(values_raw)[idx];
        write_le_at(vals_ptr, static_cast<std::size_t>(slot * 8U), v);
      } else {
        const float* v = static_cast<const float*>(values_raw) + idx * 3;
        const std::size_t p = static_cast<std::size_t>(slot * 12U);
        write_le_at(vals_ptr, p + 0U, v[0]);
        write_le_at(vals_ptr, p + 4U, v[1]);
        write_le_at(vals_ptr, p + 8U, v[2]);
      }
    }
    write_stats(stats_ptr, 0U, grid_type, compute_stats_for_indices(grid_type, values_raw, vidxs));
  }

  // 7. Compute exact IEEE CRC32 checksum and write into GridData + 8.
  uint64_t checksum = 0;
  const std::size_t leaf_abs_in_grid = static_cast<std::size_t>(kGridDataSize + leaf_rel);
  if (checksum_mode == PHX_MC_NANOVDB_CRC_PARTIAL) {
    checksum = static_cast<uint64_t>(ieee_crc32(grid_base + 16U, leaf_abs_in_grid - 16U));
  } else if (checksum_mode == PHX_MC_NANOVDB_CRC_FULL) {
    const uint32_t head_crc = ieee_crc32(grid_base + 16U, leaf_abs_in_grid - 16U);
    const uint32_t tail_crc = ieee_crc32(grid_base + leaf_abs_in_grid,
                                         static_cast<std::size_t>(grid_size) - leaf_abs_in_grid);
    checksum = static_cast<uint64_t>(head_crc) | (static_cast<uint64_t>(tail_crc) << 32);
  }
  write_le_at(grid_base, 8U, checksum);
  return PHX_MC_OK;
}

int32_t nanovdb_decode_header(const char* data, int64_t length, phx_mc_nanovdb_header_info& info,
                              std::string& out_name, std::string& out_err) {
  std::memset(&info, 0, sizeof(info));
  out_name.clear();
  out_err.clear();
  if (length < 0 || (length > 0 && data == nullptr)) {
    out_err = "Invalid buffer arguments.";
    return PHX_MC_INVALID_ARGUMENT;
  }
  const uint64_t buf_len = static_cast<uint64_t>(length);
  constexpr uint64_t kMinPrefix = kFileHeaderSize + kFileMetadataSize;
  if (buf_len < kMinPrefix) {
    out_err = "Truncated NanoVDB file header.";
    return PHX_MC_INVALID_INPUT;
  }

  const uint64_t magic = read_le<uint64_t>(data + 0);
  const uint32_t version = read_le<uint32_t>(data + 8);
  const uint16_t grid_count = read_le<uint16_t>(data + 12);
  const uint16_t codec = read_le<uint16_t>(data + 14);
  if (magic != kNanoVdbMagic) {
    out_err = "Invalid NanoVDB file magic.";
    return PHX_MC_INVALID_INPUT;
  }
  if (grid_count < 1U) {
    out_err = "NanoVDB file must contain at least one grid.";
    return PHX_MC_INVALID_INPUT;
  }
  if (codec != kNanoVdbCodecNone) {
    out_err = "Unsupported compressed NanoVDB codec; expected 0 (NONE).";
    return PHX_MC_INVALID_INPUT;
  }

  const char* meta = data + kFileHeaderSize;
  const uint64_t grid_size = read_le<uint64_t>(meta + 0);
  const uint64_t file_size = read_le<uint64_t>(meta + 8);
  const uint64_t meta_voxel_count = read_le<uint64_t>(meta + 24);
  const uint32_t grid_type = read_le<uint32_t>(meta + 32);
  const uint32_t grid_class = read_le<uint32_t>(meta + 36);
  const uint32_t name_size = read_le<uint32_t>(meta + 136);

  ValueLayout layout{};
  if (!get_value_layout(grid_type, layout)) {
    out_err = "Unsupported NanoVDB grid type code.";
    return PHX_MC_INVALID_INPUT;
  }
  if (!valid_grid_class(grid_class)) {
    out_err = "Unsupported NanoVDB grid class code.";
    return PHX_MC_INVALID_INPUT;
  }

  uint64_t grid_offset = 0;
  uint64_t grid_end = 0;
  if (!checked_add_u64(kMinPrefix, static_cast<uint64_t>(name_size), grid_offset)) {
    out_err = "NanoVDB name size overflow.";
    return PHX_MC_INVALID_INPUT;
  }
  if (grid_size < kGridDataSize + kTreeDataSize) {
    out_err = "NanoVDB grid_size is smaller than required header sizes.";
    return PHX_MC_INVALID_INPUT;
  }
  if ((grid_size % kNanoVdbAlignment) != 0ULL) {
    out_err = "NanoVDB grid_size must be a multiple of 32 bytes.";
    return PHX_MC_INVALID_INPUT;
  }
  if (!checked_add_u64(grid_offset, grid_size, grid_end) || grid_end > buf_len) {
    out_err = "NanoVDB buffer shorter than declared grid_size.";
    return PHX_MC_INVALID_INPUT;
  }
  if (!is_valid_utf8(data + kMinPrefix, static_cast<int64_t>(name_size))) {
    out_err = "NanoVDB grid name is not valid UTF-8.";
    return PHX_MC_INVALID_INPUT;
  }
  out_name.assign(data + kMinPrefix, name_size);

  const char* gd = data + grid_offset;
  const uint64_t g_magic = read_le<uint64_t>(gd + 0);
  const uint64_t g_checksum = read_le<uint64_t>(gd + 8);
  const uint64_t g_size = read_le<uint64_t>(gd + 32);
  if (g_magic != kNanoVdbMagic) {
    out_err = "Invalid NanoVDB GridData magic.";
    return PHX_MC_INVALID_INPUT;
  }
  if (g_size != grid_size) {
    out_err = "GridData.mGridSize disagrees with FileMetaData.gridSize.";
    return PHX_MC_INVALID_INPUT;
  }

  for (int a = 0; a < 3; ++a) {
    info.origin[a] = read_le<double>(gd + 296 + 232 + a * 8);
    info.world_bbox_min[a] = read_le<double>(gd + 560 + a * 8);
    info.world_bbox_max[a] = read_le<double>(gd + 584 + a * 8);
    info.voxel_size[a] = read_le<double>(gd + 608 + a * 8);
  }

  const uint64_t tree_offset = grid_offset + kGridDataSize;
  const char* td = data + tree_offset;
  const uint64_t leaf_rel = read_le<uint64_t>(td + 0);
  const uint64_t lower_rel = read_le<uint64_t>(td + 8);
  const uint64_t upper_rel = read_le<uint64_t>(td + 16);
  const uint64_t root_rel = read_le<uint64_t>(td + 24);
  const uint32_t leaf_count = read_le<uint32_t>(td + 32);
  const uint32_t lower_count = read_le<uint32_t>(td + 36);
  const uint32_t upper_count = read_le<uint32_t>(td + 40);
  const uint64_t tree_voxel_count = read_le<uint64_t>(td + 56);
  if (tree_voxel_count != meta_voxel_count) {
    out_err = "TreeData.mVoxelCount disagrees with FileMetaData.voxelCount.";
    return PHX_MC_INVALID_INPUT;
  }

  const uint64_t data_lower = tree_offset + kTreeDataSize;
  uint64_t root_abs = 0;
  if (!checked_add_u64(tree_offset, root_rel, root_abs) ||
      !require_buffer_range_u64(root_abs, layout.root_hdr_bytes, data_lower, grid_end, "RootData",
                                out_err)) {
    return PHX_MC_INVALID_INPUT;
  }
  const char* rd = data + root_abs;
  for (int a = 0; a < 3; ++a) {
    info.index_bbox_min[a] = read_le<int32_t>(rd + a * 4);
    info.index_bbox_max[a] = read_le<int32_t>(rd + 12 + a * 4);
  }
  const uint32_t root_tile_count = read_le<uint32_t>(rd + 24);

  uint64_t tile_bytes = 0;
  uint64_t upper_bytes = 0;
  uint64_t lower_bytes = 0;
  uint64_t leaf_bytes = 0;
  uint64_t upper_abs = 0;
  uint64_t lower_abs = 0;
  uint64_t leaf_abs = 0;
  if (!checked_mul_u64(static_cast<uint64_t>(root_tile_count), 32ULL, tile_bytes) ||
      !require_buffer_range_u64(root_abs + layout.root_hdr_bytes, tile_bytes, data_lower, grid_end,
                                "root tile table", out_err) ||
      !checked_mul_u64(static_cast<uint64_t>(upper_count), layout.upper_node_size, upper_bytes) ||
      !checked_add_u64(tree_offset, upper_rel, upper_abs) ||
      !require_buffer_range_u64(upper_abs, upper_bytes, data_lower, grid_end, "UpperInternalNode",
                                out_err) ||
      !checked_mul_u64(static_cast<uint64_t>(lower_count), layout.lower_node_size, lower_bytes) ||
      !checked_add_u64(tree_offset, lower_rel, lower_abs) ||
      !require_buffer_range_u64(lower_abs, lower_bytes, data_lower, grid_end, "LowerInternalNode",
                                out_err) ||
      !checked_mul_u64(static_cast<uint64_t>(leaf_count), layout.leaf_node_size, leaf_bytes) ||
      !checked_add_u64(tree_offset, leaf_rel, leaf_abs) ||
      !require_buffer_range_u64(leaf_abs, leaf_bytes, data_lower, grid_end, "LeafData", out_err)) {
    return PHX_MC_INVALID_INPUT;
  }

  // Verify CRC32 checksum.
  bool checksum_ok = true;
  if (g_checksum != 0ULL) {
    const uint64_t leaf_abs_in_grid = kGridDataSize + leaf_rel;
    const auto* gbytes = reinterpret_cast<const uint8_t*>(gd);
    const uint32_t head_crc =
        ieee_crc32(gbytes + 16U, static_cast<std::size_t>(leaf_abs_in_grid - 16ULL));
    const uint32_t tail_crc = ieee_crc32(gbytes + static_cast<std::size_t>(leaf_abs_in_grid),
                                         static_cast<std::size_t>(grid_size - leaf_abs_in_grid));
    const uint32_t stored_lo = static_cast<uint32_t>(g_checksum & 0xFFFFFFFFULL);
    const uint32_t stored_hi = static_cast<uint32_t>((g_checksum >> 32) & 0xFFFFFFFFULL);
    checksum_ok = (stored_lo == head_crc) && (stored_hi == 0U || stored_hi == tail_crc);
  }

  info.magic = magic;
  info.version_major = (version >> 21) & 0x7FFU;
  info.version_minor = (version >> 10) & 0x7FFU;
  info.version_patch = version & 0x3FFU;
  info.grid_count = grid_count;
  info.codec = codec;
  info.grid_type = grid_type;
  info.grid_class = grid_class;
  info.checksum_valid = checksum_ok ? 1 : 0;
  info.grid_size = grid_size;
  info.file_size = file_size;
  info.voxel_count = tree_voxel_count;
  info.leaf_count = leaf_count;
  info.lower_count = lower_count;
  info.upper_count = upper_count;
  info.root_tile_count = root_tile_count;
  info.checksum = g_checksum;
  info.grid_buffer_offset = static_cast<int64_t>(grid_offset);
  info.name_length = static_cast<int64_t>(name_size);
  return PHX_MC_OK;
}

int32_t nanovdb_sample_voxels(const char* data, int64_t length, int64_t query_count,
                              const int32_t* ijk_i32, uint8_t* out_active, double* out_values_3,
                              std::string& out_err) {
  if (query_count < 0 || (query_count > 0 && (ijk_i32 == nullptr || out_active == nullptr ||
                                              out_values_3 == nullptr))) {
    out_err = "Invalid NanoVDB sample arguments.";
    return PHX_MC_INVALID_ARGUMENT;
  }
  phx_mc_nanovdb_header_info info{};
  std::string name;
  const int32_t hrc = nanovdb_decode_header(data, length, info, name, out_err);
  if (hrc != PHX_MC_OK) return hrc;
  if (query_count == 0) return PHX_MC_OK;

  ValueLayout layout{};
  get_value_layout(info.grid_type, layout);

  const uint64_t grid_offset = static_cast<uint64_t>(info.grid_buffer_offset);
  const uint64_t grid_end = grid_offset + info.grid_size;
  const uint64_t tree_abs = grid_offset + kGridDataSize;
  const uint64_t data_lower = tree_abs + kTreeDataSize;
  const uint64_t root_rel = read_le<uint64_t>(data + tree_abs + 24U);
  const uint64_t root_abs = tree_abs + root_rel;

  double bg[3] = {0.0, 0.0, 0.0};
  if (info.grid_type == PHX_MC_NANOVDB_FLOAT32) {
    bg[0] = static_cast<double>(read_le<float>(data + root_abs + 28U));
  } else if (info.grid_type == PHX_MC_NANOVDB_FLOAT64) {
    bg[0] = read_le<double>(data + root_abs + 32U);
  } else {
    bg[0] = static_cast<double>(read_le<float>(data + root_abs + 28U));
    bg[1] = static_cast<double>(read_le<float>(data + root_abs + 32U));
    bg[2] = static_cast<double>(read_le<float>(data + root_abs + 36U));
  }

  const uint64_t tile_base = root_abs + layout.root_hdr_bytes;
  const auto* root_tiles = reinterpret_cast<const RawRootTile*>(data + tile_base);
  const auto* root_tiles_end = root_tiles + info.root_tile_count;
  const std::size_t root_tile_val_off = (info.grid_type == PHX_MC_NANOVDB_FLOAT64) ? 24U : 20U;

  for (int64_t q = 0; q < query_count; ++q) {
    out_active[q] = 0;
    out_values_3[q * 3 + 0] = bg[0];
    out_values_3[q * 3 + 1] = bg[1];
    out_values_3[q * 3 + 2] = bg[2];
    if (info.root_tile_count == 0U) continue;

    const int32_t x = ijk_i32[q * 3 + 0];
    const int32_t y = ijk_i32[q * 3 + 1];
    const int32_t z = ijk_i32[q * 3 + 2];
    const uint64_t target_key = coord_to_root_key(x, y, z);

    const auto* tile_it = std::lower_bound(root_tiles, root_tiles_end, target_key,
                                           [](const RawRootTile& tile, uint64_t key) noexcept {
                                             return read_le<uint64_t>(tile.raw) < key;
                                           });
    if (tile_it == root_tiles_end || read_le<uint64_t>(tile_it->raw) != target_key) {
      continue;
    }
    const int64_t child_off = read_le<int64_t>(tile_it->raw + 8);
    if (child_off == 0) {
      // Constant tile at Root level (active if state != 0).
      const uint32_t tile_state = read_le<uint32_t>(tile_it->raw + 16);
      out_active[q] = (tile_state != 0U) ? uint8_t{1} : uint8_t{0};
      read_grid_value(tile_it->raw + root_tile_val_off, info.grid_type, out_values_3 + q * 3);
      continue;
    }
    uint64_t upper_abs = 0;
    if (child_off < 0 || !checked_add_u64(root_abs, static_cast<uint64_t>(child_off), upper_abs) ||
        !require_buffer_range_u64(upper_abs, layout.upper_node_size, data_lower, grid_end,
                                  "UpperInternalNode", out_err)) {
      if (out_err.empty()) out_err = "Corrupt NanoVDB UpperInternalNode child offset.";
      return PHX_MC_INVALID_INPUT;
    }

    // Upper lookup
    const uint32_t ux = static_cast<uint32_t>((x >> 7) & (kUpperDim - 1));
    const uint32_t uy = static_cast<uint32_t>((y >> 7) & (kUpperDim - 1));
    const uint32_t uz = static_cast<uint32_t>((z >> 7) & (kUpperDim - 1));
    const uint32_t u_slot = (ux << 10) | (uy << 5) | uz;
    const uint64_t u_vmask = upper_abs + 32ULL;
    const uint64_t u_cmask = upper_abs + 32ULL + (kUpperTotal / 8ULL);
    const uint64_t u_table =
        upper_abs + 32ULL + 2ULL * (kUpperTotal / 8ULL) + layout.internal_stats_bytes;
    const uint64_t u_cword =
        read_le<uint64_t>(data + u_cmask + static_cast<uint64_t>(u_slot >> 6) * 8ULL);
    if (((u_cword >> (u_slot & 63U)) & 1ULL) == 0ULL) {
      // Constant tile at Upper level (check valueMask and read table entry value).
      const uint64_t u_vword =
          read_le<uint64_t>(data + u_vmask + static_cast<uint64_t>(u_slot >> 6) * 8ULL);
      out_active[q] = static_cast<uint8_t>((u_vword >> (u_slot & 63U)) & 1ULL);
      read_grid_value(data + u_table + static_cast<uint64_t>(u_slot) * layout.tile_stride,
                      info.grid_type, out_values_3 + q * 3);
      continue;
    }
    const int64_t lo_rel =
        read_le<int64_t>(data + u_table + static_cast<uint64_t>(u_slot) * layout.tile_stride);
    uint64_t lower_abs = 0;
    if (lo_rel <= 0 || !checked_add_u64(upper_abs, static_cast<uint64_t>(lo_rel), lower_abs) ||
        !require_buffer_range_u64(lower_abs, layout.lower_node_size, data_lower, grid_end,
                                  "LowerInternalNode", out_err)) {
      if (out_err.empty()) out_err = "Corrupt NanoVDB LowerInternalNode child offset.";
      return PHX_MC_INVALID_INPUT;
    }

    // Lower lookup
    const uint32_t lx = static_cast<uint32_t>((x >> 3) & (kLowerDim - 1));
    const uint32_t ly = static_cast<uint32_t>((y >> 3) & (kLowerDim - 1));
    const uint32_t lz = static_cast<uint32_t>((z >> 3) & (kLowerDim - 1));
    const uint32_t lo_slot = (lx << 8) | (ly << 4) | lz;
    const uint64_t lo_vmask = lower_abs + 32ULL;
    const uint64_t lo_cmask = lower_abs + 32ULL + (kLowerTotal / 8ULL);
    const uint64_t lo_table =
        lower_abs + 32ULL + 2ULL * (kLowerTotal / 8ULL) + layout.internal_stats_bytes;
    const uint64_t lo_cword =
        read_le<uint64_t>(data + lo_cmask + static_cast<uint64_t>(lo_slot >> 6) * 8ULL);
    if (((lo_cword >> (lo_slot & 63U)) & 1ULL) == 0ULL) {
      // Constant tile at Lower level (check valueMask and read table entry value).
      const uint64_t lo_vword =
          read_le<uint64_t>(data + lo_vmask + static_cast<uint64_t>(lo_slot >> 6) * 8ULL);
      out_active[q] = static_cast<uint8_t>((lo_vword >> (lo_slot & 63U)) & 1ULL);
      read_grid_value(data + lo_table + static_cast<uint64_t>(lo_slot) * layout.tile_stride,
                      info.grid_type, out_values_3 + q * 3);
      continue;
    }
    const int64_t lf_rel =
        read_le<int64_t>(data + lo_table + static_cast<uint64_t>(lo_slot) * layout.tile_stride);
    uint64_t leaf_abs = 0;
    if (lf_rel <= 0 || !checked_add_u64(lower_abs, static_cast<uint64_t>(lf_rel), leaf_abs) ||
        !require_buffer_range_u64(leaf_abs, layout.leaf_node_size, data_lower, grid_end, "LeafData",
                                  out_err)) {
      if (out_err.empty()) out_err = "Corrupt NanoVDB LeafData child offset.";
      return PHX_MC_INVALID_INPUT;
    }

    // Leaf lookup
    const uint32_t fx = static_cast<uint32_t>(x & (kLeafDim - 1));
    const uint32_t fy = static_cast<uint32_t>(y & (kLeafDim - 1));
    const uint32_t fz = static_cast<uint32_t>(z & (kLeafDim - 1));
    const uint32_t f_slot = (fx << 6) | (fy << 3) | fz;
    const uint64_t f_word =
        read_le<uint64_t>(data + leaf_abs + 16ULL + static_cast<uint64_t>(f_slot >> 6) * 8ULL);
    out_active[q] = static_cast<uint8_t>((f_word >> (f_slot & 63U)) & 1ULL);
    const uint64_t vals_off = leaf_abs + 16ULL + (kLeafTotal / 8ULL) + layout.leaf_stats_bytes;
    const uint64_t entry_off =
        vals_off + static_cast<uint64_t>(f_slot) * layout.scalar_bytes * layout.channels;
    read_grid_value(data + entry_off, info.grid_type, out_values_3 + q * 3);
  }
  return PHX_MC_OK;
}

}  // namespace phx::mc::mesh_io
