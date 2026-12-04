//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Unit and malformed-input fuzz tests for NanoVDB 5-4-3 binary tree codec.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "check.hpp"
#include "phx_mesh_io.h"

namespace {

void test_float32_negative_coords_and_crc_modes() {
  const std::string name = "temperature_field";
  const double voxel_size[3] = {0.25, 0.25, 0.25};
  const double origin[3] = {1.0, -2.0, 3.5};
  const double background[3] = {-99.0, 0.0, 0.0};
  const std::vector<int32_t> coords = {
      -5000, -100, -1, 0, 0, 0, 7, 8, 9, 4096, 128, 3,
  };
  const std::vector<float> values = {1.5F, 2.25F, -3.5F, 42.0F};

  for (int32_t crc_mode :
       {PHX_MC_NANOVDB_CRC_NONE, PHX_MC_NANOVDB_CRC_PARTIAL, PHX_MC_NANOVDB_CRC_FULL}) {
    phx_mc_io_bytes* out_bytes = nullptr;
    char err[256] = {};
    PHX_CHECK(phx_mc_nanovdb_encode(name.data(), static_cast<int64_t>(name.size()),
                                    PHX_MC_NANOVDB_FLOAT32, 1, crc_mode, voxel_size, origin,
                                    background, 4, coords.data(), values.data(), 64 * 1024 * 1024,
                                    &out_bytes, 256, err) == PHX_MC_OK);
    PHX_CHECK(out_bytes != nullptr);
    const int64_t len = phx_mc_io_bytes_size(out_bytes);
    PHX_CHECK(len > 0);

    std::string payload(static_cast<std::size_t>(len), '\0');
    PHX_CHECK(phx_mc_io_bytes_copy(out_bytes, len, payload.data()) == PHX_MC_OK);
    phx_mc_io_bytes_free(out_bytes);

    phx_mc_nanovdb_header_info info{};
    char decoded_name[256] = {};
    PHX_CHECK(phx_mc_nanovdb_decode_header(payload.data(), len, &info, 256, decoded_name, 256,
                                           err) == PHX_MC_OK);
    PHX_CHECK((info.grid_size % 32U) == 0U);
    PHX_CHECK(info.checksum_valid == 1);
    PHX_CHECK(info.voxel_count == 4);
    PHX_CHECK(info.grid_type == PHX_MC_NANOVDB_FLOAT32);
    PHX_CHECK(info.grid_class == 1);
    PHX_CHECK(std::string(decoded_name, static_cast<std::size_t>(info.name_length)) == name);
    PHX_CHECK(info.index_bbox_min[0] == -5000 && info.index_bbox_max[0] == 4096);
    PHX_CHECK(std::abs(info.origin[1] - (-2.0)) < 1e-12);

    // Sample all active coordinates plus an inactive neighbor.
    const std::vector<int32_t> queries = {
        -5000, -100, -1, 0, 0, 0, 7, 8, 9, 4096, 128, 3, 1, 0, 0, -5001, -100, -1,
    };
    std::vector<uint8_t> active(6, 0);
    std::vector<double> sampled(18, 0.0);
    PHX_CHECK(phx_mc_nanovdb_sample_voxels(payload.data(), len, 6, queries.data(), active.data(),
                                           sampled.data(), 256, err) == PHX_MC_OK);
    for (int i = 0; i < 4; ++i) {
      PHX_CHECK(active[static_cast<std::size_t>(i)] == 1);
      PHX_CHECK(std::abs(sampled[static_cast<std::size_t>(i * 3)] -
                         static_cast<double>(values[static_cast<std::size_t>(i)])) < 1e-6);
    }
    PHX_CHECK(active[4] == 0 && std::abs(sampled[12] - (-99.0)) < 1e-6);
    PHX_CHECK(active[5] == 0 && std::abs(sampled[15] - (-99.0)) < 1e-6);

    // Flip a byte in the tail and verify full CRC detects it while none ignores it.
    if (crc_mode == PHX_MC_NANOVDB_CRC_FULL) {
      std::string corrupted = payload;
      corrupted[static_cast<std::size_t>(len - 1)] ^= 0x5A;
      phx_mc_nanovdb_header_info bad_info{};
      PHX_CHECK(phx_mc_nanovdb_decode_header(corrupted.data(), len, &bad_info, 256, decoded_name,
                                             256, err) == PHX_MC_OK);
      PHX_CHECK(bad_info.checksum_valid == 0);
    }
  }
}

void test_float64_vec3f_and_empty_grid() {
  const double vs[3] = {1.0, 2.0, 3.0};
  const double orig[3] = {0.0, 0.0, 0.0};
  const double bg_vec[3] = {0.1, 0.2, 0.3};
  const std::vector<int32_t> coords = {3, 4, 5, -2, -3, -4};
  const std::vector<float> vec_vals = {1.0F, 2.0F, 3.0F, -4.0F, -5.0F, -6.0F};
  phx_mc_io_bytes* out = nullptr;
  char err[256] = {};
  PHX_CHECK(phx_mc_nanovdb_encode("vel", 3, PHX_MC_NANOVDB_VEC3F, 0, PHX_MC_NANOVDB_CRC_FULL, vs,
                                  orig, bg_vec, 2, coords.data(), vec_vals.data(), 64 * 1024 * 1024,
                                  &out, 256, err) == PHX_MC_OK);
  const int64_t len = phx_mc_io_bytes_size(out);
  std::string payload(static_cast<std::size_t>(len), '\0');
  PHX_CHECK(phx_mc_io_bytes_copy(out, len, payload.data()) == PHX_MC_OK);
  phx_mc_io_bytes_free(out);

  const std::vector<int32_t> q = {3, 4, 5, -2, -3, -4, 99, 99, 99};
  std::vector<uint8_t> act(3, 0);
  std::vector<double> out_v(9, 0.0);
  PHX_CHECK(phx_mc_nanovdb_sample_voxels(payload.data(), len, 3, q.data(), act.data(), out_v.data(),
                                         256, err) == PHX_MC_OK);
  PHX_CHECK(act[0] == 1 && std::abs(out_v[2] - 3.0) < 1e-6);
  PHX_CHECK(act[1] == 1 && std::abs(out_v[4] - (-5.0)) < 1e-6);
  PHX_CHECK(act[2] == 0 && std::abs(out_v[6] - 0.1) < 1e-6);

  // Float64 empty grid.
  const double bg_d[3] = {7.5, 0.0, 0.0};
  PHX_CHECK(phx_mc_nanovdb_encode("empty", 5, PHX_MC_NANOVDB_FLOAT64, 0, PHX_MC_NANOVDB_CRC_PARTIAL,
                                  vs, orig, bg_d, 0, nullptr, nullptr, 64 * 1024 * 1024, &out, 256,
                                  err) == PHX_MC_OK);
  const int64_t elen = phx_mc_io_bytes_size(out);
  std::string epayload(static_cast<std::size_t>(elen), '\0');
  PHX_CHECK(phx_mc_io_bytes_copy(out, elen, epayload.data()) == PHX_MC_OK);
  phx_mc_io_bytes_free(out);

  phx_mc_nanovdb_header_info einfo{};
  char ename[64] = {};
  PHX_CHECK(phx_mc_nanovdb_decode_header(epayload.data(), elen, &einfo, 64, ename, 256, err) ==
            PHX_MC_OK);
  PHX_CHECK(einfo.voxel_count == 0 && einfo.checksum_valid == 1);
  uint8_t eact = 1;
  double eval[3] = {0.0, 0.0, 0.0};
  const int32_t eq[3] = {0, 0, 0};
  PHX_CHECK(phx_mc_nanovdb_sample_voxels(epayload.data(), elen, 1, eq, &eact, eval, 256, err) ==
            PHX_MC_OK);
  PHX_CHECK(eact == 0 && std::abs(eval[0] - 7.5) < 1e-12);
}

void test_malformed_and_max_bytes_refusals() {
  const double vs[3] = {1.0, 1.0, 1.0};
  const double orig[3] = {0.0, 0.0, 0.0};
  const double bg[3] = {0.0, 0.0, 0.0};
  const int32_t c[3] = {0, 0, 0};
  const float v = 1.0F;
  phx_mc_io_bytes* out = nullptr;
  char err[256] = {};
  // max_bytes too small must refuse cleanly before allocating.
  PHX_CHECK(phx_mc_nanovdb_encode("tiny", 4, PHX_MC_NANOVDB_FLOAT32, 0, PHX_MC_NANOVDB_CRC_NONE, vs,
                                  orig, bg, 1, c, &v, 1024, &out, 256, err) != PHX_MC_OK);
  PHX_CHECK(out == nullptr);

  // Truncated/corrupt buffers on decode & sample.
  const std::string short_buf(10, '\0');
  phx_mc_nanovdb_header_info info{};
  PHX_CHECK(phx_mc_nanovdb_decode_header(short_buf.data(), 10, &info, 0, nullptr, 256, err) ==
            PHX_MC_INVALID_INPUT);
  uint8_t act = 0;
  double out_v[3] = {};
  PHX_CHECK(phx_mc_nanovdb_sample_voxels(short_buf.data(), 10, 1, c, &act, out_v, 256, err) ==
            PHX_MC_INVALID_INPUT);
}

template <typename T>
T read_le_at(const std::string& buf, std::size_t off) {
  T v{};
  std::memcpy(&v, buf.data() + off, sizeof(T));
  return v;
}

template <typename T>
void write_le_at(std::string& buf, std::size_t off, T v) {
  std::memcpy(buf.data() + off, &v, sizeof(T));
}

void test_duplicate_voxels_dedup_and_stats() {
  const double vs[3] = {1.0, 1.0, 1.0};
  const double orig[3] = {0.0, 0.0, 0.0};
  const double bg[3] = {0.0, 0.0, 0.0};
  // Duplicate coordinate (1, 2, 3) appears 3 times; last write (20.0F) must win.
  const std::vector<int32_t> coords = {1, 2, 3, 4, 5, 6, 1, 2, 3, 1, 2, 3};
  const std::vector<float> values = {100.0F, 10.0F, -50.0F, 20.0F};
  phx_mc_io_bytes* out = nullptr;
  char err[256] = {};
  PHX_CHECK(phx_mc_nanovdb_encode("dedup_grid", 10, PHX_MC_NANOVDB_FLOAT32, 1,
                                  PHX_MC_NANOVDB_CRC_FULL, vs, orig, bg, 4, coords.data(),
                                  values.data(), 64 * 1024 * 1024, &out, 256, err) == PHX_MC_OK);
  const int64_t len = phx_mc_io_bytes_size(out);
  std::string payload(static_cast<std::size_t>(len), '\0');
  PHX_CHECK(phx_mc_io_bytes_copy(out, len, payload.data()) == PHX_MC_OK);
  phx_mc_io_bytes_free(out);

  phx_mc_nanovdb_header_info info{};
  char name_buf[64] = {};
  PHX_CHECK(phx_mc_nanovdb_decode_header(payload.data(), len, &info, 64, name_buf, 256, err) ==
            PHX_MC_OK);
  PHX_CHECK(info.checksum_valid == 1);
  PHX_CHECK(info.voxel_count == 2);  // Deduplicated active voxel count.

  const std::vector<int32_t> q = {1, 2, 3, 4, 5, 6};
  std::vector<uint8_t> act(2, 0);
  std::vector<double> vals(6, 0.0);
  PHX_CHECK(phx_mc_nanovdb_sample_voxels(payload.data(), len, 2, q.data(), act.data(), vals.data(),
                                         256, err) == PHX_MC_OK);
  PHX_CHECK(act[0] == 1 && std::abs(vals[0] - 20.0) < 1e-6);
  PHX_CHECK(act[1] == 1 && std::abs(vals[3] - 10.0) < 1e-6);

  // Verify RootData and LeafData stats reflect deduplicated {10, 20}: min=10, max=20, avg=15,
  // std=5.
  const std::size_t tree_abs = static_cast<std::size_t>(info.grid_buffer_offset) + 672U;
  const std::size_t leaf_rel = static_cast<std::size_t>(read_le_at<uint64_t>(payload, tree_abs));
  const std::size_t root_rel =
      static_cast<std::size_t>(read_le_at<uint64_t>(payload, tree_abs + 24U));
  const std::size_t root_stats = tree_abs + root_rel + 32U;
  const std::size_t leaf_stats = tree_abs + leaf_rel + 80U;
  for (std::size_t base : {root_stats, leaf_stats}) {
    PHX_CHECK(std::abs(read_le_at<float>(payload, base + 0U) - 10.0F) < 1e-5F);
    PHX_CHECK(std::abs(read_le_at<float>(payload, base + 4U) - 20.0F) < 1e-5F);
    PHX_CHECK(std::abs(read_le_at<float>(payload, base + 8U) - 15.0F) < 1e-5F);
    PHX_CHECK(std::abs(read_le_at<float>(payload, base + 12U) - 5.0F) < 1e-5F);
  }
}

void test_constant_tiles_and_long_name_retry() {
  const double vs[3] = {1.0, 1.0, 1.0};
  const double orig[3] = {0.0, 0.0, 0.0};
  const double bg[3] = {-5.0, 0.0, 0.0};
  // 3 distinct root tiles (0, 4096, 8192) to exercise std::lower_bound and constant tiles at all
  // 3 hierarchy levels (Root, Upper, Lower).
  const std::vector<int32_t> coords = {0, 0, 0, 4096, 0, 0, 8192, 0, 0};
  const std::vector<float> values = {1.0F, 2.0F, 3.0F};
  phx_mc_io_bytes* out = nullptr;
  char err[256] = {};
  PHX_CHECK(phx_mc_nanovdb_encode("tiles", 5, PHX_MC_NANOVDB_FLOAT32, 0, PHX_MC_NANOVDB_CRC_NONE,
                                  vs, orig, bg, 3, coords.data(), values.data(), 64 * 1024 * 1024,
                                  &out, 256, err) == PHX_MC_OK);
  const int64_t len = phx_mc_io_bytes_size(out);
  std::string payload(static_cast<std::size_t>(len), '\0');
  PHX_CHECK(phx_mc_io_bytes_copy(out, len, payload.data()) == PHX_MC_OK);
  phx_mc_io_bytes_free(out);

  phx_mc_nanovdb_header_info info{};
  char name_buf[64] = {};
  PHX_CHECK(phx_mc_nanovdb_decode_header(payload.data(), len, &info, 64, name_buf, 256, err) ==
            PHX_MC_OK);
  PHX_CHECK(info.root_tile_count == 3U);

  const std::size_t tree_abs = static_cast<std::size_t>(info.grid_buffer_offset) + 672U;
  const std::size_t lower_rel =
      static_cast<std::size_t>(read_le_at<uint64_t>(payload, tree_abs + 8U));
  const std::size_t upper_rel =
      static_cast<std::size_t>(read_le_at<uint64_t>(payload, tree_abs + 16U));
  const std::size_t root_rel =
      static_cast<std::size_t>(read_le_at<uint64_t>(payload, tree_abs + 24U));
  const std::size_t root_abs = tree_abs + root_rel;

  // 1) Convert root tile #1 (4096, 0, 0) into an active constant Root tile with value 55.25F.
  const std::size_t root_tile1 = root_abs + 64U + 32U;
  write_le_at<int64_t>(payload, root_tile1 + 8U, int64_t{0});
  write_le_at<uint32_t>(payload, root_tile1 + 16U, uint32_t{1});
  write_le_at<float>(payload, root_tile1 + 20U, 55.25F);

  // 2) Inside UpperInternalNode #0 (origin 0,0,0), set slot (1,0,0) -> u_slot=1024 as an active
  //    constant Upper tile (valueMask=1, childMask=0, value=77.5F). Covers x in [128, 255].
  const std::size_t upper0 = tree_abs + upper_rel;
  const uint32_t u_slot = 1U << 10;
  const std::size_t u_vmask_word_off = upper0 + 32U + static_cast<std::size_t>(u_slot >> 6) * 8U;
  write_le_at<uint64_t>(payload, u_vmask_word_off, uint64_t{1} << (u_slot & 63U));
  const std::size_t u_table_off = upper0 + 32U + 2U * 4096U + 32U;
  write_le_at<float>(payload, u_table_off + static_cast<std::size_t>(u_slot) * 8U, 77.5F);

  // 3) Inside LowerInternalNode #0 (origin 0,0,0), set slot (1,0,0) -> lo_slot=256 as an active
  //    constant Lower tile (valueMask=1, childMask=0, value=-12.25F). Covers x in [8, 15].
  const std::size_t lower0 = tree_abs + lower_rel;
  const uint32_t lo_slot = 1U << 8;
  const std::size_t lo_vmask_word_off = lower0 + 32U + static_cast<std::size_t>(lo_slot >> 6) * 8U;
  write_le_at<uint64_t>(payload, lo_vmask_word_off, uint64_t{1} << (lo_slot & 63U));
  const std::size_t lo_table_off = lower0 + 32U + 2U * 512U + 32U;
  write_le_at<float>(payload, lo_table_off + static_cast<std::size_t>(lo_slot) * 8U, -12.25F);

  const std::vector<int32_t> queries = {
      0,     0,  0,   // leaf voxel in root tile 0
      10,    2,  3,   // Lower active constant tile
      200,   50, 10,  // Upper active constant tile
      5000,  10, 20,  // Root active constant tile
      8192,  0,  0,   // leaf voxel in root tile 2 (binary search past constant tile)
      24,    0,  0,   // inactive Lower background tile
      400,   0,  0,   // inactive Upper background tile
      20000, 0,  0,   // missing Root tile (background)
  };
  std::vector<uint8_t> act(8, 0);
  std::vector<double> sampled(24, 0.0);
  PHX_CHECK(phx_mc_nanovdb_sample_voxels(payload.data(), len, 8, queries.data(), act.data(),
                                         sampled.data(), 256, err) == PHX_MC_OK);
  PHX_CHECK(act[0] == 1 && std::abs(sampled[0] - 1.0) < 1e-6);
  PHX_CHECK(act[1] == 1 && std::abs(sampled[3] - (-12.25)) < 1e-6);
  PHX_CHECK(act[2] == 1 && std::abs(sampled[6] - 77.5) < 1e-6);
  PHX_CHECK(act[3] == 1 && std::abs(sampled[9] - 55.25) < 1e-6);
  PHX_CHECK(act[4] == 1 && std::abs(sampled[12] - 3.0) < 1e-6);
  PHX_CHECK(act[5] == 0 && std::abs(sampled[15] - (-5.0)) < 1e-6);
  PHX_CHECK(act[6] == 0 && std::abs(sampled[18] - (-5.0)) < 1e-6);
  PHX_CHECK(act[7] == 0 && std::abs(sampled[21] - (-5.0)) < 1e-6);

  // 4) Long grid name (> 256 bytes) triggers PHX_MC_CAPACITY_EXCEEDED with populated name_length,
  //    then retry with exact required capacity succeeds.
  const std::string long_name(300U, 'g');
  std::string long_payload;
  long_payload.append(payload.data(), 192U);
  write_le_at<uint32_t>(long_payload, 16U + 136U, static_cast<uint32_t>(long_name.size()));
  long_payload.append(long_name);
  long_payload.append(payload.data() + 192U + 5U, payload.size() - (192U + 5U));

  phx_mc_nanovdb_header_info linfo{};
  char small_buf[256] = {};
  PHX_CHECK(phx_mc_nanovdb_decode_header(long_payload.data(),
                                         static_cast<int64_t>(long_payload.size()), &linfo, 256,
                                         small_buf, 256, err) == PHX_MC_CAPACITY_EXCEEDED);
  PHX_CHECK(linfo.name_length == 300);
  std::string big_buf(static_cast<std::size_t>(linfo.name_length), '\0');
  PHX_CHECK(phx_mc_nanovdb_decode_header(long_payload.data(),
                                         static_cast<int64_t>(long_payload.size()), &linfo,
                                         linfo.name_length, big_buf.data(), 256, err) == PHX_MC_OK);
  PHX_CHECK(big_buf == long_name);
}

}  // namespace

int main() {
  test_float32_negative_coords_and_crc_modes();
  test_float64_vec3f_and_empty_grid();
  test_malformed_and_max_bytes_refusals();
  test_duplicate_voxels_dedup_and_stats();
  test_constant_tiles_and_long_name_retry();
  return phx::mc::test::finish("test_nanovdb_codec");
}
