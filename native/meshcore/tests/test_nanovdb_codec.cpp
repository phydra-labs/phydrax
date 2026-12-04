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

}  // namespace

int main() {
  test_float32_negative_coords_and_crc_modes();
  test_float64_vec3f_and_empty_grid();
  test_malformed_and_max_bytes_refusals();
  return phx::mc::test::finish("test_nanovdb_codec");
}
