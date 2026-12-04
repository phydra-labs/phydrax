// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Fast overflow-checked C++20 parser for Gmsh MSH 4.1 (ASCII & binary) and
// MSH 2.2 (ASCII & binary) $Nodes, $Elements, and $Entities sections.

#include "mesh_io_codecs.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "flat_hash.hpp"
#include "floating_point_mode.hpp"

namespace phx::mc::mesh_io {

namespace {

struct GmshElemInfo {
  int32_t dim = -1;
  int32_t node_count = -1;
};

GmshElemInfo lookup_gmsh_element(int32_t type_id) noexcept {
  switch (type_id) {
    case 15:
      return {0, 1};
    case 1:
      return {1, 2};
    case 8:
      return {1, 3};
    case 26:
      return {1, 4};
    case 27:
      return {1, 5};
    case 2:
      return {2, 3};
    case 9:
      return {2, 6};
    case 21:
      return {2, 10};
    case 23:
      return {2, 15};
    case 3:
      return {2, 4};
    case 16:
      return {2, 8};
    case 10:
      return {2, 9};
    case 36:
      return {2, 16};
    case 37:
      return {2, 25};
    case 4:
      return {3, 4};
    case 11:
      return {3, 10};
    case 29:
      return {3, 20};
    case 30:
      return {3, 35};
    case 5:
      return {3, 8};
    case 17:
      return {3, 20};
    case 12:
      return {3, 27};
    case 92:
      return {3, 64};
    case 93:
      return {3, 125};
    case 6:
      return {3, 6};
    case 18:
      return {3, 15};
    case 13:
      return {3, 18};
    case 90:
      return {3, 40};
    case 7:
      return {3, 5};
    case 19:
      return {3, 13};
    case 14:
      return {3, 14};
    case 118:
      return {3, 30};
    default:
      return {-1, -1};
  }
}

bool set_gmsh_err(GmshResult& out, int32_t kind, std::string msg) {
  out.error_kind = kind;
  out.error_message = std::move(msg);
  return false;
}

class AsciiTokenCursor {
 public:
  AsciiTokenCursor(const char* data, int64_t length) noexcept : data_(data), length_(length) {}

  bool next_token(const char*& b, const char*& e) noexcept {
    while (pos_ < length_ &&
           phx::mc::codec::detail::is_ascii_space(static_cast<unsigned char>(data_[pos_]))) {
      ++pos_;
    }
    if (pos_ >= length_) return false;
    b = data_ + pos_;
    while (pos_ < length_ &&
           !phx::mc::codec::detail::is_ascii_space(static_cast<unsigned char>(data_[pos_]))) {
      ++pos_;
    }
    e = data_ + pos_;
    return true;
  }

  bool next_i64(int64_t& val) noexcept {
    const char* b = nullptr;
    const char* e = nullptr;
    if (!next_token(b, e)) return false;
    return phx::mc::codec::detail::parse_int64_strict(b, e, val);
  }

  bool next_i32(int32_t& val) noexcept {
    int64_t v = 0;
    if (!next_i64(v) || v < std::numeric_limits<int32_t>::min() ||
        v > std::numeric_limits<int32_t>::max()) {
      return false;
    }
    val = static_cast<int32_t>(v);
    return true;
  }

  bool next_double(double& val) {
    const char* b = nullptr;
    const char* e = nullptr;
    if (!next_token(b, e)) return false;
    return parse_ascii_real_token(b, e, val);
  }

  int64_t remaining() const noexcept { return length_ - pos_; }

 private:
  const char* data_ = nullptr;
  int64_t length_ = 0;
  int64_t pos_ = 0;
};

bool read_nonempty_line(const char* data, int64_t length, int64_t& pos, std::string_view& line) {
  while (pos < length) {
    int64_t nl = pos;
    while (nl < length && data[nl] != '\n')
      ++nl;
    int64_t s = pos;
    int64_t e = nl;
    while (s < e && phx::mc::codec::detail::is_ascii_space(static_cast<unsigned char>(data[s]))) {
      ++s;
    }
    while (e > s &&
           phx::mc::codec::detail::is_ascii_space(static_cast<unsigned char>(data[e - 1]))) {
      --e;
    }
    pos = (nl < length) ? nl + 1 : length;
    if (e > s) {
      line = std::string_view(data + s, static_cast<std::size_t>(e - s));
      return true;
    }
  }
  return false;
}

bool validate_unique_positive_tags(const std::vector<int64_t>& tags, GmshResult& out) {
  if (tags.empty()) {
    return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Gmsh $Nodes section contains no nodes.");
  }
  FlatHashSet<int64_t> seen;
  seen.reserve(tags.size());
  for (const int64_t t : tags) {
    if (t <= 0) {
      return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED,
                          "Gmsh node tags must be unique positive integers.");
    }
    if (!seen.insert(t).second) {
      return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED,
                          "Gmsh node tags must be unique positive integers.");
    }
  }
  return true;
}

struct Msh2GroupKey {
  int32_t dim = 0;
  int32_t etag = 0;
  int32_t ptag = 0;
  int32_t etype = 0;

  bool operator==(const Msh2GroupKey& other) const noexcept {
    return dim == other.dim && etag == other.etag && ptag == other.ptag && etype == other.etype;
  }
};

struct Msh2GroupKeyHash {
  std::size_t operator()(const Msh2GroupKey& k) const noexcept {
    std::size_t h = flat_hash_mix64(static_cast<uint64_t>(k.dim));
    h = flat_hash_combine(h, flat_hash_mix64(static_cast<uint64_t>(k.etag)));
    h = flat_hash_combine(h, flat_hash_mix64(static_cast<uint64_t>(k.ptag)));
    h = flat_hash_combine(h, flat_hash_mix64(static_cast<uint64_t>(k.etype)));
    return h;
  }
};

}  // namespace

bool gmsh_parse_nodes_msh4(const char* data, int64_t length, bool binary, bool big_endian,
                           int64_t max_vertices, GmshResult& out) {
  out = GmshResult{};
  if (max_vertices <= 0) {
    return set_gmsh_err(out, PHX_MC_IO_ERR_LIMIT, "Gmsh max_vertices must be positive.");
  }
  const GradualNearestScope fp_mode;
  if (!fp_mode.established()) {
    return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Failed to establish binary64 mode.");
  }

  if (binary) {
    if (length < 32) {
      return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Truncated binary MSH 4.1 $Nodes header.");
    }
    int64_t pos = 0;
    const uint64_t n_blocks = read_endian<uint64_t>(data + pos, big_endian);
    const uint64_t n_nodes = read_endian<uint64_t>(data + pos + 8, big_endian);
    pos += 32;
    if (n_nodes > static_cast<uint64_t>(max_vertices)) {
      return set_gmsh_err(out, PHX_MC_IO_ERR_LIMIT, "Gmsh node count exceeds maximum_vertices.");
    }
    // Check that n_blocks block headers (20 bytes each) can fit in remaining bytes.
    uint64_t min_hdr_bytes = 0;
    if (!checked_mul_u64(n_blocks, 20ULL, min_hdr_bytes) ||
        min_hdr_bytes > static_cast<uint64_t>(length - pos)) {
      return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Truncated binary MSH 4.1 $Nodes blocks.");
    }
    out.node_tags.reserve(static_cast<std::size_t>(n_nodes));
    out.node_coords.reserve(static_cast<std::size_t>(n_nodes) * 3U);

    for (uint64_t bi = 0; bi < n_blocks; ++bi) {
      if (length - pos < 20) {
        return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED,
                            "Truncated binary MSH 4.1 $Nodes block header.");
      }
      const int32_t edim = read_endian<int32_t>(data + pos + 0, big_endian);
      const int32_t etag = read_endian<int32_t>(data + pos + 4, big_endian);
      const int32_t parametric = read_endian<int32_t>(data + pos + 8, big_endian);
      const uint64_t n_in = read_endian<uint64_t>(data + pos + 12, big_endian);
      pos += 20;
      if (n_in == 0) continue;
      const int32_t p_dim = (parametric != 0) ? edim : 0;
      if (p_dim < 0 || p_dim > 3) {
        return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Invalid parametric entity dimension.");
      }
      const uint64_t stride = static_cast<uint64_t>(3 + p_dim);
      uint64_t tag_bytes = 0;
      uint64_t coord_elems = 0;
      uint64_t coord_bytes = 0;
      uint64_t total_block_bytes = 0;
      if (!checked_mul_u64(n_in, 8ULL, tag_bytes) || !checked_mul_u64(n_in, stride, coord_elems) ||
          !checked_mul_u64(coord_elems, 8ULL, coord_bytes) ||
          !checked_add_u64(tag_bytes, coord_bytes, total_block_bytes) ||
          total_block_bytes > static_cast<uint64_t>(length - pos)) {
        return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Truncated binary MSH 4.1 $Nodes block.");
      }
      if (out.node_tags.size() + static_cast<std::size_t>(n_in) >
          static_cast<std::size_t>(max_vertices)) {
        return set_gmsh_err(out, PHX_MC_IO_ERR_LIMIT, "Gmsh node count exceeds maximum_vertices.");
      }
      const int64_t pnode_off = static_cast<int64_t>(out.param_tags.size());
      const int64_t pval_off = static_cast<int64_t>(out.param_values.size());
      const char* tag_ptr = data + pos;
      const char* val_ptr = data + pos + static_cast<int64_t>(tag_bytes);
      for (uint64_t k = 0; k < n_in; ++k) {
        const uint64_t t_raw = read_endian<uint64_t>(tag_ptr + k * 8U, big_endian);
        if (t_raw > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
          return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Gmsh node tag overflows int64.");
        }
        const int64_t tag = static_cast<int64_t>(t_raw);
        out.node_tags.push_back(tag);
        const char* row_p = val_ptr + k * stride * 8U;
        const double x = read_endian<double>(row_p + 0, big_endian);
        const double y = read_endian<double>(row_p + 8, big_endian);
        const double z = read_endian<double>(row_p + 16, big_endian);
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
          return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED,
                              "Binary MSH 4.1 $Nodes contains non-finite coordinates.");
        }
        out.node_coords.push_back(x);
        out.node_coords.push_back(y);
        out.node_coords.push_back(z);
        if (p_dim > 0) {
          out.param_tags.push_back(tag);
          for (int32_t d = 0; d < p_dim; ++d) {
            const double pv =
                read_endian<double>(row_p + static_cast<std::size_t>(3 + d) * 8U, big_endian);
            if (!std::isfinite(pv)) {
              return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED,
                                  "Binary MSH 4.1 $Nodes contains non-finite parametric coord.");
            }
            out.param_values.push_back(pv);
          }
        }
      }
      if (p_dim > 0) {
        phx_mc_gmsh_param_block_row pb{};
        pb.entity_dim = edim;
        pb.entity_tag = etag;
        pb.param_dim = p_dim;
        pb.node_offset = pnode_off;
        pb.node_count = static_cast<int64_t>(n_in);
        pb.value_offset = pval_off;
        out.param_blocks.push_back(pb);
      }
      pos += static_cast<int64_t>(total_block_bytes);
    }
    if (static_cast<uint64_t>(out.node_tags.size()) != n_nodes) {
      return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED,
                          "MSH 4.1 $Nodes parsed node count disagrees with header.");
    }
    return validate_unique_positive_tags(out.node_tags, out);
  }

  // ASCII MSH 4.1 $Nodes
  if (!is_valid_ascii(data, length)) {
    return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Gmsh ASCII $Nodes contains non-ASCII.");
  }
  AsciiTokenCursor cur(data, length);
  int64_t n_blocks = 0;
  int64_t n_nodes = 0;
  int64_t min_tag = 0;
  int64_t max_tag = 0;
  if (!cur.next_i64(n_blocks) || !cur.next_i64(n_nodes) || !cur.next_i64(min_tag) ||
      !cur.next_i64(max_tag) || n_blocks < 0 || n_nodes < 0) {
    return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "$Nodes header is incomplete.");
  }
  if (n_nodes > max_vertices) {
    return set_gmsh_err(out, PHX_MC_IO_ERR_LIMIT, "Gmsh node count exceeds maximum_vertices.");
  }
  if (n_blocks > cur.remaining()) {
    return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "$Nodes block count exceeds payload.");
  }
  out.node_tags.reserve(static_cast<std::size_t>(n_nodes));
  out.node_coords.reserve(static_cast<std::size_t>(n_nodes) * 3U);

  for (int64_t bi = 0; bi < n_blocks; ++bi) {
    int32_t edim = 0;
    int32_t etag = 0;
    int32_t parametric = 0;
    int64_t n_in = 0;
    if (!cur.next_i32(edim) || !cur.next_i32(etag) || !cur.next_i32(parametric) ||
        !cur.next_i64(n_in) || n_in < 0) {
      return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Truncated MSH 4.1 $Nodes block header.");
    }
    if (n_in == 0) continue;
    const int32_t p_dim = (parametric != 0) ? edim : 0;
    if (p_dim < 0 || p_dim > 3) {
      return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Invalid parametric entity dimension.");
    }
    int64_t needed_tokens = 0;
    if (!checked_mul_i64(n_in, static_cast<int64_t>(4 + p_dim), needed_tokens) ||
        needed_tokens > cur.remaining()) {
      return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Truncated MSH 4.1 $Nodes block.");
    }
    if (static_cast<int64_t>(out.node_tags.size()) + n_in > max_vertices) {
      return set_gmsh_err(out, PHX_MC_IO_ERR_LIMIT, "Gmsh node count exceeds maximum_vertices.");
    }
    const int64_t pnode_off = static_cast<int64_t>(out.param_tags.size());
    const int64_t pval_off = static_cast<int64_t>(out.param_values.size());
    const std::size_t tag_start = out.node_tags.size();
    for (int64_t k = 0; k < n_in; ++k) {
      int64_t t = 0;
      if (!cur.next_i64(t)) {
        return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Truncated MSH 4.1 node tags.");
      }
      out.node_tags.push_back(t);
    }
    for (int64_t k = 0; k < n_in; ++k) {
      double x = 0.0;
      double y = 0.0;
      double z = 0.0;
      if (!cur.next_double(x) || !cur.next_double(y) || !cur.next_double(z) || !std::isfinite(x) ||
          !std::isfinite(y) || !std::isfinite(z)) {
        return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Malformed MSH 4.1 node coordinates.");
      }
      out.node_coords.push_back(x);
      out.node_coords.push_back(y);
      out.node_coords.push_back(z);
      if (p_dim > 0) {
        out.param_tags.push_back(out.node_tags[tag_start + static_cast<std::size_t>(k)]);
        for (int32_t d = 0; d < p_dim; ++d) {
          double pv = 0.0;
          if (!cur.next_double(pv) || !std::isfinite(pv)) {
            return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED,
                                "Malformed MSH 4.1 parametric coord.");
          }
          out.param_values.push_back(pv);
        }
      }
    }
    if (p_dim > 0) {
      phx_mc_gmsh_param_block_row pb{};
      pb.entity_dim = edim;
      pb.entity_tag = etag;
      pb.param_dim = p_dim;
      pb.node_offset = pnode_off;
      pb.node_count = n_in;
      pb.value_offset = pval_off;
      out.param_blocks.push_back(pb);
    }
  }
  if (static_cast<int64_t>(out.node_tags.size()) != n_nodes) {
    return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED,
                        "MSH 4.1 $Nodes parsed node count disagrees with header.");
  }
  return validate_unique_positive_tags(out.node_tags, out);
}

bool gmsh_parse_nodes_msh2(const char* data, int64_t length, bool binary, bool big_endian,
                           int64_t max_vertices, GmshResult& out) {
  out = GmshResult{};
  if (max_vertices <= 0) {
    return set_gmsh_err(out, PHX_MC_IO_ERR_LIMIT, "Gmsh max_vertices must be positive.");
  }
  const GradualNearestScope fp_mode;
  if (!fp_mode.established()) {
    return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Failed to establish binary64 mode.");
  }

  int64_t pos = 0;
  std::string_view first_line;
  if (!read_nonempty_line(data, length, pos, first_line)) {
    return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Empty MSH 2.2 $Nodes section.");
  }
  int64_t n_nodes = 0;
  if (!phx::mc::codec::detail::parse_int64_strict(first_line, n_nodes)) {
    return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Malformed MSH 2.2 $Nodes count.");
  }
  if (n_nodes <= 0 || n_nodes > max_vertices) {
    return set_gmsh_err(out, PHX_MC_IO_ERR_LIMIT, "Gmsh MSH 2.2 node count out of bounds.");
  }

  if (binary) {
    int64_t nbytes = 0;
    if (!checked_mul_i64(n_nodes, 28, nbytes) || nbytes > length - pos) {
      return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Truncated binary MSH 2.2 $Nodes section.");
    }
    out.node_tags.resize(static_cast<std::size_t>(n_nodes));
    out.node_coords.resize(static_cast<std::size_t>(n_nodes) * 3U);
    for (int64_t i = 0; i < n_nodes; ++i) {
      const char* rec = data + pos + i * 28;
      out.node_tags[static_cast<std::size_t>(i)] =
          static_cast<int64_t>(read_endian<int32_t>(rec + 0, big_endian));
      const double x = read_endian<double>(rec + 4, big_endian);
      const double y = read_endian<double>(rec + 12, big_endian);
      const double z = read_endian<double>(rec + 20, big_endian);
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
        return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED,
                            "Binary MSH 2.2 $Nodes contains non-finite coordinates.");
      }
      out.node_coords[static_cast<std::size_t>(i) * 3U + 0U] = x;
      out.node_coords[static_cast<std::size_t>(i) * 3U + 1U] = y;
      out.node_coords[static_cast<std::size_t>(i) * 3U + 2U] = z;
    }
    return validate_unique_positive_tags(out.node_tags, out);
  }

  // ASCII MSH 2.2 $Nodes
  if (!is_valid_ascii(data, length)) {
    return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Gmsh ASCII MSH 2.2 $Nodes non-ASCII.");
  }
  int64_t min_bytes = 0;
  if (!checked_mul_i64(n_nodes, 7, min_bytes) || min_bytes > length - pos) {
    return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "MSH 2.2 $Nodes line count mismatch.");
  }
  out.node_tags.resize(static_cast<std::size_t>(n_nodes));
  out.node_coords.resize(static_cast<std::size_t>(n_nodes) * 3U);
  for (int64_t i = 0; i < n_nodes; ++i) {
    std::string_view line;
    if (!read_nonempty_line(data, length, pos, line)) {
      return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "MSH 2.2 $Nodes line count mismatch.");
    }
    AsciiTokenCursor lc(line.data(), static_cast<int64_t>(line.size()));
    int64_t tag = 0;
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    const char* extra_b = nullptr;
    const char* extra_e = nullptr;
    if (!lc.next_i64(tag) || !lc.next_double(x) || !lc.next_double(y) || !lc.next_double(z) ||
        !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
        lc.next_token(extra_b, extra_e)) {
      return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Malformed MSH 2.2 node line.");
    }
    out.node_tags[static_cast<std::size_t>(i)] = tag;
    out.node_coords[static_cast<std::size_t>(i) * 3U + 0U] = x;
    out.node_coords[static_cast<std::size_t>(i) * 3U + 1U] = y;
    out.node_coords[static_cast<std::size_t>(i) * 3U + 2U] = z;
  }
  std::string_view extra_line;
  if (read_nonempty_line(data, length, pos, extra_line)) {
    return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "MSH 2.2 $Nodes line count mismatch.");
  }
  return validate_unique_positive_tags(out.node_tags, out);
}

bool gmsh_parse_elements_msh4(const char* data, int64_t length, bool binary, bool big_endian,
                              int64_t max_elems, GmshResult& out) {
  out = GmshResult{};
  if (max_elems <= 0) {
    return set_gmsh_err(out, PHX_MC_IO_ERR_LIMIT, "Gmsh max_elems must be positive.");
  }
  if (binary) {
    if (length < 32) {
      return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED,
                          "Truncated binary MSH 4.1 $Elements header.");
    }
    int64_t pos = 0;
    const uint64_t n_blocks = read_endian<uint64_t>(data + pos, big_endian);
    const uint64_t n_elems = read_endian<uint64_t>(data + pos + 8, big_endian);
    pos += 32;
    if (n_elems > static_cast<uint64_t>(max_elems)) {
      return set_gmsh_err(out, PHX_MC_IO_ERR_LIMIT, "Gmsh element count exceeds maximum_cells.");
    }
    uint64_t min_hdr_bytes = 0;
    if (!checked_mul_u64(n_blocks, 20ULL, min_hdr_bytes) ||
        min_hdr_bytes > static_cast<uint64_t>(length - pos)) {
      return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED,
                          "Truncated binary MSH 4.1 $Elements blocks.");
    }
    out.elem_blocks.reserve(static_cast<std::size_t>(n_blocks));
    out.elem_tags.reserve(static_cast<std::size_t>(n_elems));

    for (uint64_t bi = 0; bi < n_blocks; ++bi) {
      if (length - pos < 20) {
        return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED,
                            "Truncated binary MSH 4.1 $Elements block header.");
      }
      const int32_t edim = read_endian<int32_t>(data + pos + 0, big_endian);
      const int32_t etag = read_endian<int32_t>(data + pos + 4, big_endian);
      const int32_t etype = read_endian<int32_t>(data + pos + 8, big_endian);
      const uint64_t n_in = read_endian<uint64_t>(data + pos + 12, big_endian);
      pos += 20;
      const GmshElemInfo info = lookup_gmsh_element(etype);
      if (info.node_count < 0) {
        return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED,
                            "Unsupported Gmsh element type ID " + std::to_string(etype) + ".");
      }
      if (n_in == 0) continue;
      const uint64_t stride = static_cast<uint64_t>(1 + info.node_count);
      uint64_t count_u64 = 0;
      uint64_t block_bytes = 0;
      if (!checked_mul_u64(n_in, stride, count_u64) ||
          !checked_mul_u64(count_u64, 8ULL, block_bytes) ||
          block_bytes > static_cast<uint64_t>(length - pos)) {
        return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED,
                            "Truncated binary MSH 4.1 $Elements block.");
      }
      if (out.elem_tags.size() + static_cast<std::size_t>(n_in) >
          static_cast<std::size_t>(max_elems)) {
        return set_gmsh_err(out, PHX_MC_IO_ERR_LIMIT, "Gmsh element count exceeds maximum_cells.");
      }
      phx_mc_gmsh_elem_block_row blk{};
      blk.entity_dim = edim;
      blk.entity_tag = etag;
      blk.phys_tag = 0;
      blk.elem_type = etype;
      blk.node_count_per_elem = info.node_count;
      blk.elem_offset = static_cast<int64_t>(out.elem_tags.size());
      blk.elem_count = static_cast<int64_t>(n_in);
      blk.node_offset = static_cast<int64_t>(out.elem_nodes.size());
      out.elem_blocks.push_back(blk);

      const char* p = data + pos;
      for (uint64_t k = 0; k < n_in; ++k) {
        out.elem_tags.push_back(
            static_cast<int64_t>(read_endian<uint64_t>(p + (k * stride) * 8U, big_endian)));
        for (int32_t j = 0; j < info.node_count; ++j) {
          out.elem_nodes.push_back(static_cast<int64_t>(read_endian<uint64_t>(
              p + (k * stride + 1U + static_cast<uint64_t>(j)) * 8U, big_endian)));
        }
      }
      pos += static_cast<int64_t>(block_bytes);
    }
    return true;
  }

  // ASCII MSH 4.1 $Elements
  if (!is_valid_ascii(data, length)) {
    return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Gmsh ASCII $Elements contains non-ASCII.");
  }
  AsciiTokenCursor cur(data, length);
  int64_t n_blocks = 0;
  int64_t n_elems = 0;
  int64_t min_tag = 0;
  int64_t max_tag = 0;
  if (!cur.next_i64(n_blocks) || !cur.next_i64(n_elems) || !cur.next_i64(min_tag) ||
      !cur.next_i64(max_tag) || n_blocks < 0 || n_elems < 0) {
    return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "$Elements header is incomplete.");
  }
  if (n_elems > max_elems) {
    return set_gmsh_err(out, PHX_MC_IO_ERR_LIMIT, "Gmsh element count exceeds maximum_cells.");
  }
  if (n_blocks > cur.remaining()) {
    return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "$Elements block count exceeds payload.");
  }
  out.elem_blocks.reserve(static_cast<std::size_t>(n_blocks));
  out.elem_tags.reserve(static_cast<std::size_t>(n_elems));

  for (int64_t bi = 0; bi < n_blocks; ++bi) {
    int32_t edim = 0;
    int32_t etag = 0;
    int32_t etype = 0;
    int64_t n_in = 0;
    if (!cur.next_i32(edim) || !cur.next_i32(etag) || !cur.next_i32(etype) || !cur.next_i64(n_in) ||
        n_in < 0) {
      return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Truncated MSH 4.1 $Elements block.");
    }
    const GmshElemInfo info = lookup_gmsh_element(etype);
    if (info.node_count < 0) {
      return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED,
                          "Unsupported Gmsh element type ID " + std::to_string(etype) + ".");
    }
    if (n_in == 0) continue;
    int64_t needed_tokens = 0;
    if (!checked_mul_i64(n_in, static_cast<int64_t>(1 + info.node_count), needed_tokens) ||
        needed_tokens > cur.remaining()) {
      return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Truncated MSH 4.1 $Elements block.");
    }
    if (static_cast<int64_t>(out.elem_tags.size()) + n_in > max_elems) {
      return set_gmsh_err(out, PHX_MC_IO_ERR_LIMIT, "Gmsh element count exceeds maximum_cells.");
    }
    phx_mc_gmsh_elem_block_row blk{};
    blk.entity_dim = edim;
    blk.entity_tag = etag;
    blk.phys_tag = 0;
    blk.elem_type = etype;
    blk.node_count_per_elem = info.node_count;
    blk.elem_offset = static_cast<int64_t>(out.elem_tags.size());
    blk.elem_count = n_in;
    blk.node_offset = static_cast<int64_t>(out.elem_nodes.size());
    out.elem_blocks.push_back(blk);

    for (int64_t k = 0; k < n_in; ++k) {
      int64_t el_tag = 0;
      if (!cur.next_i64(el_tag)) {
        return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Truncated MSH 4.1 element row.");
      }
      out.elem_tags.push_back(el_tag);
      for (int32_t j = 0; j < info.node_count; ++j) {
        int64_t nid = 0;
        if (!cur.next_i64(nid)) {
          return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Truncated MSH 4.1 element nodes.");
        }
        out.elem_nodes.push_back(nid);
      }
    }
  }
  return true;
}

bool gmsh_parse_elements_msh2(const char* data, int64_t length, bool binary, bool big_endian,
                              int64_t max_elems, GmshResult& out) {
  out = GmshResult{};
  if (max_elems <= 0) {
    return set_gmsh_err(out, PHX_MC_IO_ERR_LIMIT, "Gmsh max_elems must be positive.");
  }
  int64_t pos = 0;
  std::string_view first_line;
  if (!read_nonempty_line(data, length, pos, first_line)) {
    return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Empty MSH 2.2 $Elements section.");
  }
  int64_t n_elems = 0;
  if (!phx::mc::codec::detail::parse_int64_strict(first_line, n_elems) || n_elems < 0) {
    return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Malformed MSH 2.2 $Elements count.");
  }
  if (n_elems > max_elems) {
    return set_gmsh_err(out, PHX_MC_IO_ERR_LIMIT, "Gmsh MSH 2.2 element count exceeds limit.");
  }

  struct GroupBuf {
    Msh2GroupKey key;
    int32_t node_count = 0;
    std::vector<int64_t> tags;
    std::vector<int64_t> nodes;
  };
  std::vector<GroupBuf> groups;
  FlatHashMap<Msh2GroupKey, std::size_t, Msh2GroupKeyHash> group_map;

  auto push_row = [&](const Msh2GroupKey& key, int32_t nc, int64_t el_tag,
                      const std::vector<int64_t>& row_nodes) {
    auto it = group_map.find(key);
    std::size_t gidx = 0;
    if (it == group_map.end()) {
      gidx = groups.size();
      group_map.emplace(key, gidx);
      groups.push_back(GroupBuf{key, nc, {}, {}});
    } else {
      gidx = it->second;
    }
    groups[gidx].tags.push_back(el_tag);
    groups[gidx].nodes.insert(groups[gidx].nodes.end(), row_nodes.begin(), row_nodes.end());
  };

  std::vector<int64_t> row_nodes;
  if (binary) {
    int64_t read_so_far = 0;
    while (read_so_far < n_elems) {
      if (length - pos < 12) {
        return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED,
                            "Truncated binary MSH 2.2 $Elements header.");
      }
      const int32_t etype = read_endian<int32_t>(data + pos + 0, big_endian);
      const int32_t n_in = read_endian<int32_t>(data + pos + 4, big_endian);
      const int32_t n_tags = read_endian<int32_t>(data + pos + 8, big_endian);
      pos += 12;
      if (n_in <= 0 || n_tags < 0 || read_so_far + n_in > n_elems) {
        return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Invalid binary MSH 2.2 element block.");
      }
      const GmshElemInfo info = lookup_gmsh_element(etype);
      if (info.node_count < 0) {
        return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED,
                            "Unsupported Gmsh element type ID " + std::to_string(etype) + ".");
      }
      int64_t stride = 0;
      int64_t count_ints = 0;
      int64_t block_bytes = 0;
      if (!checked_add_i64(static_cast<int64_t>(1) + n_tags, info.node_count, stride) ||
          !checked_mul_i64(n_in, stride, count_ints) ||
          !checked_mul_i64(count_ints, 4, block_bytes) || block_bytes > length - pos) {
        return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED,
                            "Truncated binary MSH 2.2 $Elements block.");
      }
      row_nodes.resize(static_cast<std::size_t>(info.node_count));
      for (int32_t r = 0; r < n_in; ++r) {
        const char* rp = data + pos + static_cast<int64_t>(r) * stride * 4;
        const int64_t el_tag = static_cast<int64_t>(read_endian<int32_t>(rp, big_endian));
        const int32_t ptag = (n_tags >= 1) ? read_endian<int32_t>(rp + 4, big_endian) : 0;
        const int32_t etag = (n_tags >= 2) ? read_endian<int32_t>(rp + 8, big_endian) : 1;
        for (int32_t j = 0; j < info.node_count; ++j) {
          row_nodes[static_cast<std::size_t>(j)] =
              static_cast<int64_t>(read_endian<int32_t>(rp + (1 + n_tags + j) * 4, big_endian));
        }
        const Msh2GroupKey key{info.dim, etag, ptag > 0 ? ptag : 0, etype};
        push_row(key, info.node_count, el_tag, row_nodes);
      }
      pos += block_bytes;
      read_so_far += n_in;
    }
  } else {
    if (!is_valid_ascii(data, length)) {
      return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Gmsh ASCII MSH 2.2 $Elements non-ASCII.");
    }
    int64_t min_bytes = 0;
    if (!checked_mul_i64(n_elems, 6, min_bytes) || min_bytes > length - pos) {
      return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "MSH 2.2 $Elements line count mismatch.");
    }
    std::vector<int64_t> line_ints;
    for (int64_t r = 0; r < n_elems; ++r) {
      std::string_view line;
      if (!read_nonempty_line(data, length, pos, line)) {
        return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "MSH 2.2 $Elements line count mismatch.");
      }
      AsciiTokenCursor lc(line.data(), static_cast<int64_t>(line.size()));
      line_ints.clear();
      int64_t val = 0;
      while (lc.next_i64(val)) {
        line_ints.push_back(val);
      }
      if (line_ints.size() < 3U) {
        return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Malformed MSH 2.2 element line.");
      }
      const int64_t el_tag = line_ints[0];
      const int32_t etype = static_cast<int32_t>(line_ints[1]);
      const int64_t n_tags = line_ints[2];
      if (n_tags < 0 || static_cast<int64_t>(line_ints.size()) < 3 + n_tags) {
        return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Malformed MSH 2.2 element tags.");
      }
      const GmshElemInfo info = lookup_gmsh_element(etype);
      if (info.node_count < 0) {
        return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED,
                            "Unsupported Gmsh element type ID " + std::to_string(etype) + ".");
      }
      const int64_t actual_nodes = static_cast<int64_t>(line_ints.size()) - (3 + n_tags);
      if (actual_nodes != info.node_count) {
        return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "MSH 2.2 element node count mismatch.");
      }
      const int32_t ptag = (n_tags >= 1) ? static_cast<int32_t>(line_ints[3]) : 0;
      const int32_t etag = (n_tags >= 2) ? static_cast<int32_t>(line_ints[4]) : 1;
      row_nodes.assign(line_ints.begin() + (3 + n_tags), line_ints.end());
      const Msh2GroupKey key{info.dim, etag, ptag > 0 ? ptag : 0, etype};
      push_row(key, info.node_count, el_tag, row_nodes);
    }
    std::string_view extra_line;
    if (read_nonempty_line(data, length, pos, extra_line)) {
      return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "MSH 2.2 $Elements line count mismatch.");
    }
  }

  out.elem_blocks.reserve(groups.size());
  for (const GroupBuf& g : groups) {
    phx_mc_gmsh_elem_block_row blk{};
    blk.entity_dim = g.key.dim;
    blk.entity_tag = g.key.etag;
    blk.phys_tag = g.key.ptag;
    blk.elem_type = g.key.etype;
    blk.node_count_per_elem = g.node_count;
    blk.elem_offset = static_cast<int64_t>(out.elem_tags.size());
    blk.elem_count = static_cast<int64_t>(g.tags.size());
    blk.node_offset = static_cast<int64_t>(out.elem_nodes.size());
    out.elem_blocks.push_back(blk);
    out.elem_tags.insert(out.elem_tags.end(), g.tags.begin(), g.tags.end());
    out.elem_nodes.insert(out.elem_nodes.end(), g.nodes.begin(), g.nodes.end());
  }
  return true;
}

bool gmsh_parse_entities_msh4(const char* data, int64_t length, bool binary, bool big_endian,
                              GmshResult& out) {
  out = GmshResult{};
  const GradualNearestScope fp_mode;
  if (!fp_mode.established()) {
    return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Failed to establish binary64 mode.");
  }

  if (binary) {
    if (length < 32) {
      return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Truncated binary MSH 4.1 $Entities.");
    }
    int64_t pos = 0;
    const uint64_t counts[4] = {
        read_endian<uint64_t>(data + 0, big_endian),
        read_endian<uint64_t>(data + 8, big_endian),
        read_endian<uint64_t>(data + 16, big_endian),
        read_endian<uint64_t>(data + 24, big_endian),
    };
    pos = 32;
    uint64_t min_bytes = 0;
    uint64_t b0 = 0;
    uint64_t b1 = 0;
    uint64_t b2 = 0;
    uint64_t b3 = 0;
    if (!checked_mul_u64(counts[0], 36ULL, b0) || !checked_mul_u64(counts[1], 68ULL, b1) ||
        !checked_mul_u64(counts[2], 68ULL, b2) || !checked_mul_u64(counts[3], 68ULL, b3) ||
        !checked_add_u64(b0, b1, min_bytes) || !checked_add_u64(min_bytes, b2, min_bytes) ||
        !checked_add_u64(min_bytes, b3, min_bytes) ||
        min_bytes > static_cast<uint64_t>(length - pos)) {
      return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Truncated binary MSH 4.1 $Entities.");
    }
    out.entities.reserve(static_cast<std::size_t>(counts[0] + counts[1] + counts[2] + counts[3]));

    for (uint64_t i = 0; i < counts[0]; ++i) {
      if (length - pos < 36) {
        return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Truncated MSH 4.1 point entity.");
      }
      phx_mc_gmsh_entity_row row{};
      row.dimension = 0;
      row.tag = read_endian<int32_t>(data + pos, big_endian);
      for (int a = 0; a < 3; ++a) {
        const double c = read_endian<double>(data + pos + 4 + a * 8, big_endian);
        if (!std::isfinite(c)) {
          return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED,
                              "Binary MSH 4.1 $Entities contains non-finite coordinates.");
        }
        row.bounds_min[a] = c;
        row.bounds_max[a] = c;
      }
      const uint64_t n_phys = read_endian<uint64_t>(data + pos + 28, big_endian);
      pos += 36;
      uint64_t pbytes = 0;
      if (!checked_mul_u64(n_phys, 4ULL, pbytes) || pbytes > static_cast<uint64_t>(length - pos)) {
        return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Truncated MSH 4.1 entity phys tags.");
      }
      row.phys_offset = static_cast<int64_t>(out.phys_tags.size());
      row.phys_count = static_cast<int64_t>(n_phys);
      for (uint64_t k = 0; k < n_phys; ++k) {
        out.phys_tags.push_back(read_endian<int32_t>(data + pos + k * 4U, big_endian));
      }
      pos += static_cast<int64_t>(pbytes);
      row.bnd_offset = static_cast<int64_t>(out.bnd_tags.size());
      row.bnd_count = 0;
      out.entities.push_back(row);
    }

    for (int32_t dim = 1; dim <= 3; ++dim) {
      for (uint64_t i = 0; i < counts[dim]; ++i) {
        if (length - pos < 60) {
          return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Truncated MSH 4.1 entity.");
        }
        phx_mc_gmsh_entity_row row{};
        row.dimension = dim;
        row.tag = read_endian<int32_t>(data + pos, big_endian);
        for (int a = 0; a < 3; ++a) {
          const double bmin = read_endian<double>(data + pos + 4 + a * 8, big_endian);
          const double bmax = read_endian<double>(data + pos + 28 + a * 8, big_endian);
          if (!std::isfinite(bmin) || !std::isfinite(bmax)) {
            return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED,
                                "Binary MSH 4.1 $Entities contains non-finite bounds.");
          }
          row.bounds_min[a] = bmin;
          row.bounds_max[a] = bmax;
        }
        const uint64_t n_phys = read_endian<uint64_t>(data + pos + 52, big_endian);
        pos += 60;
        uint64_t pbytes = 0;
        if (!checked_mul_u64(n_phys, 4ULL, pbytes) ||
            pbytes > static_cast<uint64_t>(length - pos)) {
          return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Truncated MSH 4.1 entity phys tags.");
        }
        row.phys_offset = static_cast<int64_t>(out.phys_tags.size());
        row.phys_count = static_cast<int64_t>(n_phys);
        for (uint64_t k = 0; k < n_phys; ++k) {
          out.phys_tags.push_back(read_endian<int32_t>(data + pos + k * 4U, big_endian));
        }
        pos += static_cast<int64_t>(pbytes);
        if (length - pos < 8) {
          return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Truncated MSH 4.1 entity bnd count.");
        }
        const uint64_t n_bnd = read_endian<uint64_t>(data + pos, big_endian);
        pos += 8;
        uint64_t bbytes = 0;
        if (!checked_mul_u64(n_bnd, 4ULL, bbytes) || bbytes > static_cast<uint64_t>(length - pos)) {
          return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Truncated MSH 4.1 entity bnd tags.");
        }
        row.bnd_offset = static_cast<int64_t>(out.bnd_tags.size());
        row.bnd_count = static_cast<int64_t>(n_bnd);
        for (uint64_t k = 0; k < n_bnd; ++k) {
          out.bnd_tags.push_back(read_endian<int32_t>(data + pos + k * 4U, big_endian));
        }
        pos += static_cast<int64_t>(bbytes);
        out.entities.push_back(row);
      }
    }
    return true;
  }

  // ASCII MSH 4.1 $Entities
  if (!is_valid_ascii(data, length)) {
    return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Gmsh ASCII $Entities contains non-ASCII.");
  }
  AsciiTokenCursor cur(data, length);
  int64_t counts[4] = {0, 0, 0, 0};
  for (int i = 0; i < 4; ++i) {
    if (!cur.next_i64(counts[i]) || counts[i] < 0) {
      return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "$Entities header is incomplete.");
    }
  }
  int64_t total_ents = 0;
  for (int i = 0; i < 4; ++i) {
    if (!checked_add_i64(total_ents, counts[i], total_ents)) {
      return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "$Entities count overflow.");
    }
  }
  if (total_ents > cur.remaining()) {
    return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "$Entities count exceeds payload.");
  }
  out.entities.reserve(static_cast<std::size_t>(total_ents));

  for (int64_t i = 0; i < counts[0]; ++i) {
    phx_mc_gmsh_entity_row row{};
    row.dimension = 0;
    int64_t n_phys = 0;
    if (!cur.next_i32(row.tag) || !cur.next_double(row.bounds_min[0]) ||
        !cur.next_double(row.bounds_min[1]) || !cur.next_double(row.bounds_min[2]) ||
        !std::isfinite(row.bounds_min[0]) || !std::isfinite(row.bounds_min[1]) ||
        !std::isfinite(row.bounds_min[2]) || !cur.next_i64(n_phys) || n_phys < 0 ||
        n_phys > cur.remaining()) {
      return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Malformed MSH 4.1 point entity.");
    }
    for (int a = 0; a < 3; ++a)
      row.bounds_max[a] = row.bounds_min[a];
    row.phys_offset = static_cast<int64_t>(out.phys_tags.size());
    row.phys_count = n_phys;
    for (int64_t k = 0; k < n_phys; ++k) {
      int32_t pt = 0;
      if (!cur.next_i32(pt)) {
        return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Truncated MSH 4.1 entity phys tags.");
      }
      out.phys_tags.push_back(pt);
    }
    row.bnd_offset = static_cast<int64_t>(out.bnd_tags.size());
    row.bnd_count = 0;
    out.entities.push_back(row);
  }

  for (int32_t dim = 1; dim <= 3; ++dim) {
    for (int64_t i = 0; i < counts[dim]; ++i) {
      phx_mc_gmsh_entity_row row{};
      row.dimension = dim;
      int64_t n_phys = 0;
      if (!cur.next_i32(row.tag) || !cur.next_double(row.bounds_min[0]) ||
          !cur.next_double(row.bounds_min[1]) || !cur.next_double(row.bounds_min[2]) ||
          !cur.next_double(row.bounds_max[0]) || !cur.next_double(row.bounds_max[1]) ||
          !cur.next_double(row.bounds_max[2]) || !std::isfinite(row.bounds_min[0]) ||
          !std::isfinite(row.bounds_min[1]) || !std::isfinite(row.bounds_min[2]) ||
          !std::isfinite(row.bounds_max[0]) || !std::isfinite(row.bounds_max[1]) ||
          !std::isfinite(row.bounds_max[2]) || !cur.next_i64(n_phys) || n_phys < 0 ||
          n_phys > cur.remaining()) {
        return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Malformed MSH 4.1 entity.");
      }
      row.phys_offset = static_cast<int64_t>(out.phys_tags.size());
      row.phys_count = n_phys;
      for (int64_t k = 0; k < n_phys; ++k) {
        int32_t pt = 0;
        if (!cur.next_i32(pt)) {
          return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Truncated MSH 4.1 entity phys tags.");
        }
        out.phys_tags.push_back(pt);
      }
      int64_t n_bnd = 0;
      if (!cur.next_i64(n_bnd) || n_bnd < 0 || n_bnd > cur.remaining()) {
        return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Malformed MSH 4.1 entity bnd count.");
      }
      row.bnd_offset = static_cast<int64_t>(out.bnd_tags.size());
      row.bnd_count = n_bnd;
      for (int64_t k = 0; k < n_bnd; ++k) {
        int32_t bt = 0;
        if (!cur.next_i32(bt)) {
          return set_gmsh_err(out, PHX_MC_IO_ERR_MALFORMED, "Truncated MSH 4.1 entity bnd tags.");
        }
        out.bnd_tags.push_back(bt);
      }
      out.entities.push_back(row);
    }
  }
  return true;
}

}  // namespace phx::mc::mesh_io
