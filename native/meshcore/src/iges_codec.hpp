// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Zero-copy streaming IGES 5.3 parser, Global/Directory/Parameter SoA arena,
// and iterative non-recursive reference-graph validator.
#pragma once

#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace phx::mc::codec {

#ifndef PHX_MC_CODEC_SPAN_DEFINED
#define PHX_MC_CODEC_SPAN_DEFINED
// Byte slice [offset, offset + length) into a caller-owned or document-owned
// contiguous ASCII buffer.
struct Span {
  uint32_t offset = 0;
  uint32_t length = 0;

  constexpr bool empty() const noexcept { return length == 0; }

  std::string_view slice(const char* buffer) const noexcept {
    if (length == 0 || buffer == nullptr) {
      return {};
    }
    return std::string_view(buffer + offset, length);
  }
};
static_assert(std::is_trivially_copyable_v<Span>);
#endif

enum class IgesParamKind : uint8_t {
  kEmpty = 0,
  kInt,
  kReal,
  kString,
};

// Compact POD parameter stored in IgesDocument::params.
// raw_span references IgesDocument::param_arena (preserving exact original
// decimal/Fortran-D text for Fraction reconstruction and exact Hollerith text).
struct IgesParam {
  int64_t int_val = 0;
  double real_val = 0.0;
  Span raw_span{};
  IgesParamKind kind = IgesParamKind::kEmpty;
};
static_assert(std::is_trivially_copyable_v<IgesParam>);

// One paired Directory Entry (DE) record (odd sequence number 1, 3, 5, ...).
// params[param_offset .. param_offset + param_count) holds P1..Pn (excluding
// the verified leading entity_type parameter P0).
struct IgesEntry {
  int32_t de_pointer = 0;
  int32_t entity_type = 0;
  int32_t param_data_ptr = 0;
  int32_t structure_ptr = 0;
  int32_t transform_ptr = 0;
  int32_t form = 0;
  int32_t param_line_count = 0;
  int32_t status_number = 0;
  int32_t color_number = 0;
  uint32_t param_offset = 0;
  uint32_t param_count = 0;
  char label[9] = {};
  int32_t subscript = 0;
};
static_assert(std::is_trivially_copyable_v<IgesEntry>);

// Decoded IGES 5.3 Global section fields (G1..G26).
// doc.params[param_offset .. param_offset + param_count) holds 0-based G1..Gk
// (index 12 = G13 model scale, 13 = G14 unit flag, 14 = G15 unit name,
// 18 = G19 minimum resolution).
struct IgesGlobalInfo {
  char param_delimiter = ',';
  char record_delimiter = ';';
  double model_scale = 1.0;
  int32_t unit_flag = 1;
  std::string unit_name;
  double min_resolution = 0.0;
  bool has_min_resolution = false;
  Span min_resolution_span{};
  uint32_t param_offset = 0;
  uint32_t param_count = 0;
};

enum class IgesErrorKind : uint8_t {
  kNone = 0,
  kInvalidInput,
  kNonAscii,
  kInvalidLineLength,
  kUnsupportedFormat,       // compressed ('C') or binary ('B') IGES
  kInvalidSection,
  kInvalidSectionOrder,
  kInvalidSequence,
  kMissingSection,
  kInvalidTermination,
  kTerminateCountMismatch,
  kMalformedGlobal,
  kMalformedDirectory,
  kBadParameterBackPointer,
  kEntityTypeMismatch,
  kMalformedParameterData,
  kTruncatedHollerith,
  kUnterminatedRecord,
  kInvalidDelimiter,
  kMalformedNumber,
  kDanglingReference,
  kCyclicReference,
};

struct IgesParseError {
  IgesErrorKind kind = IgesErrorKind::kNone;
  int32_t de_pointer = 0;
  uint32_t line_number = 0;
  std::vector<int32_t> ref_chain;
  std::string message;

  void clear() {
    kind = IgesErrorKind::kNone;
    de_pointer = 0;
    line_number = 0;
    ref_chain.clear();
    message.clear();
  }
};

struct IgesParseOptions {
  bool validate_graph = true;
};

struct IgesDocument {
  // Single contiguous reassembled text arena for Global (cols 1..72) and
  // per-DE Parameter Data (cols 1..64); all IgesParam::raw_span slice here.
  std::string param_arena;

  IgesGlobalInfo global;
  std::vector<IgesEntry> entries;
  std::vector<IgesParam> params;

  uint32_t start_line_count = 0;
  uint32_t global_line_count = 0;
  uint32_t directory_line_count = 0;
  uint32_t parameter_line_count = 0;
  uint32_t terminate_line_count = 0;

  // Validated CSR outgoing reference edges indexed by entry row [0..entries.size()).
  std::vector<uint32_t> ref_offsets;
  std::vector<uint32_t> ref_target_rows;

  void clear();

  std::string_view slice(Span span) const noexcept {
    if (span.offset > param_arena.size() ||
        span.length > param_arena.size() - span.offset) {
      return {};
    }
    return span.slice(param_arena.data());
  }

  // O(1) entry lookup by odd positive DE pointer (1, 3, 5, ...).
  const IgesEntry* find_entry(int32_t de_pointer) const noexcept {
    if (de_pointer <= 0 || (de_pointer & 1) == 0) {
      return nullptr;
    }
    const uint32_t row = static_cast<uint32_t>((de_pointer - 1) / 2);
    if (row >= entries.size()) {
      return nullptr;
    }
    return &entries[row];
  }
};

bool parse_iges(const char* data, int64_t length, IgesDocument& out,
                IgesParseError& error, IgesParseOptions options = {});

struct IgesTypeCount {
  int32_t entity_type = 0;
  uint32_t count = 0;
};

std::vector<IgesTypeCount> count_entries_by_type(const IgesDocument& doc);

struct IgesCsrGraph {
  std::vector<uint32_t> offsets;      // size = doc.entries.size() + 1
  std::vector<uint32_t> target_rows;
  std::vector<int32_t> target_de_pointers;
};

IgesCsrGraph extract_reference_graph(const IgesDocument& doc);

}  // namespace phx::mc::codec
