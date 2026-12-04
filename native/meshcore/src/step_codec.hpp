// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Zero-copy streaming ISO 10303-21 (STEP Part-21: AP203/AP214/AP242) lexer,
// iterative non-recursive parser, SoA arena representation, reference-graph
// validator, and packed topology/geometry extraction helpers.
#pragma once

#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "cad_codec_parse.hpp"

namespace phx::mc::codec {

inline constexpr uint32_t kInvalidIndex = std::numeric_limits<uint32_t>::max();

enum class StepSchemaKind : uint8_t {
  kUnknown = 0,
  kAp203,
  kAp214,
  kAp242,
};

enum class StepValueKind : uint8_t {
  kNull = 0,  // $
  kDerived,   // *
  kInt,       // signed 64-bit integer literal
  kReal,      // IEEE-754 binary64 real literal (raw_span keeps exact decimal)
  kString,    // '...' literal (raw_span keeps exact quoted literal)
  kEnum,      // .NAME. literal (type_name_id holds interned uppercase NAME)
  kRef,       // #id entity instance reference (int_val holds positive id)
  kList,      // (...) list; children in values[child_offset .. +child_count)
  kTyped,     // TYPE_NAME(val); inner value at values[child_offset]
  kBinary,    // "hex" binary literal (raw_span keeps exact quoted literal)
};

// Compact POD value stored in StepDocument::values.
struct StepValue {
  int64_t int_val = 0;
  double real_val = 0.0;
  Span raw_span{};
  uint32_t child_offset = 0;
  uint32_t child_count = 0;
  uint32_t type_name_id = kInvalidIndex;
  StepValueKind kind = StepValueKind::kNull;

  constexpr int64_t ref_id() const noexcept { return int_val; }
};
static_assert(std::is_trivially_copyable_v<StepValue>);

// One simple entity record or one partial entity of a complex instance.
struct StepEntityPart {
  uint32_t type_name_id = kInvalidIndex;
  uint32_t arg_offset = 0;
  uint32_t arg_count = 0;
};
static_assert(std::is_trivially_copyable_v<StepEntityPart>);

// One DATA-section entity instance (#id = ...;).
struct StepEntity {
  int64_t id = 0;
  uint32_t part_offset = 0;
  uint32_t part_count = 0;
  uint32_t is_complex = 0;
  uint32_t byte_offset = 0;
};
static_assert(std::is_trivially_copyable_v<StepEntity>);

struct StepHeaderInfo {
  StepSchemaKind schema = StepSchemaKind::kUnknown;
  std::string schema_name;
  std::vector<std::string> file_description;
  std::string implementation_level;
  std::string file_name;
  std::string time_stamp;
  bool has_file_description = false;
  bool has_file_name = false;
  bool has_file_schema = false;
};

enum class StepErrorKind : uint8_t {
  kNone = 0,
  kInvalidInput,
  kMalformedSyntax,
  kMalformedNumber,
  kUnterminatedComment,
  kUnterminatedString,
  kInvalidStringEscape,
  kInvalidEntityId,
  kDuplicateEntityId,
  kDuplicateComplexPart,
  kDanglingReference,
  kCyclicReference,
  kUnsupportedMultipleDataSections,
  kTrailingContent,
};

struct StepParseError {
  StepErrorKind kind = StepErrorKind::kNone;
  int64_t entity_id = 0;
  uint32_t byte_offset = 0;
  std::vector<int64_t> ref_chain;
  std::string message;

  void clear() {
    kind = StepErrorKind::kNone;
    entity_id = 0;
    byte_offset = 0;
    ref_chain.clear();
    message.clear();
  }
};

struct StepParseOptions {
  bool validate_graph = true;
};

// Open-addressing hash slot mapping positive STEP entity IDs to row indices.
struct StepIdSlot {
  int64_t id = 0;
  uint32_t row = kInvalidIndex;
};
static_assert(std::is_trivially_copyable_v<StepIdSlot>);

// Compact SoA arena representation of a parsed STEP Part-21 exchange file.
// Raw byte spans refer into [source_data, source_data + source_length), which
// remains caller-owned and must outlive span slicing operations.
struct StepDocument {
  const char* source_data = nullptr;
  uint32_t source_length = 0;

  // Canonical uppercase ASCII interned type / enum names.
  std::vector<std::string> type_names;
  // Open-addressing hash table over type_names (kInvalidIndex = empty).
  std::vector<uint32_t> type_table;

  // Flat arenas for values, entity parts, header records, and entities.
  std::vector<StepValue> values;
  std::vector<StepEntityPart> header_records;
  std::vector<StepEntityPart> parts;
  std::vector<StepEntity> entities;

  // Open-addressing hash table mapping entity_id -> row index in `entities`.
  std::vector<StepIdSlot> id_table;

  // Validated CSR outgoing reference edges indexed by entity row
  // (populated when StepParseOptions::validate_graph is true).
  std::vector<uint32_t> ref_offsets;
  std::vector<uint32_t> ref_target_rows;
  uint32_t max_ref_depth = 0;

  StepHeaderInfo header;

  void clear();

  std::string_view slice(Span span) const noexcept {
    if (source_data == nullptr || span.offset > source_length ||
        span.length > source_length - span.offset) {
      return {};
    }
    return span.slice(source_data);
  }

  // O(1) entity row lookup by positive STEP #id. Returns kInvalidIndex if absent.
  uint32_t find_entity(int64_t entity_id) const noexcept;

  // O(1) interned type/enum ID lookup (case-insensitive ASCII).
  // Returns kInvalidIndex if absent.
  uint32_t find_type_id(std::string_view ascii_name) const noexcept;
};

// Parse and (optionally) validate a STEP Part-21 exchange file directly from
// caller-owned bytes without per-token string allocations or recursion.
bool parse_step(const char* data, int64_t length, StepDocument& out, StepParseError& error,
                StepParseOptions options = {});

// Decode a Part-21 quoted string literal ('...' with '' doubling and
// \\, \X2\...\X0\, \X4\...\X0\, \X\HH, \S\c, \P[A-I]\ directives) to UTF-8.
bool decode_step_string(std::string_view raw_quoted, std::string& decoded,
                        std::string& error_message);

struct StepTypeCount {
  uint32_t type_name_id = kInvalidIndex;
  uint32_t count = 0;
};

// Count occurrences of each entity part type name in DATA (sorted by type_name_id).
std::vector<StepTypeCount> count_entities_by_type(const StepDocument& doc);

// Count DATA entities containing a part with the given ASCII type name.
uint32_t count_entities_of_type(const StepDocument& doc, std::string_view type_name) noexcept;

// CSR outgoing reference graph indexed by entity row [0 .. doc.entities.size()).
struct StepCsrGraph {
  std::vector<uint32_t> offsets;  // size = doc.entities.size() + 1
  std::vector<uint32_t>
      target_rows;  // row index in doc.entities (or kInvalidIndex if unvalidated dangling)
  std::vector<int64_t> target_ids;  // positive STEP #id of each target
};

StepCsrGraph extract_reference_graph(const StepDocument& doc);

// Packed SoA bulk extraction tables for the high-volume STEP B-Rep entities.
struct StepPackedPoints {
  std::vector<int64_t> entity_ids;
  std::vector<double> coords;     // 3 * count (z = 0.0 for 2D points)
  std::vector<Span> coord_spans;  // 3 * count (empty span for absent z in 2D)
  std::vector<uint8_t> dims;      // 2 or 3 per entry
};

struct StepPackedVectors {
  std::vector<int64_t> entity_ids;
  std::vector<int64_t> direction_refs;
  std::vector<double> magnitudes;
  std::vector<Span> magnitude_spans;
};

struct StepPackedVertices {
  std::vector<int64_t> entity_ids;
  std::vector<int64_t> point_refs;
};

struct StepPackedEdges {
  std::vector<int64_t> entity_ids;
  std::vector<int64_t> start_vertex_refs;
  std::vector<int64_t> end_vertex_refs;
  std::vector<int64_t> curve_refs;
  std::vector<uint8_t> same_sense;
};

struct StepPackedFaces {
  std::vector<int64_t> entity_ids;
  std::vector<uint32_t> bound_offsets;  // CSR offsets into bound_refs, size = count + 1
  std::vector<int64_t> bound_refs;
  std::vector<int64_t> surface_refs;
  std::vector<uint8_t> same_sense;
};

struct StepPackedShells {
  std::vector<int64_t> entity_ids;
  std::vector<uint32_t> face_offsets;  // CSR offsets into face_refs, size = count + 1
  std::vector<int64_t> face_refs;
};

struct StepPackedSolids {
  std::vector<int64_t> entity_ids;
  std::vector<int64_t> outer_shell_refs;
};

struct StepPackedTopology {
  StepPackedPoints cartesian_points;
  StepPackedPoints directions;
  StepPackedVectors vectors;
  StepPackedVertices vertex_points;
  StepPackedEdges edge_curves;
  StepPackedFaces advanced_faces;
  StepPackedShells closed_shells;
  StepPackedSolids manifold_solid_breps;

  void clear();
};

// Extract packed SoA tables for CARTESIAN_POINT, DIRECTION, VECTOR,
// VERTEX_POINT, EDGE_CURVE, ADVANCED_FACE, CLOSED_SHELL, MANIFOLD_SOLID_BREP.
// Fails closed if any simple entity of those types violates its parameter schema.
bool extract_packed_topology(const StepDocument& doc, StepPackedTopology& out,
                             StepParseError* error = nullptr);

struct StepBulkPoints {
  std::vector<int64_t> entity_ids;
  std::vector<double> coords;  // 3 * count
  std::vector<uint8_t> dims;   // 2 or 3 per point
};

// Bulk-extract Cartesian 2D/3D coordinates for CARTESIAN_POINT, DIRECTION,
// CARTESIAN_POINT_LIST_3D, or COORDINATES_LIST without AST object hydration.
// Returns PHX_MC_OK, PHX_MC_INVALID_ARGUMENT (unknown type), or PHX_MC_INVALID_INPUT.
int32_t extract_step_cartesian_points(const StepDocument& doc, std::string_view entity_type_name,
                                      StepBulkPoints& out);

struct StepBulkIntLists {
  std::vector<int64_t> entity_ids;
  std::vector<int64_t> entity_offsets;  // size = entity_ids.size() + 1
  std::vector<int64_t> list_offsets;    // size = list_count + 1
  std::vector<int64_t> values;
};

// Bulk-extract 1D or 2D integer (value_mode == 0) or #ref (value_mode == 1)
// lists from argument `arg_index` of every STEP entity part matching
// `entity_type_name` (simple or complex).
int32_t extract_step_entity_int_lists(const StepDocument& doc, std::string_view entity_type_name,
                                      int32_t arg_index, int32_t value_mode, StepBulkIntLists& out);

}  // namespace phx::mc::codec
