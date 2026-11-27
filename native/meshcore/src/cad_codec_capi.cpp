// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// C-ABI adapter for native zero-copy streaming STEP Part-21 and IGES 5.3 codecs.

#include <cstring>
#include <memory>

#include "capi_guard.hpp"
#include "floating_point_mode.hpp"
#include "iges_codec.hpp"
#include "phydrax_meshcore.h"
#include "step_codec.hpp"

struct phx_mc_step_doc {
  phx::mc::codec::StepDocument doc;
  phx::mc::codec::StepParseError err;
  bool ok = false;
};

struct phx_mc_iges_doc {
  phx::mc::codec::IgesDocument doc;
  phx::mc::codec::IgesParseError err;
  bool ok = false;
};

extern "C" {

int32_t phx_mc_step_parse(const char* data, int64_t length, int32_t validate_graph,
                          phx_mc_step_doc** out_doc, phx_mc_step_summary* summary) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_doc != nullptr) *out_doc = nullptr;
    if (summary == nullptr) return PHX_MC_INVALID_ARGUMENT;
    std::memset(summary, 0, sizeof(*summary));
    if (length < 0 || (length > 0 && data == nullptr)) return PHX_MC_INVALID_ARGUMENT;

    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;

    auto handle = std::make_unique<phx_mc_step_doc>();
    phx::mc::codec::StepParseOptions opts{};
    opts.validate_graph = (validate_graph != 0);
    handle->ok = phx::mc::codec::parse_step(data, length, handle->doc, handle->err, opts);

    summary->schema = static_cast<int32_t>(handle->doc.header.schema);
    summary->error_kind = static_cast<int32_t>(handle->err.kind);
    summary->error_entity_id = handle->err.entity_id;
    summary->error_byte_offset = handle->err.byte_offset;
    summary->max_ref_depth = handle->doc.max_ref_depth;
    summary->entity_count = static_cast<int64_t>(handle->doc.entities.size());
    summary->part_count = static_cast<int64_t>(handle->doc.parts.size());
    summary->header_record_count = static_cast<int64_t>(handle->doc.header_records.size());
    summary->value_count = static_cast<int64_t>(handle->doc.values.size());
    summary->type_name_count = static_cast<int64_t>(handle->doc.type_names.size());
    summary->ref_edge_count = static_cast<int64_t>(handle->doc.ref_target_rows.size());
    summary->error_chain_length = static_cast<int64_t>(handle->err.ref_chain.size());
    summary->error_message_length = static_cast<int64_t>(handle->err.message.size());

    const bool ok = handle->ok;
    if (out_doc != nullptr) {
      *out_doc = handle.release();
    }
    return ok ? PHX_MC_OK : PHX_MC_INVALID_INPUT;
  });
}

int32_t phx_mc_step_error_detail(const phx_mc_step_doc* doc, int64_t chain_capacity,
                                 int64_t* chain, int64_t message_capacity, char* message) {
  return phx::mc::guarded([&]() -> int32_t {
    if (doc == nullptr || chain_capacity < 0 || message_capacity < 0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const int64_t chain_len = static_cast<int64_t>(doc->err.ref_chain.size());
    const int64_t msg_len = static_cast<int64_t>(doc->err.message.size());
    if (chain_capacity < chain_len || message_capacity < msg_len) {
      return PHX_MC_CAPACITY_EXCEEDED;
    }
    if ((chain_len > 0 && chain == nullptr) || (msg_len > 0 && message == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (chain_len > 0) {
      std::memcpy(chain, doc->err.ref_chain.data(),
                  static_cast<std::size_t>(chain_len) * sizeof(int64_t));
    }
    if (msg_len > 0) {
      std::memcpy(message, doc->err.message.data(), static_cast<std::size_t>(msg_len));
    }
    return PHX_MC_OK;
  });
}

int32_t phx_mc_step_export_type_names(const phx_mc_step_doc* doc, int64_t offset_capacity,
                                      int64_t* offsets, int64_t byte_capacity, char* bytes,
                                      int64_t* total_bytes) {
  return phx::mc::guarded([&]() -> int32_t {
    if (doc == nullptr || total_bytes == nullptr || offset_capacity < 0 || byte_capacity < 0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    int64_t sum = 0;
    for (const std::string& name : doc->doc.type_names) {
      sum += static_cast<int64_t>(name.size());
    }
    *total_bytes = sum;
    if (offset_capacity == 0 && offsets == nullptr && byte_capacity == 0 && bytes == nullptr) {
      return PHX_MC_OK;
    }
    const int64_t n = static_cast<int64_t>(doc->doc.type_names.size());
    if (offset_capacity < n + 1 || byte_capacity < sum) return PHX_MC_CAPACITY_EXCEEDED;
    if (offsets == nullptr || (sum > 0 && bytes == nullptr)) return PHX_MC_INVALID_ARGUMENT;
    int64_t pos = 0;
    for (int64_t i = 0; i < n; ++i) {
      offsets[i] = pos;
      const std::string& name = doc->doc.type_names[static_cast<std::size_t>(i)];
      if (!name.empty()) {
        std::memcpy(bytes + pos, name.data(), name.size());
        pos += static_cast<int64_t>(name.size());
      }
    }
    offsets[n] = pos;
    return PHX_MC_OK;
  });
}

int32_t phx_mc_step_export_ast(const phx_mc_step_doc* doc, int64_t entity_capacity,
                               phx_mc_step_entity_row* entities, int64_t part_capacity,
                               phx_mc_step_part_row* parts, int64_t header_capacity,
                               phx_mc_step_part_row* header, int64_t value_capacity,
                               phx_mc_step_value_row* values) {
  return phx::mc::guarded([&]() -> int32_t {
    if (doc == nullptr || !doc->ok) return PHX_MC_INVALID_ARGUMENT;
    const auto n_ent = static_cast<int64_t>(doc->doc.entities.size());
    const auto n_part = static_cast<int64_t>(doc->doc.parts.size());
    const auto n_hdr = static_cast<int64_t>(doc->doc.header_records.size());
    const auto n_val = static_cast<int64_t>(doc->doc.values.size());
    if (entity_capacity < n_ent || part_capacity < n_part || header_capacity < n_hdr ||
        value_capacity < n_val) {
      return PHX_MC_CAPACITY_EXCEEDED;
    }
    if ((n_ent > 0 && entities == nullptr) || (n_part > 0 && parts == nullptr) ||
        (n_hdr > 0 && header == nullptr) || (n_val > 0 && values == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int64_t i = 0; i < n_ent; ++i) {
      const auto& e = doc->doc.entities[static_cast<std::size_t>(i)];
      entities[i] = {e.id, e.part_offset, e.part_count, e.is_complex, e.byte_offset};
    }
    for (int64_t i = 0; i < n_part; ++i) {
      const auto& p = doc->doc.parts[static_cast<std::size_t>(i)];
      parts[i] = {p.type_name_id, p.arg_offset, p.arg_count};
    }
    for (int64_t i = 0; i < n_hdr; ++i) {
      const auto& h = doc->doc.header_records[static_cast<std::size_t>(i)];
      header[i] = {h.type_name_id, h.arg_offset, h.arg_count};
    }
    for (int64_t i = 0; i < n_val; ++i) {
      const auto& v = doc->doc.values[static_cast<std::size_t>(i)];
      values[i] = {v.int_val,        v.real_val,        v.raw_span.offset,
                   v.raw_span.length, v.child_offset,    v.child_count,
                   v.type_name_id,    static_cast<uint8_t>(v.kind),
                   {0, 0, 0}};
    }
    return PHX_MC_OK;
  });
}

int32_t phx_mc_step_packed_counts(const phx_mc_step_doc* doc, int64_t counts[10]) {
  return phx::mc::guarded([&]() -> int32_t {
    if (doc == nullptr || !doc->ok || counts == nullptr) return PHX_MC_INVALID_ARGUMENT;
    phx::mc::codec::StepPackedTopology packed;
    phx::mc::codec::StepParseError err;
    if (!phx::mc::codec::extract_packed_topology(doc->doc, packed, &err)) {
      return PHX_MC_INVALID_INPUT;
    }
    counts[0] = static_cast<int64_t>(packed.cartesian_points.entity_ids.size());
    counts[1] = static_cast<int64_t>(packed.directions.entity_ids.size());
    counts[2] = static_cast<int64_t>(packed.vectors.entity_ids.size());
    counts[3] = static_cast<int64_t>(packed.vertex_points.entity_ids.size());
    counts[4] = static_cast<int64_t>(packed.edge_curves.entity_ids.size());
    counts[5] = static_cast<int64_t>(packed.advanced_faces.entity_ids.size());
    counts[6] = static_cast<int64_t>(packed.advanced_faces.bound_refs.size());
    counts[7] = static_cast<int64_t>(packed.closed_shells.entity_ids.size());
    counts[8] = static_cast<int64_t>(packed.closed_shells.face_refs.size());
    counts[9] = static_cast<int64_t>(packed.manifold_solid_breps.entity_ids.size());
    return PHX_MC_OK;
  });
}

void phx_mc_step_free(phx_mc_step_doc* doc) { delete doc; }

int32_t phx_mc_iges_parse(const char* data, int64_t length, int32_t validate_graph,
                          phx_mc_iges_doc** out_doc, phx_mc_iges_summary* summary) {
  return phx::mc::guarded([&]() -> int32_t {
    if (out_doc != nullptr) *out_doc = nullptr;
    if (summary == nullptr) return PHX_MC_INVALID_ARGUMENT;
    std::memset(summary, 0, sizeof(*summary));
    if (length < 0 || (length > 0 && data == nullptr)) return PHX_MC_INVALID_ARGUMENT;

    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;

    auto handle = std::make_unique<phx_mc_iges_doc>();
    phx::mc::codec::IgesParseOptions opts{};
    opts.validate_graph = (validate_graph != 0);
    handle->ok = phx::mc::codec::parse_iges(data, length, handle->doc, handle->err, opts);

    summary->error_kind = static_cast<int32_t>(handle->err.kind);
    summary->error_de_pointer = handle->err.de_pointer;
    summary->error_line_number = handle->err.line_number;
    summary->unit_flag = handle->doc.global.unit_flag;
    summary->model_scale = handle->doc.global.model_scale;
    summary->min_resolution = handle->doc.global.min_resolution;
    summary->has_min_resolution = handle->doc.global.has_min_resolution ? 1 : 0;
    summary->param_delimiter = static_cast<uint8_t>(handle->doc.global.param_delimiter);
    summary->record_delimiter = static_cast<uint8_t>(handle->doc.global.record_delimiter);
    summary->entry_count = static_cast<int64_t>(handle->doc.entries.size());
    summary->param_count = static_cast<int64_t>(handle->doc.params.size());
    summary->arena_bytes = static_cast<int64_t>(handle->doc.param_arena.size());
    summary->global_param_offset = static_cast<int64_t>(handle->doc.global.param_offset);
    summary->global_param_count = static_cast<int64_t>(handle->doc.global.param_count);
    summary->ref_edge_count = static_cast<int64_t>(handle->doc.ref_target_rows.size());
    summary->error_chain_length = static_cast<int64_t>(handle->err.ref_chain.size());
    summary->error_message_length = static_cast<int64_t>(handle->err.message.size());

    const bool ok = handle->ok;
    if (out_doc != nullptr) {
      *out_doc = handle.release();
    }
    return ok ? PHX_MC_OK : PHX_MC_INVALID_INPUT;
  });
}

int32_t phx_mc_iges_error_detail(const phx_mc_iges_doc* doc, int64_t chain_capacity,
                                 int32_t* chain, int64_t message_capacity, char* message) {
  return phx::mc::guarded([&]() -> int32_t {
    if (doc == nullptr || chain_capacity < 0 || message_capacity < 0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const int64_t chain_len = static_cast<int64_t>(doc->err.ref_chain.size());
    const int64_t msg_len = static_cast<int64_t>(doc->err.message.size());
    if (chain_capacity < chain_len || message_capacity < msg_len) {
      return PHX_MC_CAPACITY_EXCEEDED;
    }
    if ((chain_len > 0 && chain == nullptr) || (msg_len > 0 && message == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (chain_len > 0) {
      std::memcpy(chain, doc->err.ref_chain.data(),
                  static_cast<std::size_t>(chain_len) * sizeof(int32_t));
    }
    if (msg_len > 0) {
      std::memcpy(message, doc->err.message.data(), static_cast<std::size_t>(msg_len));
    }
    return PHX_MC_OK;
  });
}

int32_t phx_mc_iges_export_ast(const phx_mc_iges_doc* doc, int64_t entry_capacity,
                               phx_mc_iges_entry_row* entries, int64_t param_capacity,
                               phx_mc_iges_param_row* params, int64_t arena_capacity, char* arena) {
  return phx::mc::guarded([&]() -> int32_t {
    if (doc == nullptr || !doc->ok) return PHX_MC_INVALID_ARGUMENT;
    const auto n_ent = static_cast<int64_t>(doc->doc.entries.size());
    const auto n_par = static_cast<int64_t>(doc->doc.params.size());
    const auto n_arena = static_cast<int64_t>(doc->doc.param_arena.size());
    if (entry_capacity < n_ent || param_capacity < n_par || arena_capacity < n_arena) {
      return PHX_MC_CAPACITY_EXCEEDED;
    }
    if ((n_ent > 0 && entries == nullptr) || (n_par > 0 && params == nullptr) ||
        (n_arena > 0 && arena == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    for (int64_t i = 0; i < n_ent; ++i) {
      const auto& e = doc->doc.entries[static_cast<std::size_t>(i)];
      phx_mc_iges_entry_row row{};
      row.de_pointer = e.de_pointer;
      row.entity_type = e.entity_type;
      row.param_data_ptr = e.param_data_ptr;
      row.structure_ptr = e.structure_ptr;
      row.transform_ptr = e.transform_ptr;
      row.form = e.form;
      row.param_line_count = e.param_line_count;
      row.status_number = e.status_number;
      row.param_offset = e.param_offset;
      row.param_count = e.param_count;
      row.subscript = e.subscript;
      std::memcpy(row.label, e.label, 9);
      entries[i] = row;
    }
    for (int64_t i = 0; i < n_par; ++i) {
      const auto& p = doc->doc.params[static_cast<std::size_t>(i)];
      params[i] = {p.int_val,         p.real_val, p.raw_span.offset,
                   p.raw_span.length, static_cast<uint8_t>(p.kind), {0, 0, 0}};
    }
    if (n_arena > 0) {
      std::memcpy(arena, doc->doc.param_arena.data(), static_cast<std::size_t>(n_arena));
    }
    return PHX_MC_OK;
  });
}

void phx_mc_iges_free(phx_mc_iges_doc* doc) { delete doc; }

}  // extern "C"
