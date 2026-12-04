// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include "check.hpp"
#include "iges_codec.hpp"
#include "phx_cadcore.h"
#include "step_codec.hpp"

namespace {

using namespace phx::mc::codec;

// --------------------------------------------------------------- STEP tests

void test_step_schemas_and_values() {
  const std::string ap203 =
      "ISO-10303-21;\n"
      "HEADER;\n"
      "FILE_DESCRIPTION(('First line', 'Second line'),'2;1');\n"
      "FILE_NAME('part.stp','2026-01-01T00:00:00',(''),(''),'','','');\n"
      "FILE_SCHEMA(('CONFIG_CONTROL_DESIGN'));\n"
      "ENDSEC;\n"
      "DATA;\n"
      "/* leading comment\n"
      "   spanning multiple lines */\n"
      "#10 = CARTESIAN_POINT('origin''s pt', (1., -2.5E-03, +3.141592653589793));\n"
      "#20 = DIRECTION(/* inline */ 'z', (0.0, 0.0, 1.0));\n"
      "#30 = VECTOR('v', #20, 2.5);\n"
      "#40 = VERTEX_POINT('v0', #10);\n"
      "#50 = LINE('l', #10, #30);\n"
      "#60 = EDGE_CURVE('e', #40, #40, #50, .T.);\n"
      "#70 = UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(0.000125), $, 'ACC', \"0A1F\");\n"
      "#80 = ORIENTED_EDGE('', *, *, #60, .F.);\n"
      "#90 = EDGE_LOOP('', (#80));\n"
      "#100 = FACE_OUTER_BOUND('', #90, .T.);\n"
      "#110 = AXIS2_PLACEMENT_3D('', #10, #20, #20);\n"
      "#120 = PLANE('', #110);\n"
      "#130 = ADVANCED_FACE('f0', (#100), #120, .T.);\n"
      "#140 = CLOSED_SHELL('sh', (#130));\n"
      "#150 = MANIFOLD_SOLID_BREP('solid', #140);\n"
      "ENDSEC;\n"
      "END-ISO-10303-21;\n";

  StepDocument doc;
  StepParseError err;
  PHX_CHECK(parse_step(ap203.data(), static_cast<int64_t>(ap203.size()), doc, err));
  PHX_CHECK(err.kind == StepErrorKind::kNone);
  PHX_CHECK(doc.header.has_file_description);
  PHX_CHECK(doc.header.has_file_name);
  PHX_CHECK(doc.header.has_file_schema);
  PHX_CHECK(doc.header.schema == StepSchemaKind::kAp203);
  PHX_CHECK(doc.header.file_name == "part.stp");
  PHX_CHECK(doc.header.implementation_level == "2;1");
  PHX_CHECK(doc.header.file_description.size() == 2U);
  PHX_CHECK(doc.header.file_description[0] == "First line");
  PHX_CHECK(doc.header.file_description[1] == "Second line");
  PHX_CHECK(doc.entities.size() == 15U);

  // Verify exact raw_span and numeric parsing on #10.
  const uint32_t row10 = doc.find_entity(10);
  PHX_CHECK(row10 != kInvalidIndex);
  const StepEntityPart& p10 = doc.parts[doc.entities[row10].part_offset];
  PHX_CHECK(doc.type_names[p10.type_name_id] == "CARTESIAN_POINT");
  PHX_CHECK(p10.arg_count == 2U);
  const StepValue& name_val = doc.values[p10.arg_offset];
  PHX_CHECK(name_val.kind == StepValueKind::kString);
  std::string decoded;
  std::string dec_err;
  PHX_CHECK(decode_step_string(doc.slice(name_val.raw_span), decoded, dec_err));
  PHX_CHECK(decoded == "origin's pt");

  const StepValue& coord_list = doc.values[p10.arg_offset + 1U];
  PHX_CHECK(coord_list.kind == StepValueKind::kList);
  PHX_CHECK(coord_list.child_count == 3U);
  PHX_CHECK_NEAR(doc.values[coord_list.child_offset + 0U].real_val, 1.0, 0.0);
  PHX_CHECK(doc.slice(doc.values[coord_list.child_offset + 0U].raw_span) == "1.");
  PHX_CHECK_NEAR(doc.values[coord_list.child_offset + 1U].real_val, -0.0025, 1e-16);
  PHX_CHECK(doc.slice(doc.values[coord_list.child_offset + 1U].raw_span) == "-2.5E-03");
  PHX_CHECK_NEAR(doc.values[coord_list.child_offset + 2U].real_val, 3.141592653589793, 1e-15);

  // Verify typed parameter, $, *, and binary literal.
  const uint32_t row70 = doc.find_entity(70);
  PHX_CHECK(row70 != kInvalidIndex);
  const StepEntityPart& p70 = doc.parts[doc.entities[row70].part_offset];
  PHX_CHECK(p70.arg_count == 4U);
  const StepValue& typed_v = doc.values[p70.arg_offset];
  PHX_CHECK(typed_v.kind == StepValueKind::kTyped);
  PHX_CHECK(doc.type_names[typed_v.type_name_id] == "LENGTH_MEASURE");
  PHX_CHECK(doc.values[typed_v.child_offset].kind == StepValueKind::kReal);
  PHX_CHECK_NEAR(doc.values[typed_v.child_offset].real_val, 0.000125, 1e-18);
  PHX_CHECK(doc.slice(doc.values[typed_v.child_offset].raw_span) == "0.000125");
  PHX_CHECK(doc.values[p70.arg_offset + 1U].kind == StepValueKind::kNull);
  PHX_CHECK(doc.values[p70.arg_offset + 3U].kind == StepValueKind::kBinary);
  PHX_CHECK(doc.slice(doc.values[p70.arg_offset + 3U].raw_span) == "\"0A1F\"");

  const uint32_t row80 = doc.find_entity(80);
  const StepEntityPart& p80 = doc.parts[doc.entities[row80].part_offset];
  PHX_CHECK(doc.values[p80.arg_offset + 1U].kind == StepValueKind::kDerived);
  PHX_CHECK(doc.values[p80.arg_offset + 2U].kind == StepValueKind::kDerived);
  PHX_CHECK(doc.values[p80.arg_offset + 4U].kind == StepValueKind::kEnum);
  PHX_CHECK(doc.type_names[doc.values[p80.arg_offset + 4U].type_name_id] == "F");

  // Verify packed topology extraction and CSR graph.
  StepPackedTopology packed;
  PHX_CHECK(extract_packed_topology(doc, packed, &err));
  PHX_CHECK(packed.cartesian_points.entity_ids.size() == 1U);
  PHX_CHECK(packed.directions.entity_ids.size() == 1U);
  PHX_CHECK(packed.vectors.entity_ids.size() == 1U);
  PHX_CHECK(packed.vectors.direction_refs[0] == 20);
  PHX_CHECK_NEAR(packed.vectors.magnitudes[0], 2.5, 0.0);
  PHX_CHECK(packed.vertex_points.entity_ids.size() == 1U);
  PHX_CHECK(packed.vertex_points.point_refs[0] == 10);
  PHX_CHECK(packed.edge_curves.entity_ids.size() == 1U);
  PHX_CHECK(packed.edge_curves.same_sense[0] == 1U);
  PHX_CHECK(packed.advanced_faces.entity_ids.size() == 1U);
  PHX_CHECK(packed.advanced_faces.bound_refs.size() == 1U);
  PHX_CHECK(packed.advanced_faces.bound_refs[0] == 100);
  PHX_CHECK(packed.advanced_faces.surface_refs[0] == 120);
  PHX_CHECK(packed.closed_shells.entity_ids.size() == 1U);
  PHX_CHECK(packed.closed_shells.face_refs[0] == 130);
  PHX_CHECK(packed.manifold_solid_breps.entity_ids.size() == 1U);
  PHX_CHECK(packed.manifold_solid_breps.outer_shell_refs[0] == 140);

  const StepCsrGraph csr = extract_reference_graph(doc);
  PHX_CHECK(csr.offsets.size() == doc.entities.size() + 1U);
  const uint32_t row150 = doc.find_entity(150);
  PHX_CHECK(csr.offsets[row150 + 1U] - csr.offsets[row150] == 1U);
  PHX_CHECK(csr.target_ids[csr.offsets[row150]] == 140);

  // AP214, AP242, UNKNOWN schemas.
  auto check_schema = [](const char* schema_literal, StepSchemaKind expected) {
    const std::string s = std::string("ISO-10303-21;HEADER;FILE_SCHEMA(('") + schema_literal +
                          "'));ENDSEC;DATA;ENDSEC;END-ISO-10303-21;";
    StepDocument d;
    StepParseError e;
    PHX_CHECK(parse_step(s.data(), static_cast<int64_t>(s.size()), d, e));
    PHX_CHECK(d.header.schema == expected);
  };
  check_schema("AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }", StepSchemaKind::kAp214);
  check_schema("AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF { 1 0 10303 442 1 1 4 }",
               StepSchemaKind::kAp242);
  check_schema("CUSTOM_EXPERIMENTAL_SCHEMA", StepSchemaKind::kUnknown);
}

void test_step_complex_bspline_and_escapes() {
  const std::string bspline_step =
      "ISO-10303-21;\n"
      "HEADER;\n"
      "FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));\n"
      "ENDSEC;\n"
      "DATA;\n"
      "#1 = CARTESIAN_POINT('P\\\\0\\X2\\03B1\\X0\\\\X\\41\\S\\!\\PA\\', (0.0, 0.0, 0.0));\n"
      "#2 = CARTESIAN_POINT('', (1.0, 0.0, 0.0));\n"
      "#3 = CARTESIAN_POINT('', (1.0, 1.0, 0.0));\n"
      "#4 = CARTESIAN_POINT('', (0.0, 1.0, 0.0));\n"
      "#5 = (\n"
      "  BOUNDED_CURVE()\n"
      "  B_SPLINE_CURVE(3, (#1, #2, #3, #4), .UNSPECIFIED., .F., .F.)\n"
      "  B_SPLINE_CURVE_WITH_KNOTS((4, 4), (0.0, 1.0), .UNSPECIFIED.)\n"
      "  CURVE()\n"
      "  GEOMETRIC_REPRESENTATION_ITEM()\n"
      "  RATIONAL_B_SPLINE_CURVE((1.0, 0.7071067811865476, 0.7071067811865476, 1.0))\n"
      "  REPRESENTATION_ITEM('nurbs')\n"
      ");\n"
      "ENDSEC;\n"
      "END-ISO-10303-21;\n";

  StepDocument doc;
  StepParseError err;
  PHX_CHECK(parse_step(bspline_step.data(), static_cast<int64_t>(bspline_step.size()), doc, err));
  PHX_CHECK(doc.entities.size() == 5U);
  const uint32_t row5 = doc.find_entity(5);
  PHX_CHECK(row5 != kInvalidIndex);
  PHX_CHECK(doc.entities[row5].is_complex == 1U);
  PHX_CHECK(doc.entities[row5].part_count == 7U);
  PHX_CHECK(count_entities_of_type(doc, "RATIONAL_B_SPLINE_CURVE") == 1U);
  PHX_CHECK(count_entities_of_type(doc, "CARTESIAN_POINT") == 4U);

  // Verify escape decoding on #1: P \ 0 α (U+03B1 = 0xCE 0xB1) A ¡ (0x21+0x80=0xA1 -> 0xC2 0xA1)
  const StepEntityPart& p1 = doc.parts[doc.entities[doc.find_entity(1)].part_offset];
  std::string decoded;
  std::string dec_err;
  PHX_CHECK(decode_step_string(doc.slice(doc.values[p1.arg_offset].raw_span), decoded, dec_err));
  const std::string expected = std::string(
      "P\\0\xCE\xB1"
      "A\xC2\xA1");
  PHX_CHECK(decoded == expected);
}

void test_step_deep_nesting_non_recursive() {
  // Depth 4000 nested list — would blow out naive recursive parsers or stack.
  constexpr int kDepth = 4000;
  std::string src = "ISO-10303-21;HEADER;FILE_SCHEMA(('AP214'));ENDSEC;DATA;#1=FOO(";
  for (int i = 0; i < kDepth; ++i) {
    src.push_back('(');
  }
  src += "42";
  for (int i = 0; i < kDepth; ++i) {
    src.push_back(')');
  }
  src += ");ENDSEC;END-ISO-10303-21;";

  StepDocument doc;
  StepParseError err;
  PHX_CHECK(parse_step(src.data(), static_cast<int64_t>(src.size()), doc, err));
  PHX_CHECK(doc.entities.size() == 1U);
  const StepEntityPart& part = doc.parts[0];
  PHX_CHECK(part.arg_count == 1U);
  const StepValue* v = &doc.values[part.arg_offset];
  for (int i = 0; i < kDepth; ++i) {
    PHX_CHECK(v->kind == StepValueKind::kList);
    PHX_CHECK(v->child_count == 1U);
    v = &doc.values[v->child_offset];
  }
  PHX_CHECK(v->kind == StepValueKind::kInt);
  PHX_CHECK(v->int_val == 42);
}

void test_step_refusals() {
  auto expect_err = [](std::string_view src, StepErrorKind expected_kind) -> StepParseError {
    StepDocument doc;
    StepParseError err;
    const bool ok = parse_step(src.data(), static_cast<int64_t>(src.size()), doc, err);
    PHX_CHECK(!ok);
    PHX_CHECK(err.kind == expected_kind);
    return err;
  };

  // Dangling ref
  {
    const auto err = expect_err(
        "ISO-10303-21;HEADER;FILE_SCHEMA(('AP214'));ENDSEC;"
        "DATA;#1=A(#2);#2=B(#99);ENDSEC;END-ISO-10303-21;",
        StepErrorKind::kDanglingReference);
    PHX_CHECK(err.entity_id == 99);
    PHX_CHECK(err.ref_chain.size() == 3U);
    PHX_CHECK(err.ref_chain[0] == 1 && err.ref_chain[1] == 2 && err.ref_chain[2] == 99);
  }

  // Self-loop cycle
  {
    const auto err = expect_err(
        "ISO-10303-21;HEADER;FILE_SCHEMA(('AP214'));ENDSEC;"
        "DATA;#7=A(#7);ENDSEC;END-ISO-10303-21;",
        StepErrorKind::kCyclicReference);
    PHX_CHECK(err.entity_id == 7);
    PHX_CHECK(err.ref_chain.size() == 2U);
    PHX_CHECK(err.ref_chain[0] == 7 && err.ref_chain[1] == 7);
  }

  // Cycle with non-cycle prefix: #10 -> #20 -> #30 -> #40 -> #20
  {
    const auto err = expect_err(
        "ISO-10303-21;HEADER;FILE_SCHEMA(('AP214'));ENDSEC;"
        "DATA;#10=A(#20);#20=B(#30);#30=C(#40);#40=D(#20);ENDSEC;END-ISO-10303-21;",
        StepErrorKind::kCyclicReference);
    PHX_CHECK(err.entity_id == 20);
    PHX_CHECK(err.ref_chain.size() == 4U);
    PHX_CHECK(err.ref_chain[0] == 20 && err.ref_chain[1] == 30 && err.ref_chain[2] == 40 &&
              err.ref_chain[3] == 20);
  }

  // Duplicate #id
  {
    const auto err = expect_err(
        "ISO-10303-21;HEADER;FILE_SCHEMA(('AP214'));ENDSEC;"
        "DATA;#5=A();#5=B();ENDSEC;END-ISO-10303-21;",
        StepErrorKind::kDuplicateEntityId);
    PHX_CHECK(err.entity_id == 5);
  }

  // Non-positive #id (definition and reference)
  expect_err(
      "ISO-10303-21;HEADER;FILE_SCHEMA(('AP214'));ENDSEC;"
      "DATA;#0=A();ENDSEC;END-ISO-10303-21;",
      StepErrorKind::kInvalidEntityId);
  expect_err(
      "ISO-10303-21;HEADER;FILE_SCHEMA(('AP214'));ENDSEC;"
      "DATA;#1=A(#0);ENDSEC;END-ISO-10303-21;",
      StepErrorKind::kInvalidEntityId);

  // Duplicate partial entity in complex instance
  expect_err(
      "ISO-10303-21;HEADER;FILE_SCHEMA(('AP214'));ENDSEC;"
      "DATA;#1=(A() A());ENDSEC;END-ISO-10303-21;",
      StepErrorKind::kDuplicateComplexPart);

  // Unterminated comment
  expect_err("ISO-10303-21;HEADER;/* oops", StepErrorKind::kUnterminatedComment);

  // Unterminated string
  expect_err("ISO-10303-21;HEADER;FILE_SCHEMA(('AP214));ENDSEC;DATA;ENDSEC;END-ISO-10303-21;",
             StepErrorKind::kUnterminatedString);

  // Invalid string escape
  expect_err(
      "ISO-10303-21;HEADER;FILE_SCHEMA(('AP214'));ENDSEC;"
      "DATA;#1=A('\\Q\\');ENDSEC;END-ISO-10303-21;",
      StepErrorKind::kInvalidStringEscape);

  // Multiple DATA sections
  expect_err("ISO-10303-21;HEADER;ENDSEC;DATA;ENDSEC;DATA;ENDSEC;END-ISO-10303-21;",
             StepErrorKind::kUnsupportedMultipleDataSections);

  // Trailing content
  expect_err("ISO-10303-21;HEADER;ENDSEC;DATA;ENDSEC;END-ISO-10303-21;EXTRA",
             StepErrorKind::kTrailingContent);
}

void test_step_nist_file_if_present() {
  // Always validate a portable self-contained AP242 B-Rep solid fixture.
  {
    const std::string inline_ap242 =
        "ISO-10303-21;\n"
        "HEADER;\n"
        "FILE_DESCRIPTION(('Portable inline manifold solid fixture'),'2;1');\n"
        "FILE_NAME('inline_solid.stp','2026-01-01T00:00:00',(''),(''),'','','');\n"
        "FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));\n"
        "ENDSEC;\n"
        "DATA;\n"
        "#1=CARTESIAN_POINT('p0',(0.0,0.0,0.0));\n"
        "#2=CARTESIAN_POINT('p1',(1.0,0.0,0.0));\n"
        "#3=CARTESIAN_POINT('p2',(0.0,1.0,0.0));\n"
        "#4=CARTESIAN_POINT('p3',(0.0,0.0,1.0));\n"
        "#5=DIRECTION('dx',(1.0,0.0,0.0));\n"
        "#6=DIRECTION('dy',(0.0,1.0,0.0));\n"
        "#7=DIRECTION('dz',(0.0,0.0,1.0));\n"
        "#8=VECTOR('vx',#5,1.0);\n"
        "#9=VERTEX_POINT('v0',#1);\n"
        "#10=VERTEX_POINT('v1',#2);\n"
        "#11=VERTEX_POINT('v2',#3);\n"
        "#12=VERTEX_POINT('v3',#4);\n"
        "#13=LINE('l0',#1,#8);\n"
        "#14=EDGE_CURVE('e0',#9,#10,#13,.T.);\n"
        "#15=EDGE_CURVE('e1',#10,#11,#13,.T.);\n"
        "#16=EDGE_CURVE('e2',#11,#9,#13,.T.);\n"
        "#17=ORIENTED_EDGE('',*,*,#14,.T.);\n"
        "#18=ORIENTED_EDGE('',*,*,#15,.T.);\n"
        "#19=ORIENTED_EDGE('',*,*,#16,.T.);\n"
        "#20=EDGE_LOOP('loop0',(#17,#18,#19));\n"
        "#21=FACE_OUTER_BOUND('fb0',#20,.T.);\n"
        "#22=AXIS2_PLACEMENT_3D('ax0',#1,#7,#5);\n"
        "#23=PLANE('pl0',#22);\n"
        "#24=ADVANCED_FACE('f0',(#21),#23,.T.);\n"
        "#25=CLOSED_SHELL('sh0',(#24));\n"
        "#26=MANIFOLD_SOLID_BREP('solid0',#25);\n"
        "ENDSEC;\n"
        "END-ISO-10303-21;\n";
    StepDocument doc;
    StepParseError err;
    PHX_CHECK(parse_step(inline_ap242.data(), static_cast<int64_t>(inline_ap242.size()), doc, err));
    PHX_CHECK(err.kind == StepErrorKind::kNone);
    PHX_CHECK(doc.header.schema == StepSchemaKind::kAp242);
    PHX_CHECK(doc.header.file_name == "inline_solid.stp");
    PHX_CHECK(count_entities_of_type(doc, "ADVANCED_FACE") == 1U);
    PHX_CHECK(count_entities_of_type(doc, "CLOSED_SHELL") == 1U);
    PHX_CHECK(count_entities_of_type(doc, "MANIFOLD_SOLID_BREP") == 1U);
    StepPackedTopology packed;
    PHX_CHECK(extract_packed_topology(doc, packed, &err));
    PHX_CHECK(packed.advanced_faces.entity_ids.size() == 1U);
    PHX_CHECK(packed.closed_shells.entity_ids.size() == 1U);
    PHX_CHECK(packed.manifold_solid_breps.entity_ids.size() == 1U);
    PHX_CHECK(packed.edge_curves.entity_ids.size() == 3U);
    PHX_CHECK(packed.vertex_points.entity_ids.size() == 4U);
    PHX_CHECK(packed.cartesian_points.entity_ids.size() == 4U);
    PHX_CHECK(packed.directions.entity_ids.size() == 3U);
  }

  // Optional external STEP corpus check when PHYDRAX_STEP_CORPUS_DIR is set.
  const char* corpus_dir = std::getenv("PHYDRAX_STEP_CORPUS_DIR");
  if (corpus_dir == nullptr || corpus_dir[0] == '\0') {
    return;
  }
  const std::string path = std::string(corpus_dir) + "/nist_ftc_11_asme1_rb.stp";
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {
    return;
  }
  std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  StepDocument doc;
  StepParseError err;
  PHX_CHECK(parse_step(bytes.data(), static_cast<int64_t>(bytes.size()), doc, err));
  PHX_CHECK(err.kind == StepErrorKind::kNone);
  PHX_CHECK(doc.header.schema == StepSchemaKind::kAp203);
  PHX_CHECK(doc.header.file_name == "nist_ftc_11_asme1.stp");
  PHX_CHECK(doc.entities.size() == 164U);
  PHX_CHECK(count_entities_of_type(doc, "ADVANCED_FACE") == 6U);
  PHX_CHECK(count_entities_of_type(doc, "CLOSED_SHELL") == 1U);
  PHX_CHECK(count_entities_of_type(doc, "MANIFOLD_SOLID_BREP") == 1U);
  PHX_CHECK(count_entities_of_type(doc, "EDGE_CURVE") == 6U);
  PHX_CHECK(count_entities_of_type(doc, "VERTEX_POINT") == 6U);

  StepPackedTopology packed;
  PHX_CHECK(extract_packed_topology(doc, packed, &err));
  PHX_CHECK(packed.advanced_faces.entity_ids.size() == 6U);
  PHX_CHECK(packed.closed_shells.entity_ids.size() == 1U);
  PHX_CHECK(packed.closed_shells.face_refs.size() == 6U);
  PHX_CHECK(packed.manifold_solid_breps.entity_ids.size() == 1U);
  PHX_CHECK(packed.edge_curves.entity_ids.size() == 6U);
  PHX_CHECK(packed.vertex_points.entity_ids.size() == 6U);
  PHX_CHECK(packed.cartesian_points.entity_ids.size() == 19U);
  PHX_CHECK(packed.directions.entity_ids.size() == 26U);
  std::printf("  [nist] parsed %zu entities, max_ref_depth=%u\n", doc.entities.size(),
              doc.max_ref_depth);
}

void test_step_50k_face_stress() {
  constexpr uint32_t kNumFaces = 50000U;
  std::string buf;
  buf.reserve(static_cast<std::size_t>(kNumFaces) * 320U);

  buf +=
      "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('50k stress'),'2;1');\n"
      "FILE_NAME('stress.stp','2026-01-01T00:00:00',(''),(''),'','','');\n"
      "FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));\n"
      "ENDSEC;\nDATA;\n";
  // Shared directions & vector: #1, #2, #3
  buf += "#1=DIRECTION('',(0.0,0.0,1.0));\n";
  buf += "#2=DIRECTION('',(1.0,0.0,0.0));\n";
  buf += "#3=VECTOR('',#2,1.0);\n";

  // Each face generates 9 entities (450,000 entities for 50,000 faces):
  // base+0: CARTESIAN_POINT
  // base+1: VERTEX_POINT
  // base+2: LINE
  // base+3: EDGE_CURVE
  // base+4: ORIENTED_EDGE
  // base+5: EDGE_LOOP
  // base+6: FACE_OUTER_BOUND
  // base+7: AXIS2_PLACEMENT_3D
  // base+8: PLANE
  // base+9: ADVANCED_FACE -> 10 entities/face = 500,000 entities!
  char line[128];
  std::vector<uint32_t> face_ids;
  face_ids.reserve(kNumFaces);
  uint32_t next_id = 10U;
  for (uint32_t f = 0; f < kNumFaces; ++f) {
    const uint32_t b = next_id;
    next_id += 10U;
    int n = std::snprintf(line, sizeof(line),
                          "#%u=CARTESIAN_POINT('',(%u.0,0.5,-1.25));\n"
                          "#%u=VERTEX_POINT('',#%u);\n",
                          b, f, b + 1U, b);
    buf.append(line, static_cast<std::size_t>(n));
    n = std::snprintf(line, sizeof(line),
                      "#%u=LINE('',#%u,#3);\n"
                      "#%u=EDGE_CURVE('',#%u,#%u,#%u,.T.);\n",
                      b + 2U, b, b + 3U, b + 1U, b + 1U, b + 2U);
    buf.append(line, static_cast<std::size_t>(n));
    n = std::snprintf(line, sizeof(line),
                      "#%u=ORIENTED_EDGE('',*,*,#%u,.T.);\n"
                      "#%u=EDGE_LOOP('',(#%u));\n",
                      b + 4U, b + 3U, b + 5U, b + 4U);
    buf.append(line, static_cast<std::size_t>(n));
    n = std::snprintf(line, sizeof(line),
                      "#%u=FACE_OUTER_BOUND('',#%u,.T.);\n"
                      "#%u=AXIS2_PLACEMENT_3D('',#%u,#1,#2);\n",
                      b + 6U, b + 5U, b + 7U, b);
    buf.append(line, static_cast<std::size_t>(n));
    n = std::snprintf(line, sizeof(line),
                      "#%u=PLANE('',#%u);\n"
                      "#%u=ADVANCED_FACE('',(#%u),#%u,.T.);\n",
                      b + 8U, b + 7U, b + 9U, b + 6U, b + 8U);
    buf.append(line, static_cast<std::size_t>(n));
    face_ids.push_back(b + 9U);
  }

  const uint32_t shell_id = next_id++;
  const uint32_t solid_id = next_id++;
  buf += "#" + std::to_string(shell_id) + "=CLOSED_SHELL('',(";
  for (uint32_t i = 0; i < kNumFaces; ++i) {
    if (i > 0U) {
      buf.push_back(',');
    }
    int n = std::snprintf(line, sizeof(line), "#%u", face_ids[i]);
    buf.append(line, static_cast<std::size_t>(n));
  }
  buf += "));\n";
  buf += "#" + std::to_string(solid_id) + "=MANIFOLD_SOLID_BREP('S',#" + std::to_string(shell_id) +
         ");\n";
  buf += "ENDSEC;\nEND-ISO-10303-21;\n";

  StepDocument doc;
  StepParseError err;
  const auto t0 = std::chrono::steady_clock::now();
  const bool ok = parse_step(buf.data(), static_cast<int64_t>(buf.size()), doc, err);
  const auto t1 = std::chrono::steady_clock::now();
  StepPackedTopology packed;
  const bool ok_pack = ok && extract_packed_topology(doc, packed, &err);
  const auto t2 = std::chrono::steady_clock::now();

  const double parse_sec = std::chrono::duration<double>(t1 - t0).count();
  const double pack_sec = std::chrono::duration<double>(t2 - t1).count();

  PHX_CHECK(ok);
  PHX_CHECK(ok_pack);
  PHX_CHECK(doc.entities.size() == static_cast<std::size_t>(kNumFaces) * 10U + 5U);
  PHX_CHECK(packed.advanced_faces.entity_ids.size() == kNumFaces);
  PHX_CHECK(packed.cartesian_points.entity_ids.size() == kNumFaces);
  PHX_CHECK(packed.edge_curves.entity_ids.size() == kNumFaces);
  PHX_CHECK(packed.vertex_points.entity_ids.size() == kNumFaces);
  PHX_CHECK(packed.closed_shells.face_refs.size() == kNumFaces);
  PHX_CHECK(packed.manifold_solid_breps.entity_ids.size() == 1U);

  std::printf("  [stress] 50k faces (%zu entities, %.2f MiB): parse+validate=%.3f s, pack=%.3f s\n",
              doc.entities.size(), static_cast<double>(buf.size()) / (1024.0 * 1024.0), parse_sec,
              pack_sec);

#ifndef PHX_MC_SANITIZE
  PHX_CHECK(parse_sec + pack_sec < 1.5);
#endif
}

// --------------------------------------------------------------- IGES tests

struct IgesBuilder {
  std::string start_text = "Phydrax IGES 5.3 test";
  std::string global_text;
  char param_delim = ',';
  char record_delim = ';';
  bool use_crlf = false;

  struct DeRecord {
    int32_t entity_type = 0;
    int32_t structure_ptr = 0;
    int32_t transform_ptr = 0;
    int32_t status_number = 0;
    int32_t form = 0;
    std::string label;
    int32_t subscript = 0;
    std::string pd_text;  // full PD text including leading entity_type and record_delim
    int32_t color_number = 0;
  };
  std::vector<DeRecord> records;

  int32_t add(DeRecord rec) {
    const int32_t de_ptr = static_cast<int32_t>(records.size() * 2U + 1U);
    records.push_back(std::move(rec));
    return de_ptr;
  }

  static std::string pad_line(std::string_view content, std::size_t width, char section,
                              uint32_t seq, bool crlf) {
    std::string line(80, ' ');
    const std::size_t n = std::min(content.size(), width);
    std::memcpy(line.data(), content.data(), n);
    line[72] = section;
    char seq_buf[16];
    std::snprintf(seq_buf, sizeof(seq_buf), "%7u", seq);
    std::memcpy(line.data() + 73, seq_buf, 7);
    if (crlf) {
      line.push_back('\r');
    }
    line.push_back('\n');
    return line;
  }

  std::string build() const {
    std::string out;
    // Start section
    out += pad_line(start_text, 72, 'S', 1, use_crlf);
    const uint32_t s_count = 1U;

    // Global section (split across 72-col lines)
    std::string g = global_text;
    if (g.empty()) {
      g = ",,6Hsender,8Htest.igs,7Hphydrax,7Hphydrax,32,38,6,308,15,5Hmodel,"
          "1.0,2,2HMM,1,0.001,15H20260101.000000,1.0D-06,1000.0,6Hauthor,6Hphydra,11,0;";
    }
    uint32_t g_count = 0U;
    for (std::size_t pos = 0; pos < g.size(); pos += 72U) {
      ++g_count;
      out += pad_line(std::string_view(g).substr(pos, 72U), 72, 'G', g_count, use_crlf);
    }

    // Build P lines first to know PD pointer & count per DE.
    std::vector<std::string> p_lines;
    std::vector<uint32_t> pd_ptrs;
    std::vector<uint32_t> pd_counts;
    for (std::size_t i = 0; i < records.size(); ++i) {
      const int32_t de_ptr = static_cast<int32_t>(2U * i + 1U);
      const uint32_t start_p = static_cast<uint32_t>(p_lines.size() + 1U);
      const std::string& pd = records[i].pd_text;
      uint32_t cnt = 0U;
      for (std::size_t pos = 0; pos < pd.size(); pos += 64U) {
        ++cnt;
        std::string chunk(72, ' ');
        const std::size_t n = std::min<std::size_t>(64U, pd.size() - pos);
        std::memcpy(chunk.data(), pd.data() + pos, n);
        char ptr_buf[16];
        std::snprintf(ptr_buf, sizeof(ptr_buf), "%8d", de_ptr);
        std::memcpy(chunk.data() + 64, ptr_buf, 8);
        p_lines.push_back(
            pad_line(chunk, 72, 'P', static_cast<uint32_t>(p_lines.size() + 1U), use_crlf));
      }
      pd_ptrs.push_back(start_p);
      pd_counts.push_back(cnt);
    }

    // Directory section (2 lines per DE)
    uint32_t d_count = 0U;
    for (std::size_t i = 0; i < records.size(); ++i) {
      const DeRecord& r = records[i];
      char d1[80];
      std::snprintf(d1, sizeof(d1), "%8d%8u%8d%8d%8d%8d%8d%8d%08d", r.entity_type, pd_ptrs[i],
                    r.structure_ptr, 0, 0, 0, r.transform_ptr, 0, r.status_number);
      char d2[80];
      std::snprintf(d2, sizeof(d2), "%8d%8d%8d%8u%8d%8s%8s%8.8s%8d", r.entity_type, 0,
                    r.color_number, pd_counts[i], r.form, "", "", r.label.c_str(), r.subscript);
      out += pad_line(std::string_view(d1, 72), 72, 'D', ++d_count, use_crlf);
      out += pad_line(std::string_view(d2, 72), 72, 'D', ++d_count, use_crlf);
    }

    // Parameter section
    for (const std::string& pl : p_lines) {
      out += pl;
    }

    // Terminate section
    char term[80];
    std::snprintf(term, sizeof(term), "S%7uG%7uD%7uP%7u", s_count, g_count, d_count,
                  static_cast<uint32_t>(p_lines.size()));
    out += pad_line(term, 72, 'T', 1, use_crlf);
    return out;
  }
};

void test_iges_valid_geometry_and_brep() {
  IgesBuilder b;
  b.use_crlf = true;
  // DE 1: Transform 124 (identity with Fortran D-exponents)
  const int32_t t1 = b.add({124, 0, 0, 0, 0, "XFORM1", 1,
                            "124,1.0D+00,0.0D0,0.0,1.25D-03,0.0,1.0,0.0,-3.5d+2,0.0,0.0,1.0,0.0;"});
  // DE 3: Point 116
  const int32_t pt1 = b.add({116, 0, t1, 0, 0, "PT1", 0, "116,0.0,0.0,0.0,0;"});
  // DE 5: Direction 123
  const int32_t dir1 = b.add({123, 0, 0, 0, 0, "DIR1", 0, "123,0.0,0.0,1.0;"});
  // DE 7: Plane Surface 190
  const int32_t surf1 = b.add({190, 0, 0, 0, 0, "PLN1", 0,
                               "190," + std::to_string(pt1) + "," + std::to_string(dir1) + ";"});
  // DE 9: Line 110
  const int32_t line1 = b.add({110, 0, 0, 0, 0, "LIN1", 0, "110,0.0,0.0,0.0,1.0D0,0.0,0.0;"});
  // DE 11: Circular Arc 100
  const int32_t arc1 = b.add({100, 0, 0, 0, 0, "ARC1", 0, "100,0.0,0.0,0.0,1.0,0.0,0.0,1.0;"});
  // DE 13: Rational B-Spline Curve 126
  const int32_t bsp_c =
      b.add({126, 0, 0, 0, 0, "BSPC", 0,
             "126,1,1,0,0,1,0,0.0,0.0,1.0,1.0,1.0,1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0;"});
  // DE 15: Rational B-Spline Surface 128
  const int32_t bsp_s = b.add({128, 0, 0, 0, 0, "BSPS", 0,
                               "128,1,1,1,1,0,0,1,0,0,0.0,0.0,1.0,1.0,0.0,0.0,1.0,1.0,"
                               "1.0,1.0,1.0,1.0,"
                               "0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0,0.0,1.0,1.0,0.0,"
                               "0.0,1.0,0.0,1.0;"});
  // DE 17: Composite Curve 102
  const int32_t comp = b.add({102, 0, 0, 0, 0, "COMP", 0,
                              "102,2," + std::to_string(line1) + "," + std::to_string(arc1) + ";"});
  // DE 19: Curve on Surface 142
  const int32_t cos1 = b.add({142, 0, 0, 0, 0, "COS1", 0,
                              "142,0," + std::to_string(bsp_s) + "," + std::to_string(bsp_c) + "," +
                                  std::to_string(comp) + ",2;"});
  // DE 21: Trimmed Parametric Surface 144
  const int32_t trim1 =
      b.add({144, 0, 0, 0, 0, "TRIM1", 0,
             "144," + std::to_string(bsp_s) + ",1,0," + std::to_string(cos1) + ";"});
  // DE 23: Vertex List 502
  const int32_t vlist = b.add({502, 0, 0, 0, 1, "VLIST", 0, "502,2,0.0,0.0,0.0,1.0,0.0,0.0;"});
  // DE 25: Edge List 504
  const int32_t elist = b.add({504, 0, 0, 0, 1, "ELIST", 0,
                               "504,1," + std::to_string(line1) + "," + std::to_string(vlist) +
                                   ",1," + std::to_string(vlist) + ",2;"});
  // DE 27: Loop 508
  const int32_t loop1 =
      b.add({508, 0, 0, 0, 1, "LOOP1", 0, "508,1,0," + std::to_string(elist) + ",1,1,0;"});
  // DE 29: Face 510
  const int32_t face1 =
      b.add({510, 0, 0, 0, 1, "FACE1", 0,
             "510," + std::to_string(surf1) + ",1,1," + std::to_string(loop1) + ";"});
  // DE 31: Shell 514
  const int32_t shell1 =
      b.add({514, 0, 0, 0, 1, "SHL1", 0, "514,1," + std::to_string(face1) + ",1;"});
  // DE 33: Manifold Solid B-Rep 186
  const int32_t solid1 =
      b.add({186, 0, 0, 0, 0, "SOLID1", 0, "186," + std::to_string(shell1) + ",1,0;"});
  // DE 35: Subfigure Definition 308 (with Hollerith containing commas, semicolons, and wrapping)
  const std::string hname = "sub,with;delims and spaces spanning past sixty four columns easily!";
  const int32_t subdef = b.add({308, 0, 0, 0, 0, "SUBDEF", 0,
                                "308,0," + std::to_string(hname.size()) + "H" + hname + ",1," +
                                    std::to_string(solid1) + ";"});
  // DE 37: Subfigure Instance 408
  const int32_t subinst =
      b.add({408, 0, t1, 0, 0, "SUBINS", 0, "408," + std::to_string(subdef) + ",1.0,2.0,3.0,1.0;"});
  (void)trim1;
  (void)subinst;

  const std::string iges = b.build();
  IgesDocument doc;
  IgesParseError err;
  PHX_CHECK(parse_iges(iges.data(), static_cast<int64_t>(iges.size()), doc, err));
  PHX_CHECK(err.kind == IgesErrorKind::kNone);
  PHX_CHECK(doc.entries.size() == 19U);
  PHX_CHECK(doc.global.param_delimiter == ',');
  PHX_CHECK(doc.global.record_delimiter == ';');
  PHX_CHECK(doc.global.unit_flag == 2);
  PHX_CHECK(doc.global.unit_name == "MM");
  PHX_CHECK(doc.global.has_min_resolution);
  PHX_CHECK_NEAR(doc.global.min_resolution, 1.0e-6, 1e-18);
  PHX_CHECK(doc.slice(doc.global.min_resolution_span) == "1.0D-06");

  // Verify Fortran D/d exponent parsing + raw_span preservation on DE 1 (124)
  const IgesEntry* e1 = doc.find_entry(1);
  PHX_CHECK(e1 != nullptr);
  if (e1 != nullptr) {
    PHX_CHECK(e1->entity_type == 124);
    PHX_CHECK(std::string_view(e1->label) == "XFORM1");
    PHX_CHECK(e1->subscript == 1);
    PHX_CHECK(e1->param_count == 12U);
    const IgesParam& tx = doc.params[e1->param_offset + 3U];
    const IgesParam& ty = doc.params[e1->param_offset + 7U];
    PHX_CHECK(tx.kind == IgesParamKind::kReal);
    PHX_CHECK_NEAR(tx.real_val, 0.00125, 1e-18);
    PHX_CHECK(doc.slice(tx.raw_span) == "1.25D-03");
    PHX_CHECK(ty.kind == IgesParamKind::kReal);
    PHX_CHECK_NEAR(ty.real_val, -350.0, 1e-12);
    PHX_CHECK(doc.slice(ty.raw_span) == "-3.5d+2");
  }

  // Verify wrapped Hollerith string with embedded commas & semicolons on DE 35 (308)
  const IgesEntry* e35 = doc.find_entry(35);
  PHX_CHECK(e35 != nullptr);
  if (e35 != nullptr) {
    PHX_CHECK(e35->entity_type == 308);
    const IgesParam& name_p = doc.params[e35->param_offset + 1U];
    PHX_CHECK(name_p.kind == IgesParamKind::kString);
    PHX_CHECK(doc.slice(name_p.raw_span) == hname);
  }

  // Verify CSR graph & type counts
  const IgesCsrGraph csr = extract_reference_graph(doc);
  PHX_CHECK(csr.offsets.size() == doc.entries.size() + 1U);
  const auto counts = count_entries_by_type(doc);
  PHX_CHECK(counts.size() == 19U);
}

void test_iges_custom_delimiters() {
  IgesBuilder b;
  b.param_delim = '|';
  b.record_delim = '@';
  b.global_text =
      "1H||1H@|6Hsender|8Hcust.igs|7Hphydrax|7Hphydrax|32|38|6|308|15|5Hmodel|"
      "1.0|6|1HM|1|0.001|15H20260101.000000|1.0D-05|100.0|6Hauthor|6Hphydra|11|0@";
  b.add({110, 0, 0, 0, 0, "L1", 0, "110|0.0|0.0|0.0|2.5D+01|0.0|0.0@"});

  const std::string iges = b.build();
  IgesDocument doc;
  IgesParseError err;
  PHX_CHECK(parse_iges(iges.data(), static_cast<int64_t>(iges.size()), doc, err));
  PHX_CHECK(doc.global.param_delimiter == '|');
  PHX_CHECK(doc.global.record_delimiter == '@');
  PHX_CHECK(doc.global.unit_flag == 6);
  PHX_CHECK(doc.global.unit_name == "M");
  PHX_CHECK(doc.entries.size() == 1U);
  if (!doc.entries.empty()) {
    PHX_CHECK_NEAR(doc.params[doc.entries[0].param_offset + 3U].real_val, 25.0, 1e-12);
  }
}

void test_iges_refusals() {
  auto expect_err = [](std::string_view src, IgesErrorKind expected) -> IgesParseError {
    IgesDocument doc;
    IgesParseError err;
    const bool ok = parse_iges(src.data(), static_cast<int64_t>(src.size()), doc, err);
    PHX_CHECK(!ok);
    PHX_CHECK(err.kind == expected);
    return err;
  };

  // 1. Wrong Terminate counts
  {
    IgesBuilder b;
    b.add({110, 0, 0, 0, 0, "L1", 0, "110,0.0,0.0,0.0,1.0,0.0,0.0;"});
    std::string iges = b.build();
    // Corrupt P count in Terminate line (last line, cols 25..32)
    const std::size_t t_start = iges.size() - 81U;
    iges[t_start + 31U] = '9';
    expect_err(iges, IgesErrorKind::kTerminateCountMismatch);
  }

  // 2. Wrong PD back-pointer
  {
    IgesBuilder b;
    b.add({110, 0, 0, 0, 0, "L1", 0, "110,0.0,0.0,0.0,1.0,0.0,0.0;"});
    std::string iges = b.build();
    // P line is second-to-last line; back-pointer is at col [64..72).
    const std::size_t p_start = iges.size() - 2U * 81U;
    iges[p_start + 71U] = '3';
    expect_err(iges, IgesErrorKind::kBadParameterBackPointer);
  }

  // 3. Compressed ('C') and binary ('B') formats refused
  {
    std::string c_line(80, ' ');
    c_line[72] = 'C';
    c_line[79] = '1';
    c_line.push_back('\n');
    expect_err(c_line, IgesErrorKind::kUnsupportedFormat);

    std::string b_line(80, ' ');
    b_line[72] = 'B';
    b_line[79] = '1';
    b_line.push_back('\n');
    expect_err(b_line, IgesErrorKind::kUnsupportedFormat);
  }

  // 4. Cyclic transform (DE 1 -> DE 3 -> DE 1)
  {
    IgesBuilder b;
    b.add({124, 0, 3, 0, 0, "T1", 0, "124,1.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,1.0,0.0;"});
    b.add({124, 0, 1, 0, 0, "T2", 0, "124,1.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,1.0,0.0;"});
    const std::string iges = b.build();
    const auto err = expect_err(iges, IgesErrorKind::kCyclicReference);
    PHX_CHECK(err.de_pointer == 1);
    PHX_CHECK(err.ref_chain.size() == 3U);
    PHX_CHECK(err.ref_chain[0] == 1 && err.ref_chain[1] == 3 && err.ref_chain[2] == 1);
  }

  // 5. Cyclic composite curve (DE 1 -> DE 3 -> DE 5 -> DE 3)
  {
    IgesBuilder b;
    b.add({102, 0, 0, 0, 0, "C1", 0, "102,1,3;"});
    b.add({102, 0, 0, 0, 0, "C2", 0, "102,1,5;"});
    b.add({102, 0, 0, 0, 0, "C3", 0, "102,1,3;"});
    const std::string iges = b.build();
    const auto err = expect_err(iges, IgesErrorKind::kCyclicReference);
    PHX_CHECK(err.de_pointer == 3);
    PHX_CHECK(err.ref_chain.size() == 3U);
    PHX_CHECK(err.ref_chain[0] == 3 && err.ref_chain[1] == 5 && err.ref_chain[2] == 3);
  }

  // 6. Cyclic subfigure (308 DE 1 -> 408 DE 3 -> 308 DE 1)
  {
    IgesBuilder b;
    b.add({308, 0, 0, 0, 0, "S1", 0, "308,0,2HS1,1,3;"});
    b.add({408, 0, 0, 0, 0, "I1", 0, "408,1,0.0,0.0,0.0,1.0;"});
    const std::string iges = b.build();
    const auto err = expect_err(iges, IgesErrorKind::kCyclicReference);
    PHX_CHECK(err.de_pointer == 1);
    PHX_CHECK(err.ref_chain.size() == 3U);
    PHX_CHECK(err.ref_chain[0] == 1 && err.ref_chain[1] == 3 && err.ref_chain[2] == 1);
  }

  // 7. Dangling topology pointer (510 DE 1 -> missing DE 99)
  {
    IgesBuilder b;
    b.add({510, 0, 0, 0, 1, "F1", 0, "510,99,0,1;"});
    const std::string iges = b.build();
    const auto err = expect_err(iges, IgesErrorKind::kDanglingReference);
    PHX_CHECK(err.de_pointer == 99);
    PHX_CHECK(err.ref_chain.size() == 2U);
    PHX_CHECK(err.ref_chain[0] == 1 && err.ref_chain[1] == 99);
  }

  // 8. Negative structure_ptr dangling and cyclic check
  {
    IgesBuilder b;
    b.add({110, -3, 0, 0, 0, "L1", 0, "110,0.0,0.0,0.0,1.0,0.0,0.0;"});
    b.add({110, -1, 0, 0, 0, "L2", 0, "110,0.0,0.0,0.0,1.0,0.0,0.0;"});
    const std::string iges = b.build();
    const auto err = expect_err(iges, IgesErrorKind::kCyclicReference);
    PHX_CHECK(err.de_pointer == 1);
    PHX_CHECK(err.ref_chain.size() == 3U);
    PHX_CHECK(err.ref_chain[0] == 1 && err.ref_chain[1] == 3 && err.ref_chain[2] == 1);
  }

  // 9. Truncated Hollerith string refused
  {
    IgesBuilder b;
    b.add({308, 0, 0, 0, 0, "S1", 0, "308,0,999Hshort,0;"});
    const std::string iges = b.build();
    expect_err(iges, IgesErrorKind::kTruncatedHollerith);
  }

  // 10. PD leading entity type mismatch refused
  {
    IgesBuilder b;
    b.add({110, 0, 0, 0, 0, "L1", 0, "116,0.0,0.0,0.0;"});
    const std::string iges = b.build();
    expect_err(iges, IgesErrorKind::kEntityTypeMismatch);
  }

  // 11. Invalid line length, section order, and non-consecutive sequence refused
  {
    expect_err("short line\n", IgesErrorKind::kInvalidLineLength);

    std::string bad_order = IgesBuilder::pad_line("g", 72, 'G', 1, false) +
                            IgesBuilder::pad_line("s", 72, 'S', 1, false);
    expect_err(bad_order, IgesErrorKind::kInvalidSectionOrder);

    std::string bad_seq = IgesBuilder::pad_line("s1", 72, 'S', 1, false) +
                          IgesBuilder::pad_line("s3", 72, 'S', 3, false);
    expect_err(bad_seq, IgesErrorKind::kInvalidSequence);
  }
}

void test_codec_edge_case_regressions() {
  // 1. STEP ISO-8859-2..9 codepages and UTF-16 surrogate / control-char refusal.
  {
    std::string dec;
    std::string derr;
    // ISO-8859-2 (\PB\) shifted '!' (0x21 + 0x80 = 0xA1) -> U+0104 'Ą' (0xC4 0x84)
    PHX_CHECK(decode_step_string("'\\PB\\\\S\\!\\PA\\\\S\\!'", dec, derr));
    PHX_CHECK(dec == std::string("\xC4\x84\xC2\xA1"));
    // Undefined slot in ISO-8859-3 (\PC\ + 0xA5 = '%') must fail closed.
    PHX_CHECK(!decode_step_string("'\\PC\\\\S\\%'", dec, derr));
    // UTF-16 surrogates in \X2\ and \X4\ must be rejected.
    PHX_CHECK(!decode_step_string("'\\X2\\D800\\X0\\'", dec, derr));
    PHX_CHECK(!decode_step_string("'\\X4\\0000DFFF\\X0\\'", dec, derr));
    // ISO 10303-21 §5.6: CR/LF inside Part 21 string literals are legal line-wrapping
    // characters that must be skipped during lexing and decoding.
    {
      const std::string wrapped_step =
          "ISO-10303-21;HEADER;FILE_DESCRIPTION(('of mechanical parts and assemblies\r\n'),'2;1');"
          "FILE_SCHEMA(('AP214'));ENDSEC;DATA;#1=A('line1\r\nline2','don'\r\n't');ENDSEC;"
          "END-ISO-10303-21;\r\n";
      StepDocument doc;
      StepParseError err;
      PHX_CHECK(
          parse_step(wrapped_step.data(), static_cast<int64_t>(wrapped_step.size()), doc, err));
      PHX_CHECK(doc.header.file_description.size() == 1U);
      PHX_CHECK(doc.header.file_description[0] == "of mechanical parts and assemblies");
      PHX_CHECK(doc.entities.size() == 1U);
      const auto& p0 = doc.parts[doc.entities[0].part_offset];
      PHX_CHECK(p0.arg_count == 2U);
      PHX_CHECK(decode_step_string(doc.slice(doc.values[p0.arg_offset].raw_span), dec, derr));
      PHX_CHECK(dec == "line1line2");
      PHX_CHECK(decode_step_string(doc.slice(doc.values[p0.arg_offset + 1U].raw_span), dec, derr));
      PHX_CHECK(dec == "don't");
    }
    // Other raw ASCII control bytes (< 0x20 excluding CR/LF, and 0x7F) MUST still be rejected.
    for (const char bad_ctrl : {'\x01', '\x09', '\x1f', '\x7f'}) {
      std::string ctrl_step = "ISO-10303-21;HEADER;FILE_SCHEMA(('AP214'));ENDSEC;DATA;#1=A('a";
      ctrl_step.push_back(bad_ctrl);
      ctrl_step += "b');ENDSEC;END-ISO-10303-21;";
      StepDocument doc;
      StepParseError err;
      PHX_CHECK(!parse_step(ctrl_step.data(), static_cast<int64_t>(ctrl_step.size()), doc, err));
      PHX_CHECK(err.kind == StepErrorKind::kMalformedSyntax);
      std::string bad_quoted = "'a";
      bad_quoted.push_back(bad_ctrl);
      bad_quoted += "b'";
      PHX_CHECK(!decode_step_string(bad_quoted, dec, derr));
    }
  }

  // 2. IGES negative DE color ref (Type 314) in reference graph.
  {
    IgesBuilder b;
    IgesBuilder::DeRecord color_def{};
    color_def.entity_type = 314;
    color_def.label = "CLR1";
    color_def.pd_text = "314,100.0,0.0,0.0;";
    const int32_t clr_de = b.add(color_def);
    IgesBuilder::DeRecord line_rec{};
    line_rec.entity_type = 110;
    line_rec.label = "L1";
    line_rec.pd_text = "110,0.0,0.0,0.0,1.0,0.0,0.0;";
    line_rec.color_number = -clr_de;
    b.add(line_rec);
    const std::string iges = b.build();
    IgesDocument doc;
    IgesParseError err;
    PHX_CHECK(parse_iges(iges.data(), static_cast<int64_t>(iges.size()), doc, err));
    const IgesCsrGraph csr = extract_reference_graph(doc);
    PHX_CHECK(csr.target_de_pointers.size() == 1U);
    PHX_CHECK(csr.target_de_pointers[0] == clr_de);

    // Dangling negative color DE must fail graph validation!
    IgesBuilder b_bad;
    IgesBuilder::DeRecord bad_line{};
    bad_line.entity_type = 110;
    bad_line.label = "L2";
    bad_line.pd_text = "110,0.0,0.0,0.0,1.0,0.0,0.0;";
    bad_line.color_number = -99;
    b_bad.add(bad_line);
    const std::string bad_iges = b_bad.build();
    IgesDocument bad_doc;
    IgesParseError bad_err;
    PHX_CHECK(
        !parse_iges(bad_iges.data(), static_cast<int64_t>(bad_iges.size()), bad_doc, bad_err));
    PHX_CHECK(bad_err.kind == IgesErrorKind::kDanglingReference);
    PHX_CHECK(bad_err.de_pointer == 99);
  }

  // 3. IGES Form-0 analytic surfaces (190-198) ignore trailing NA backpointer count.
  {
    IgesBuilder b;
    const int32_t pt = b.add({116, 0, 0, 0, 0, "P", 0, "116,0.0,0.0,0.0,0;"});
    const int32_t dir = b.add({123, 0, 0, 0, 0, "D", 0, "123,0.0,0.0,1.0;"});
    // Form 0 Plane (190) with trailing NA=2, NP=0 must NOT treat 2 as a dangling DE!
    b.add({190, 0, 0, 0, 0, "PLN0", 0,
           "190," + std::to_string(pt) + "," + std::to_string(dir) + ",2,0;"});
    // Form 0 Cylinder (192) with radius 1.0 and trailing NA=2
    b.add({192, 0, 0, 0, 0, "CYL0", 0,
           "192," + std::to_string(pt) + "," + std::to_string(dir) + ",1.0,2,0;"});
    // Form 0 Sphere (196) with radius 1.0 and trailing NA=2
    b.add({196, 0, 0, 0, 0, "SPH0", 0, "196," + std::to_string(pt) + ",1.0,2,0;"});
    const std::string iges = b.build();
    IgesDocument doc;
    IgesParseError err;
    PHX_CHECK(parse_iges(iges.data(), static_cast<int64_t>(iges.size()), doc, err));

    // Form 1 Plane with dangling DEREFD=99 MUST still be caught!
    IgesBuilder b1;
    const int32_t pt1 = b1.add({116, 0, 0, 0, 0, "P", 0, "116,0.0,0.0,0.0,0;"});
    const int32_t dir1 = b1.add({123, 0, 0, 0, 0, "D", 0, "123,0.0,0.0,1.0;"});
    b1.add({190, 0, 0, 0, 1, "PLN1", 0,
            "190," + std::to_string(pt1) + "," + std::to_string(dir1) + ",99;"});
    const std::string iges1 = b1.build();
    PHX_CHECK(!parse_iges(iges1.data(), static_cast<int64_t>(iges1.size()), doc, err));
    PHX_CHECK(err.kind == IgesErrorKind::kDanglingReference);
    PHX_CHECK(err.de_pointer == 99);
  }

  // 4. IGES Global delimiter validation + Entity 118/130/402 ref traversal (M5).
  {
    IgesBuilder b_sp;
    b_sp.global_text =
        "  1H| , 1H@ |6Hsender|8Hcust.igs|7Hphydrax|7Hphydrax|32|38|6|308|15|5Hmodel|"
        "1.0|6|1HM|1|0.001|15H20260101.000000|1.0D-05|100.0|6Hauthor|6Hphydra|11|0@";
    // Note: spaces before/after 1H| followed by '|' then spaces before 1H@ followed by '|'.
    b_sp.global_text =
        "  1H| |  1H@ |6Hsender|8Hcust.igs|7Hphydrax|7Hphydrax|32|38|6|308|15|5Hmodel|"
        "1.0|6|1HM|1|0.001|15H20260101.000000|1.0D-05|100.0|6Hauthor|6Hphydra|11|0@";
    b_sp.add({110, 0, 0, 0, 0, "L1", 0, "110|0.0|0.0|0.0|1.0|0.0|0.0@"});
    const std::string sp_iges = b_sp.build();
    IgesDocument doc;
    IgesParseError err;
    PHX_CHECK(parse_iges(sp_iges.data(), static_cast<int64_t>(sp_iges.size()), doc, err));
    PHX_CHECK(doc.global.param_delimiter == '|');
    PHX_CHECK(doc.global.record_delimiter == '@');

    // Space delimiter '1H ' must be refused!
    IgesBuilder b_bad_d;
    b_bad_d.global_text = "1H  1H; 6Hsender;";
    b_bad_d.add({110, 0, 0, 0, 0, "L1", 0, "110 0.0 0.0 0.0 1.0 0.0 0.0;"});
    const std::string bad_d = b_bad_d.build();
    PHX_CHECK(!parse_iges(bad_d.data(), static_cast<int64_t>(bad_d.size()), doc, err));
    PHX_CHECK(err.kind == IgesErrorKind::kMalformedGlobal);

    // Entity 118 (Ruled Surface) dangling ref must be caught!
    IgesBuilder b118;
    b118.add({118, 0, 0, 0, 0, "RUL", 0, "118,99,101,0,0;"});
    const std::string s118 = b118.build();
    PHX_CHECK(!parse_iges(s118.data(), static_cast<int64_t>(s118.size()), doc, err));
    PHX_CHECK(err.kind == IgesErrorKind::kDanglingReference);
    PHX_CHECK(err.de_pointer == 99);

    // Entity 402 Form 1 (Group) dangling ref must be caught!
    IgesBuilder b402;
    b402.add({402, 0, 0, 0, 1, "GRP", 0, "402,1,77;"});
    const std::string s402 = b402.build();
    PHX_CHECK(!parse_iges(s402.data(), static_cast<int64_t>(s402.size()), doc, err));
    PHX_CHECK(err.kind == IgesErrorKind::kDanglingReference);
    PHX_CHECK(err.de_pointer == 77);
  }
}

void test_bulk_numeric_extractors_capi() {
  // 1. STEP bulk extractors: cartesian points + 1D/2D int & ref lists.
  {
    const std::string step =
        "ISO-10303-21;\n"
        "HEADER;\n"
        "FILE_DESCRIPTION(('AP242 tessellated bulk test'),'2;1');\n"
        "FILE_NAME('bulk.stp','2026-01-01T00:00:00',(''),(''),'','','');\n"
        "FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));\n"
        "ENDSEC;\n"
        "DATA;\n"
        "#10 = CARTESIAN_POINT('p3d', (1.5, -2.25, 3.0));\n"
        "#11 = CARTESIAN_POINT('p2d', (4.0, 5.0));\n"
        "#12 = DIRECTION('d', (0.0, 1.0, 0.0));\n"
        "#20 = CARTESIAN_POINT_LIST_3D('pts', ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, "
        "0.0)));\n"
        "#21 = COORDINATES_LIST('coords', 2, ((2.0, 3.0, 4.0), (5.0, 6.0, 7.0)));\n"
        "#30 = TRIANGULATED_FACE('tf1', #20, (), $, (1, 2, 3), ((1, 2, 3), (1, 3, 2)));\n"
        "#31 = TRIANGULATED_FACE('tf2', #20, (), $, $, ((2, 3, 1)));\n"
        "#40 = ( BOUNDED_CURVE() B_SPLINE_CURVE(3, (#10, #11), .UNSPECIFIED., .F., .F.) "
        "B_SPLINE_CURVE_WITH_KNOTS((4, 1, 4), (0.0, 0.5, 1.0), .UNSPECIFIED.) "
        "CURVE() GEOMETRIC_REPRESENTATION_ITEM() REPRESENTATION_ITEM('c') );\n"
        "#50 = CLOSED_SHELL('sh', (#30, #31));\n"
        "ENDSEC;\n"
        "END-ISO-10303-21;\n";

    phx_mc_step_doc* doc = nullptr;
    phx_mc_step_summary sum{};
    PHX_CHECK(phx_mc_step_parse(step.data(), static_cast<int64_t>(step.size()), 1, &doc, &sum) ==
              PHX_MC_OK);
    PHX_CHECK(doc != nullptr);
    if (doc != nullptr) {
      // 1a. Default NULL entity_type_name -> CARTESIAN_POINT (2 points: 3D #10, 2D #11).
      int64_t count = -1;
      PHX_CHECK(phx_mc_step_extract_cartesian_points(doc, nullptr, 0, nullptr, nullptr, nullptr,
                                                     &count) == PHX_MC_OK);
      PHX_CHECK(count == 2);
      // Capacity exceeded check.
      double small_coords[3] = {};
      int64_t cap_cnt = -1;
      PHX_CHECK(phx_mc_step_extract_cartesian_points(doc, "CARTESIAN_POINT", 1, nullptr,
                                                     small_coords, nullptr,
                                                     &cap_cnt) == PHX_MC_CAPACITY_EXCEEDED);
      PHX_CHECK(cap_cnt == 2);

      int64_t ids[2] = {};
      double coords[6] = {};
      uint8_t dims[2] = {};
      PHX_CHECK(phx_mc_step_extract_cartesian_points(doc, nullptr, 2, ids, coords, dims, &count) ==
                PHX_MC_OK);
      PHX_CHECK(count == 2 && ids[0] == 10 && ids[1] == 11 && dims[0] == 3u && dims[1] == 2u);
      PHX_CHECK_NEAR(coords[0], 1.5, 1e-15);
      PHX_CHECK_NEAR(coords[1], -2.25, 1e-15);
      PHX_CHECK_NEAR(coords[2], 3.0, 1e-15);
      PHX_CHECK_NEAR(coords[3], 4.0, 1e-15);
      PHX_CHECK_NEAR(coords[4], 5.0, 1e-15);
      PHX_CHECK(coords[5] == 0.0);

      // 1b. DIRECTION extraction.
      int64_t d_id = -1;
      double d_xyz[3] = {};
      uint8_t d_dim = 0u;
      PHX_CHECK(phx_mc_step_extract_cartesian_points(doc, "DIRECTION", 1, &d_id, d_xyz, &d_dim,
                                                     &count) == PHX_MC_OK);
      PHX_CHECK(count == 1 && d_id == 12 && d_dim == 3u && d_xyz[1] == 1.0);

      // 1c. CARTESIAN_POINT_LIST_3D (3 points all tagged #20) and COORDINATES_LIST (2 points #21).
      int64_t pl_ids[3] = {};
      double pl_xyz[9] = {};
      PHX_CHECK(phx_mc_step_extract_cartesian_points(doc, "CARTESIAN_POINT_LIST_3D", 3, pl_ids,
                                                     pl_xyz, nullptr, &count) == PHX_MC_OK);
      PHX_CHECK(count == 3 && pl_ids[0] == 20 && pl_ids[1] == 20 && pl_ids[2] == 20);
      PHX_CHECK(pl_xyz[3] == 1.0 && pl_xyz[7] == 1.0);

      int64_t cl_ids[2] = {};
      double cl_xyz[6] = {};
      PHX_CHECK(phx_mc_step_extract_cartesian_points(doc, "COORDINATES_LIST", 2, cl_ids, cl_xyz,
                                                     nullptr, &count) == PHX_MC_OK);
      PHX_CHECK(count == 2 && cl_ids[0] == 21 && cl_ids[1] == 21);
      PHX_CHECK(cl_xyz[0] == 2.0 && cl_xyz[5] == 7.0);

      // 1d. 2D int lists: TRIANGULATED_FACE arg 5 (triangles): #30 has 2 tris, #31 has 1 tri.
      int64_t e_cnt = -1, l_cnt = -1, v_cnt = -1;
      PHX_CHECK(phx_mc_step_extract_entity_int_lists(doc, "TRIANGULATED_FACE", 5, 0, 0, 0, 0,
                                                     nullptr, nullptr, nullptr, nullptr, &e_cnt,
                                                     &l_cnt, &v_cnt) == PHX_MC_OK);
      PHX_CHECK(e_cnt == 2 && l_cnt == 3 && v_cnt == 9);
      int64_t e_ids[2], e_off[3], l_off[4], vals[9];
      PHX_CHECK(phx_mc_step_extract_entity_int_lists(doc, "TRIANGULATED_FACE", 5, 0, 2, 3, 9, e_ids,
                                                     e_off, l_off, vals, &e_cnt, &l_cnt,
                                                     &v_cnt) == PHX_MC_OK);
      PHX_CHECK(e_ids[0] == 30 && e_ids[1] == 31);
      PHX_CHECK(e_off[0] == 0 && e_off[1] == 2 && e_off[2] == 3);
      PHX_CHECK(l_off[0] == 0 && l_off[1] == 3 && l_off[2] == 6 && l_off[3] == 9);
      PHX_CHECK(vals[0] == 1 && vals[1] == 2 && vals[2] == 3 && vals[6] == 2 && vals[8] == 1);

      // 1e. 1D int list with $ null: TRIANGULATED_FACE arg 4 (pnindex): #30 has 1 list, #31 has 0.
      PHX_CHECK(phx_mc_step_extract_entity_int_lists(doc, "TRIANGULATED_FACE", 4, 0, 0, 0, 0,
                                                     nullptr, nullptr, nullptr, nullptr, &e_cnt,
                                                     &l_cnt, &v_cnt) == PHX_MC_OK);
      PHX_CHECK(e_cnt == 2 && l_cnt == 1 && v_cnt == 3);

      // 1f. Complex entity part lookup: B_SPLINE_CURVE_WITH_KNOTS arg 0 -> (4, 1, 4).
      PHX_CHECK(phx_mc_step_extract_entity_int_lists(doc, "B_SPLINE_CURVE_WITH_KNOTS", 0, 0, 0, 0,
                                                     0, nullptr, nullptr, nullptr, nullptr, &e_cnt,
                                                     &l_cnt, &v_cnt) == PHX_MC_OK);
      PHX_CHECK(e_cnt == 1 && l_cnt == 1 && v_cnt == 3);
      int64_t k_eid[1], k_eoff[2], k_loff[2], k_vals[3];
      PHX_CHECK(phx_mc_step_extract_entity_int_lists(doc, "B_SPLINE_CURVE_WITH_KNOTS", 0, 0, 1, 1,
                                                     3, k_eid, k_eoff, k_loff, k_vals, &e_cnt,
                                                     &l_cnt, &v_cnt) == PHX_MC_OK);
      PHX_CHECK(k_eid[0] == 40 && k_vals[0] == 4 && k_vals[1] == 1 && k_vals[2] == 4);

      // 1g. #ref mode (value_mode == 1): CLOSED_SHELL arg 1 -> (#30, #31).
      int64_t r_eid[1], r_eoff[2], r_loff[2], r_vals[2];
      PHX_CHECK(phx_mc_step_extract_entity_int_lists(doc, "CLOSED_SHELL", 1, 1, 1, 1, 2, r_eid,
                                                     r_eoff, r_loff, r_vals, &e_cnt, &l_cnt,
                                                     &v_cnt) == PHX_MC_OK);
      PHX_CHECK(e_cnt == 1 && l_cnt == 1 && v_cnt == 2);
      PHX_CHECK(r_eid[0] == 50 && r_vals[0] == 30 && r_vals[1] == 31);

      // Unsupported type / invalid arg_index refusals.
      PHX_CHECK(phx_mc_step_extract_cartesian_points(doc, "UNKNOWN_TYPE", 0, nullptr, nullptr,
                                                     nullptr, &count) == PHX_MC_INVALID_ARGUMENT);
      PHX_CHECK(phx_mc_step_extract_entity_int_lists(doc, "CLOSED_SHELL", -1, 0, 0, 0, 0, nullptr,
                                                     nullptr, nullptr, nullptr, &e_cnt, &l_cnt,
                                                     &v_cnt) == PHX_MC_INVALID_ARGUMENT);
      phx_mc_step_free(doc);
    }
  }

  // 2. IGES bulk parameter real extractor.
  {
    IgesBuilder b;
    const int32_t de_p1 = b.add({116, 0, 0, 0, 0, "P1", 0, "116,1.25D+01,-2.5,3,0;"});
    const int32_t de_p2 = b.add({116, 0, 0, 0, 0, "P2", 0, "116,,4.5D-01,6.0,0;"});
    const int32_t de_s1 =
        b.add({128, 0, 0, 0, 0, "S1", 0,
               "128,1,1,1,1,0,0,1,0,0,0.0,0.0,1.0,1.0,0.0,0.0,1.0,1.0,"
               "1.0,1.0,1.0,1.0,"
               "0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0,0.0,1.0,1.0,0.0,0.0,1.0,0.0,1.0;"});
    const int32_t de_sub = b.add({308, 0, 0, 0, 0, "SUB", 0, "308,0,4HNAME,0;"});
    const std::string iges = b.build();

    phx_mc_iges_doc* doc = nullptr;
    phx_mc_iges_summary sum{};
    PHX_CHECK(phx_mc_iges_parse(iges.data(), static_cast<int64_t>(iges.size()), 1, &doc, &sum) ==
              PHX_MC_OK);
    PHX_CHECK(doc != nullptr);
    if (doc != nullptr) {
      // 2a. Filter entity_type = 116, start_param = 0, param_count = 3 -> two 3D points.
      //     Verifies Fortran D exponent, int->double (3 -> 3.0), and empty param -> 0.0.
      int64_t ec = -1, vc = -1;
      PHX_CHECK(phx_mc_iges_extract_param_reals(doc, 116, 0, 0, 3, 0, 0, nullptr, nullptr, nullptr,
                                                &ec, &vc) == PHX_MC_OK);
      PHX_CHECK(ec == 2 && vc == 6);
      int32_t des[2] = {};
      int64_t offs[3] = {};
      double vals[6] = {};
      PHX_CHECK(phx_mc_iges_extract_param_reals(doc, 116, 0, 0, 3, 2, 6, des, offs, vals, &ec,
                                                &vc) == PHX_MC_OK);
      PHX_CHECK(des[0] == de_p1 && des[1] == de_p2);
      PHX_CHECK(offs[0] == 0 && offs[1] == 3 && offs[2] == 6);
      PHX_CHECK_NEAR(vals[0], 12.5, 1e-15);
      PHX_CHECK_NEAR(vals[1], -2.5, 1e-15);
      PHX_CHECK_NEAR(vals[2], 3.0, 1e-15);
      PHX_CHECK(vals[3] == 0.0);  // empty param default 0.0
      PHX_CHECK_NEAR(vals[4], 0.45, 1e-15);
      PHX_CHECK_NEAR(vals[5], 6.0, 1e-15);

      // 2b. O(1) single-DE lookup on Type 128 B-spline surface (start_param = 9, param_count = 0
      //     extracts all remaining knots + weights + poles + bounds).
      PHX_CHECK(phx_mc_iges_extract_param_reals(doc, 128, de_s1, 9, 0, 0, 0, nullptr, nullptr,
                                                nullptr, &ec, &vc) == PHX_MC_OK);
      PHX_CHECK(ec == 1 && vc == 28);
      int64_t s_offs[2] = {};
      std::vector<double> s_vals(28);
      PHX_CHECK(phx_mc_iges_extract_param_reals(doc, 128, de_s1, 9, 0, 1, 28, nullptr, s_offs,
                                                s_vals.data(), &ec, &vc) == PHX_MC_OK);
      PHX_CHECK(s_offs[0] == 0 && s_offs[1] == 28);
      PHX_CHECK(s_vals[2] == 1.0 && s_vals[27] == 1.0);

      // 2c. Capacity exceeded check.
      std::vector<double> tiny(4);
      PHX_CHECK(phx_mc_iges_extract_param_reals(doc, 128, de_s1, 9, 0, 1, 4, nullptr, s_offs,
                                                tiny.data(), &ec, &vc) == PHX_MC_CAPACITY_EXCEEDED);
      PHX_CHECK(ec == 1 && vc == 28);

      // 2d. String parameter refusal on DE 308 param 1 ("NAME").
      PHX_CHECK(phx_mc_iges_extract_param_reals(doc, 308, de_sub, 0, 3, 0, 0, nullptr, nullptr,
                                                nullptr, &ec, &vc) == PHX_MC_INVALID_INPUT);

      // 2e. Out-of-range explicit param_count refusal.
      PHX_CHECK(phx_mc_iges_extract_param_reals(doc, 116, de_p1, 0, 20, 0, 0, nullptr, nullptr,
                                                nullptr, &ec, &vc) == PHX_MC_INVALID_INPUT);

      phx_mc_iges_free(doc);
    }
  }
}

}  // namespace

int main() {
  test_step_schemas_and_values();
  test_step_complex_bspline_and_escapes();
  test_step_deep_nesting_non_recursive();
  test_step_refusals();
  test_step_nist_file_if_present();
  test_step_50k_face_stress();

  test_iges_valid_geometry_and_brep();
  test_iges_custom_delimiters();
  test_iges_refusals();
  test_codec_edge_case_regressions();
  test_bulk_numeric_extractors_capi();

  return phx::mc::test::finish("test_cad_codecs");
}
