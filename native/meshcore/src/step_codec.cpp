// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#include "step_codec.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_set>
#include <utility>

#include "phx_geom_base.h"

namespace phx::mc::codec {
namespace {

using detail::is_ascii_digit;
using detail::is_ascii_space;
using detail::parse_int64_strict;

constexpr bool is_ascii_alpha(unsigned char c) noexcept {
  return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

constexpr bool is_ascii_hex(unsigned char c) noexcept {
  return is_ascii_digit(c) || (c >= 'A' && c <= 'F') || (c >= 'a' && c <= 'f');
}

constexpr unsigned char ascii_upper(unsigned char c) noexcept {
  return (c >= 'a' && c <= 'z') ? static_cast<unsigned char>(c - ('a' - 'A')) : c;
}

constexpr uint32_t hex_value(unsigned char c) noexcept {
  if (c >= '0' && c <= '9') {
    return static_cast<uint32_t>(c - '0');
  }
  if (c >= 'A' && c <= 'F') {
    return static_cast<uint32_t>(c - 'A' + 10);
  }
  return static_cast<uint32_t>(c - 'a' + 10);
}

uint64_t hash_upper_ascii(std::string_view text) noexcept {
  uint64_t h = 14695981039346656037ULL;
  for (char ch : text) {
    h ^= static_cast<uint64_t>(ascii_upper(static_cast<unsigned char>(ch)));
    h *= 1099511628211ULL;
  }
  return h;
}

bool equals_upper_ascii(std::string_view canonical_upper, std::string_view raw) noexcept {
  if (canonical_upper.size() != raw.size()) {
    return false;
  }
  for (std::size_t i = 0; i < raw.size(); ++i) {
    if (static_cast<unsigned char>(canonical_upper[i]) !=
        ascii_upper(static_cast<unsigned char>(raw[i]))) {
      return false;
    }
  }
  return true;
}

uint64_t hash_id64(int64_t id) noexcept {
  uint64_t x = static_cast<uint64_t>(id);
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31U);
}

inline bool parse_double_strict(const char* first, const char* last, double& out) {
  return detail::parse_double_strict_ascii(first, last, out);
}

void append_utf8(uint32_t codepoint, std::string& out) {
  if (codepoint <= 0x7FU) {
    out.push_back(static_cast<char>(codepoint));
  } else if (codepoint <= 0x7FFU) {
    out.push_back(static_cast<char>(0xC0U | (codepoint >> 6U)));
    out.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
  } else if (codepoint <= 0xFFFFU) {
    out.push_back(static_cast<char>(0xE0U | (codepoint >> 12U)));
    out.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
  } else {
    out.push_back(static_cast<char>(0xF0U | (codepoint >> 18U)));
    out.push_back(static_cast<char>(0x80U | ((codepoint >> 12U) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
  }
}

// ISO-8859-1..9 (\PA\..\PI\) high-half (0xA0..0xFF) Unicode codepoint tables.
// 0xFFFF marks undefined positions in the standard.
inline constexpr uint16_t kIso8859Undefined = 0xFFFFU;
inline constexpr uint16_t kIso8859Tables[9][96] = {
    // \PA\ ISO-8859-1
    {
        0x00A0, 0x00A1, 0x00A2, 0x00A3, 0x00A4, 0x00A5, 0x00A6, 0x00A7, 0x00A8, 0x00A9, 0x00AA,
        0x00AB, 0x00AC, 0x00AD, 0x00AE, 0x00AF, 0x00B0, 0x00B1, 0x00B2, 0x00B3, 0x00B4, 0x00B5,
        0x00B6, 0x00B7, 0x00B8, 0x00B9, 0x00BA, 0x00BB, 0x00BC, 0x00BD, 0x00BE, 0x00BF, 0x00C0,
        0x00C1, 0x00C2, 0x00C3, 0x00C4, 0x00C5, 0x00C6, 0x00C7, 0x00C8, 0x00C9, 0x00CA, 0x00CB,
        0x00CC, 0x00CD, 0x00CE, 0x00CF, 0x00D0, 0x00D1, 0x00D2, 0x00D3, 0x00D4, 0x00D5, 0x00D6,
        0x00D7, 0x00D8, 0x00D9, 0x00DA, 0x00DB, 0x00DC, 0x00DD, 0x00DE, 0x00DF, 0x00E0, 0x00E1,
        0x00E2, 0x00E3, 0x00E4, 0x00E5, 0x00E6, 0x00E7, 0x00E8, 0x00E9, 0x00EA, 0x00EB, 0x00EC,
        0x00ED, 0x00EE, 0x00EF, 0x00F0, 0x00F1, 0x00F2, 0x00F3, 0x00F4, 0x00F5, 0x00F6, 0x00F7,
        0x00F8, 0x00F9, 0x00FA, 0x00FB, 0x00FC, 0x00FD, 0x00FE, 0x00FF,
    },
    // \PB\ ISO-8859-2
    {
        0x00A0, 0x0104, 0x02D8, 0x0141, 0x00A4, 0x013D, 0x015A, 0x00A7, 0x00A8, 0x0160, 0x015E,
        0x0164, 0x0179, 0x00AD, 0x017D, 0x017B, 0x00B0, 0x0105, 0x02DB, 0x0142, 0x00B4, 0x013E,
        0x015B, 0x02C7, 0x00B8, 0x0161, 0x015F, 0x0165, 0x017A, 0x02DD, 0x017E, 0x017C, 0x0154,
        0x00C1, 0x00C2, 0x0102, 0x00C4, 0x0139, 0x0106, 0x00C7, 0x010C, 0x00C9, 0x0118, 0x00CB,
        0x011A, 0x00CD, 0x00CE, 0x010E, 0x0110, 0x0143, 0x0147, 0x00D3, 0x00D4, 0x0150, 0x00D6,
        0x00D7, 0x0158, 0x016E, 0x00DA, 0x0170, 0x00DC, 0x00DD, 0x0162, 0x00DF, 0x0155, 0x00E1,
        0x00E2, 0x0103, 0x00E4, 0x013A, 0x0107, 0x00E7, 0x010D, 0x00E9, 0x0119, 0x00EB, 0x011B,
        0x00ED, 0x00EE, 0x010F, 0x0111, 0x0144, 0x0148, 0x00F3, 0x00F4, 0x0151, 0x00F6, 0x00F7,
        0x0159, 0x016F, 0x00FA, 0x0171, 0x00FC, 0x00FD, 0x0163, 0x02D9,
    },
    // \PC\ ISO-8859-3
    {
        0x00A0, 0x0126, 0x02D8, 0x00A3, 0x00A4, 0xFFFF, 0x0124, 0x00A7, 0x00A8, 0x0130, 0x015E,
        0x011E, 0x0134, 0x00AD, 0xFFFF, 0x017B, 0x00B0, 0x0127, 0x00B2, 0x00B3, 0x00B4, 0x00B5,
        0x0125, 0x00B7, 0x00B8, 0x0131, 0x015F, 0x011F, 0x0135, 0x00BD, 0xFFFF, 0x017C, 0x00C0,
        0x00C1, 0x00C2, 0xFFFF, 0x00C4, 0x010A, 0x0108, 0x00C7, 0x00C8, 0x00C9, 0x00CA, 0x00CB,
        0x00CC, 0x00CD, 0x00CE, 0x00CF, 0xFFFF, 0x00D1, 0x00D2, 0x00D3, 0x00D4, 0x0120, 0x00D6,
        0x00D7, 0x011C, 0x00D9, 0x00DA, 0x00DB, 0x00DC, 0x016C, 0x015C, 0x00DF, 0x00E0, 0x00E1,
        0x00E2, 0xFFFF, 0x00E4, 0x010B, 0x0109, 0x00E7, 0x00E8, 0x00E9, 0x00EA, 0x00EB, 0x00EC,
        0x00ED, 0x00EE, 0x00EF, 0xFFFF, 0x00F1, 0x00F2, 0x00F3, 0x00F4, 0x0121, 0x00F6, 0x00F7,
        0x011D, 0x00F9, 0x00FA, 0x00FB, 0x00FC, 0x016D, 0x015D, 0x02D9,
    },
    // \PD\ ISO-8859-4
    {
        0x00A0, 0x0104, 0x0138, 0x0156, 0x00A4, 0x0128, 0x013B, 0x00A7, 0x00A8, 0x0160, 0x0112,
        0x0122, 0x0166, 0x00AD, 0x017D, 0x00AF, 0x00B0, 0x0105, 0x02DB, 0x0157, 0x00B4, 0x0129,
        0x013C, 0x02C7, 0x00B8, 0x0161, 0x0113, 0x0123, 0x0167, 0x014A, 0x017E, 0x014B, 0x0100,
        0x00C1, 0x00C2, 0x00C3, 0x00C4, 0x00C5, 0x00C6, 0x012E, 0x010C, 0x00C9, 0x0118, 0x00CB,
        0x0116, 0x00CD, 0x00CE, 0x012A, 0x0110, 0x0145, 0x014C, 0x0136, 0x00D4, 0x00D5, 0x00D6,
        0x00D7, 0x00D8, 0x0172, 0x00DA, 0x00DB, 0x00DC, 0x0168, 0x016A, 0x00DF, 0x0101, 0x00E1,
        0x00E2, 0x00E3, 0x00E4, 0x00E5, 0x00E6, 0x012F, 0x010D, 0x00E9, 0x0119, 0x00EB, 0x0117,
        0x00ED, 0x00EE, 0x012B, 0x0111, 0x0146, 0x014D, 0x0137, 0x00F4, 0x00F5, 0x00F6, 0x00F7,
        0x00F8, 0x0173, 0x00FA, 0x00FB, 0x00FC, 0x0169, 0x016B, 0x02D9,
    },
    // \PE\ ISO-8859-5
    {
        0x00A0, 0x0401, 0x0402, 0x0403, 0x0404, 0x0405, 0x0406, 0x0407, 0x0408, 0x0409, 0x040A,
        0x040B, 0x040C, 0x00AD, 0x040E, 0x040F, 0x0410, 0x0411, 0x0412, 0x0413, 0x0414, 0x0415,
        0x0416, 0x0417, 0x0418, 0x0419, 0x041A, 0x041B, 0x041C, 0x041D, 0x041E, 0x041F, 0x0420,
        0x0421, 0x0422, 0x0423, 0x0424, 0x0425, 0x0426, 0x0427, 0x0428, 0x0429, 0x042A, 0x042B,
        0x042C, 0x042D, 0x042E, 0x042F, 0x0430, 0x0431, 0x0432, 0x0433, 0x0434, 0x0435, 0x0436,
        0x0437, 0x0438, 0x0439, 0x043A, 0x043B, 0x043C, 0x043D, 0x043E, 0x043F, 0x0440, 0x0441,
        0x0442, 0x0443, 0x0444, 0x0445, 0x0446, 0x0447, 0x0448, 0x0449, 0x044A, 0x044B, 0x044C,
        0x044D, 0x044E, 0x044F, 0x2116, 0x0451, 0x0452, 0x0453, 0x0454, 0x0455, 0x0456, 0x0457,
        0x0458, 0x0459, 0x045A, 0x045B, 0x045C, 0x00A7, 0x045E, 0x045F,
    },
    // \PF\ ISO-8859-6
    {
        0x00A0, 0xFFFF, 0xFFFF, 0xFFFF, 0x00A4, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF,
        0xFFFF, 0x060C, 0x00AD, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF,
        0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0x061B, 0xFFFF, 0xFFFF, 0xFFFF, 0x061F, 0xFFFF,
        0x0621, 0x0622, 0x0623, 0x0624, 0x0625, 0x0626, 0x0627, 0x0628, 0x0629, 0x062A, 0x062B,
        0x062C, 0x062D, 0x062E, 0x062F, 0x0630, 0x0631, 0x0632, 0x0633, 0x0634, 0x0635, 0x0636,
        0x0637, 0x0638, 0x0639, 0x063A, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0x0640, 0x0641,
        0x0642, 0x0643, 0x0644, 0x0645, 0x0646, 0x0647, 0x0648, 0x0649, 0x064A, 0x064B, 0x064C,
        0x064D, 0x064E, 0x064F, 0x0650, 0x0651, 0x0652, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF,
        0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF,
    },
    // \PG\ ISO-8859-7
    {
        0x00A0, 0x2018, 0x2019, 0x00A3, 0x20AC, 0x20AF, 0x00A6, 0x00A7, 0x00A8, 0x00A9, 0x037A,
        0x00AB, 0x00AC, 0x00AD, 0xFFFF, 0x2015, 0x00B0, 0x00B1, 0x00B2, 0x00B3, 0x0384, 0x0385,
        0x0386, 0x00B7, 0x0388, 0x0389, 0x038A, 0x00BB, 0x038C, 0x00BD, 0x038E, 0x038F, 0x0390,
        0x0391, 0x0392, 0x0393, 0x0394, 0x0395, 0x0396, 0x0397, 0x0398, 0x0399, 0x039A, 0x039B,
        0x039C, 0x039D, 0x039E, 0x039F, 0x03A0, 0x03A1, 0xFFFF, 0x03A3, 0x03A4, 0x03A5, 0x03A6,
        0x03A7, 0x03A8, 0x03A9, 0x03AA, 0x03AB, 0x03AC, 0x03AD, 0x03AE, 0x03AF, 0x03B0, 0x03B1,
        0x03B2, 0x03B3, 0x03B4, 0x03B5, 0x03B6, 0x03B7, 0x03B8, 0x03B9, 0x03BA, 0x03BB, 0x03BC,
        0x03BD, 0x03BE, 0x03BF, 0x03C0, 0x03C1, 0x03C2, 0x03C3, 0x03C4, 0x03C5, 0x03C6, 0x03C7,
        0x03C8, 0x03C9, 0x03CA, 0x03CB, 0x03CC, 0x03CD, 0x03CE, 0xFFFF,
    },
    // \PH\ ISO-8859-8
    {
        0x00A0, 0xFFFF, 0x00A2, 0x00A3, 0x00A4, 0x00A5, 0x00A6, 0x00A7, 0x00A8, 0x00A9, 0x00D7,
        0x00AB, 0x00AC, 0x00AD, 0x00AE, 0x00AF, 0x00B0, 0x00B1, 0x00B2, 0x00B3, 0x00B4, 0x00B5,
        0x00B6, 0x00B7, 0x00B8, 0x00B9, 0x00F7, 0x00BB, 0x00BC, 0x00BD, 0x00BE, 0xFFFF, 0xFFFF,
        0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF,
        0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF,
        0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0x2017, 0x05D0, 0x05D1,
        0x05D2, 0x05D3, 0x05D4, 0x05D5, 0x05D6, 0x05D7, 0x05D8, 0x05D9, 0x05DA, 0x05DB, 0x05DC,
        0x05DD, 0x05DE, 0x05DF, 0x05E0, 0x05E1, 0x05E2, 0x05E3, 0x05E4, 0x05E5, 0x05E6, 0x05E7,
        0x05E8, 0x05E9, 0x05EA, 0xFFFF, 0xFFFF, 0x200E, 0x200F, 0xFFFF,
    },
    // \PI\ ISO-8859-9
    {
        0x00A0, 0x00A1, 0x00A2, 0x00A3, 0x00A4, 0x00A5, 0x00A6, 0x00A7, 0x00A8, 0x00A9, 0x00AA,
        0x00AB, 0x00AC, 0x00AD, 0x00AE, 0x00AF, 0x00B0, 0x00B1, 0x00B2, 0x00B3, 0x00B4, 0x00B5,
        0x00B6, 0x00B7, 0x00B8, 0x00B9, 0x00BA, 0x00BB, 0x00BC, 0x00BD, 0x00BE, 0x00BF, 0x00C0,
        0x00C1, 0x00C2, 0x00C3, 0x00C4, 0x00C5, 0x00C6, 0x00C7, 0x00C8, 0x00C9, 0x00CA, 0x00CB,
        0x00CC, 0x00CD, 0x00CE, 0x00CF, 0x011E, 0x00D1, 0x00D2, 0x00D3, 0x00D4, 0x00D5, 0x00D6,
        0x00D7, 0x00D8, 0x00D9, 0x00DA, 0x00DB, 0x00DC, 0x0130, 0x015E, 0x00DF, 0x00E0, 0x00E1,
        0x00E2, 0x00E3, 0x00E4, 0x00E5, 0x00E6, 0x00E7, 0x00E8, 0x00E9, 0x00EA, 0x00EB, 0x00EC,
        0x00ED, 0x00EE, 0x00EF, 0x011F, 0x00F1, 0x00F2, 0x00F3, 0x00F4, 0x00F5, 0x00F6, 0x00F7,
        0x00F8, 0x00F9, 0x00FA, 0x00FB, 0x00FC, 0x0131, 0x015F, 0x00FF,
    },
};

// Validate (and optionally decode) Part-21 string body inside enclosing '...'.
// Operates directly on the raw quoted slice, collapsing '' -> ' on the fly.
bool process_step_string(std::string_view raw_quoted, std::string* decoded_out,
                         std::string* error_message) {
  if (raw_quoted.size() < 2 || raw_quoted.front() != '\'' || raw_quoted.back() != '\'') {
    if (error_message != nullptr) {
      *error_message = "STEP string literal must be enclosed in single quotes.";
    }
    return false;
  }
  const char* p = raw_quoted.data() + 1;
  const char* end = raw_quoted.data() + raw_quoted.size() - 1;
  if (decoded_out != nullptr) {
    decoded_out->clear();
    decoded_out->reserve(static_cast<std::size_t>(end - p));
  }

  auto next_logical = [&](const char*& cursor, unsigned char& ch) -> bool {
    while (cursor < end && (*cursor == '\r' || *cursor == '\n')) {
      ++cursor;
    }
    if (cursor >= end) {
      return false;
    }
    ch = static_cast<unsigned char>(*cursor++);
    if (ch < 0x20U || ch >= 0x7FU) {
      return false;
    }
    if (ch == '\'') {
      while (cursor < end && (*cursor == '\r' || *cursor == '\n')) {
        ++cursor;
      }
      if (cursor >= end || *cursor != '\'') {
        return false;
      }
      ++cursor;
    }
    return true;
  };

  auto peek_logical = [&](const char* cursor, std::size_t k, unsigned char& ch) -> bool {
    for (std::size_t i = 0; i <= k; ++i) {
      if (!next_logical(cursor, ch)) {
        return false;
      }
    }
    return true;
  };

  uint32_t codepage = 0U;  // Default \PA\ (ISO-8859-1) per ISO 10303-21.

  while (p < end) {
    while (p < end && (*p == '\r' || *p == '\n')) {
      ++p;
    }
    if (p >= end) {
      break;
    }
    unsigned char ch = 0;
    if (!next_logical(p, ch)) {
      if (error_message != nullptr) {
        *error_message = "Invalid character or unescaped single quote inside STEP string literal.";
      }
      return false;
    }
    if (ch != '\\') {
      if (decoded_out != nullptr) {
        decoded_out->push_back(static_cast<char>(ch));
      }
      continue;
    }

    unsigned char c1 = 0;
    if (!peek_logical(p, 0, c1)) {
      if (error_message != nullptr) {
        *error_message = "Invalid trailing backslash escape in STEP string.";
      }
      return false;
    }
    if (c1 == '\\') {
      next_logical(p, c1);
      if (decoded_out != nullptr) {
        decoded_out->push_back('\\');
      }
      continue;
    }

    unsigned char c2 = 0;
    unsigned char c3 = 0;
    if (c1 == 'X' && peek_logical(p, 1, c2) && (c2 == '2' || c2 == '4') && peek_logical(p, 2, c3) &&
        c3 == '\\') {
      const uint32_t width = (c2 == '2') ? 4U : 8U;
      next_logical(p, c1);
      next_logical(p, c2);
      next_logical(p, c3);
      uint32_t digit_count = 0;
      uint32_t codepoint = 0;
      bool closed = false;
      while (p < end) {
        while (p < end && (*p == '\r' || *p == '\n')) {
          ++p;
        }
        if (p >= end) {
          break;
        }
        unsigned char d0 = 0;
        unsigned char d1 = 0;
        unsigned char d2 = 0;
        unsigned char d3 = 0;
        if (peek_logical(p, 0, d0) && d0 == '\\' && peek_logical(p, 1, d1) && d1 == 'X' &&
            peek_logical(p, 2, d2) && d2 == '0' && peek_logical(p, 3, d3) && d3 == '\\') {
          next_logical(p, d0);
          next_logical(p, d1);
          next_logical(p, d2);
          next_logical(p, d3);
          closed = true;
          break;
        }
        unsigned char hx = 0;
        if (!next_logical(p, hx) || !is_ascii_hex(hx)) {
          if (error_message != nullptr) {
            *error_message = "Invalid hex digit inside \\X2\\/\\X4\\ string escape.";
          }
          return false;
        }
        codepoint = (codepoint << 4U) | hex_value(hx);
        ++digit_count;
        if (digit_count == width) {
          if (codepoint > 0x10FFFFU || (codepoint >= 0xD800U && codepoint <= 0xDFFFU)) {
            if (error_message != nullptr) {
              *error_message =
                  "Unicode codepoint is a UTF-16 surrogate or out of range in \\X2\\/\\X4\\ "
                  "escape.";
            }
            return false;
          }
          if (decoded_out != nullptr) {
            append_utf8(codepoint, *decoded_out);
          }
          codepoint = 0;
          digit_count = 0;
        }
      }
      if (!closed || digit_count != 0) {
        if (error_message != nullptr) {
          *error_message = "Invalid \\X2\\/\\X4\\ string escape.";
        }
        return false;
      }
      continue;
    }

    if (c1 == 'X' && peek_logical(p, 1, c2) && c2 == '\\') {
      unsigned char h1 = 0;
      unsigned char h2 = 0;
      if (!peek_logical(p, 2, h1) || !peek_logical(p, 3, h2) || !is_ascii_hex(h1) ||
          !is_ascii_hex(h2)) {
        if (error_message != nullptr) {
          *error_message = "Invalid \\X\\ hex string escape.";
        }
        return false;
      }
      next_logical(p, c1);
      next_logical(p, c2);
      next_logical(p, h1);
      next_logical(p, h2);
      if (decoded_out != nullptr) {
        append_utf8((hex_value(h1) << 4U) | hex_value(h2), *decoded_out);
      }
      continue;
    }

    if (c1 == 'S' && peek_logical(p, 1, c2) && c2 == '\\') {
      unsigned char sc = 0;
      if (!peek_logical(p, 2, sc) || sc < 0x20U || sc >= 0x7FU) {
        if (error_message != nullptr) {
          *error_message = "Invalid \\S\\ string escape.";
        }
        return false;
      }
      const uint16_t mapped = kIso8859Tables[codepage][static_cast<std::size_t>(sc - 0x20U)];
      if (mapped == kIso8859Undefined) {
        if (error_message != nullptr) {
          *error_message = "Undefined character in selected ISO-8859 codepage for \\S\\ escape.";
        }
        return false;
      }
      next_logical(p, c1);
      next_logical(p, c2);
      next_logical(p, sc);
      if (decoded_out != nullptr) {
        append_utf8(static_cast<uint32_t>(mapped), *decoded_out);
      }
      continue;
    }

    if (c1 == 'P' && peek_logical(p, 1, c2) && c2 >= 'A' && c2 <= 'I' && peek_logical(p, 2, c3) &&
        c3 == '\\') {
      next_logical(p, c1);
      next_logical(p, c2);
      next_logical(p, c3);
      codepage = static_cast<uint32_t>(c2 - 'A');
      continue;
    }

    if (error_message != nullptr) {
      *error_message = "Invalid string escape.";
    }
    return false;
  }
  return true;
}

void rehash_type_table(StepDocument& doc, uint32_t new_capacity) {
  doc.type_table.assign(new_capacity, kInvalidIndex);
  const uint32_t mask = new_capacity - 1U;
  for (uint32_t id = 0; id < static_cast<uint32_t>(doc.type_names.size()); ++id) {
    uint32_t slot = static_cast<uint32_t>(hash_upper_ascii(doc.type_names[id])) & mask;
    while (doc.type_table[slot] != kInvalidIndex) {
      slot = (slot + 1U) & mask;
    }
    doc.type_table[slot] = id;
  }
}

uint32_t intern_type_name(StepDocument& doc, std::string_view raw_ascii) {
  if (doc.type_table.empty()) {
    rehash_type_table(doc, 64U);
  } else if ((doc.type_names.size() + 1U) * 10U >= doc.type_table.size() * 7U) {
    rehash_type_table(doc, static_cast<uint32_t>(doc.type_table.size() * 2U));
  }
  const uint32_t mask = static_cast<uint32_t>(doc.type_table.size() - 1U);
  uint32_t slot = static_cast<uint32_t>(hash_upper_ascii(raw_ascii)) & mask;
  while (doc.type_table[slot] != kInvalidIndex) {
    const uint32_t existing = doc.type_table[slot];
    if (equals_upper_ascii(doc.type_names[existing], raw_ascii)) {
      return existing;
    }
    slot = (slot + 1U) & mask;
  }
  const uint32_t new_id = static_cast<uint32_t>(doc.type_names.size());
  std::string upper;
  upper.resize(raw_ascii.size());
  for (std::size_t i = 0; i < raw_ascii.size(); ++i) {
    upper[i] = static_cast<char>(ascii_upper(static_cast<unsigned char>(raw_ascii[i])));
  }
  doc.type_names.push_back(std::move(upper));
  doc.type_table[slot] = new_id;
  return new_id;
}

void rehash_id_table(StepDocument& doc, uint32_t new_capacity) {
  doc.id_table.assign(new_capacity, StepIdSlot{});
  const uint32_t mask = new_capacity - 1U;
  for (uint32_t row = 0; row < static_cast<uint32_t>(doc.entities.size()); ++row) {
    const int64_t id = doc.entities[row].id;
    uint32_t slot = static_cast<uint32_t>(hash_id64(id)) & mask;
    while (doc.id_table[slot].row != kInvalidIndex) {
      slot = (slot + 1U) & mask;
    }
    doc.id_table[slot] = StepIdSlot{id, row};
  }
}

bool insert_entity_id(StepDocument& doc, int64_t id, uint32_t row) {
  if (doc.id_table.empty()) {
    rehash_id_table(doc, 256U);
  } else if ((doc.entities.size() + 1U) * 10U >= doc.id_table.size() * 6U) {
    rehash_id_table(doc, static_cast<uint32_t>(doc.id_table.size() * 2U));
  }
  const uint32_t mask = static_cast<uint32_t>(doc.id_table.size() - 1U);
  uint32_t slot = static_cast<uint32_t>(hash_id64(id)) & mask;
  while (doc.id_table[slot].row != kInvalidIndex) {
    if (doc.id_table[slot].id == id) {
      return false;
    }
    slot = (slot + 1U) & mask;
  }
  doc.id_table[slot] = StepIdSlot{id, row};
  return true;
}

enum class TokenKind : uint8_t {
  kEof = 0,
  kRef,
  kReal,
  kInt,
  kString,
  kBinary,
  kEnum,
  kKeyword,
  kLParen,
  kRParen,
  kComma,
  kSemicolon,
  kEquals,
  kDollar,
  kStar,
};

struct Token {
  TokenKind kind = TokenKind::kEof;
  Span span{};
  int64_t int_val = 0;
  double real_val = 0.0;
  bool has_backslash = false;
};

class StepLexer {
 public:
  StepLexer(const char* data, uint32_t length) noexcept : data_(data), length_(length) {}

  bool next(Token& out, StepParseError& error) {
    if (has_peeked_) {
      out = peeked_;
      has_peeked_ = false;
      return true;
    }
    return scan(out, error);
  }

  bool peek(Token& out, StepParseError& error) {
    if (!has_peeked_) {
      if (!scan(peeked_, error)) {
        return false;
      }
      has_peeked_ = true;
    }
    out = peeked_;
    return true;
  }

  std::string_view text(const Token& tok) const noexcept { return tok.span.slice(data_); }

  uint32_t position() const noexcept { return pos_; }

 private:
  bool skip_whitespace_and_comments(StepParseError& error) {
    while (pos_ < length_) {
      const unsigned char c = static_cast<unsigned char>(data_[pos_]);
      if (is_ascii_space(c)) {
        ++pos_;
        continue;
      }
      if (c == '/' && pos_ + 1U < length_ && data_[pos_ + 1U] == '*') {
        const uint32_t comment_start = pos_;
        pos_ += 2U;
        bool closed = false;
        while (pos_ + 1U < length_) {
          if (data_[pos_] == '*' && data_[pos_ + 1U] == '/') {
            pos_ += 2U;
            closed = true;
            break;
          }
          ++pos_;
        }
        if (!closed) {
          error.kind = StepErrorKind::kUnterminatedComment;
          error.byte_offset = comment_start;
          error.message = "Unterminated /* ... */ comment in STEP input.";
          return false;
        }
        continue;
      }
      break;
    }
    return true;
  }

  bool scan(Token& out, StepParseError& error) {
    out = Token{};
    if (!skip_whitespace_and_comments(error)) {
      return false;
    }
    if (pos_ >= length_) {
      out.kind = TokenKind::kEof;
      out.span = Span{pos_, 0};
      return true;
    }

    const uint32_t start = pos_;
    const unsigned char c = static_cast<unsigned char>(data_[pos_]);
    if (c >= 0x80U) {
      error.kind = StepErrorKind::kMalformedSyntax;
      error.byte_offset = start;
      error.message = "STEP tokens must use the Part 21 ASCII character repertoire.";
      return false;
    }

    switch (c) {
      case '(':
        ++pos_;
        out.kind = TokenKind::kLParen;
        out.span = Span{start, 1};
        return true;
      case ')':
        ++pos_;
        out.kind = TokenKind::kRParen;
        out.span = Span{start, 1};
        return true;
      case ',':
        ++pos_;
        out.kind = TokenKind::kComma;
        out.span = Span{start, 1};
        return true;
      case ';':
        ++pos_;
        out.kind = TokenKind::kSemicolon;
        out.span = Span{start, 1};
        return true;
      case '=':
        ++pos_;
        out.kind = TokenKind::kEquals;
        out.span = Span{start, 1};
        return true;
      case '$':
        ++pos_;
        out.kind = TokenKind::kDollar;
        out.span = Span{start, 1};
        return true;
      case '*':
        ++pos_;
        out.kind = TokenKind::kStar;
        out.span = Span{start, 1};
        return true;
      case '#': {
        ++pos_;
        const uint32_t digits_start = pos_;
        while (pos_ < length_ && is_ascii_digit(static_cast<unsigned char>(data_[pos_]))) {
          ++pos_;
        }
        if (pos_ == digits_start) {
          error.kind = StepErrorKind::kMalformedSyntax;
          error.byte_offset = start;
          error.message = "Expected digits after '#' in STEP instance reference.";
          return false;
        }
        int64_t id = 0;
        if (!parse_int64_strict(data_ + digits_start, data_ + pos_, id) || id <= 0) {
          error.kind = StepErrorKind::kInvalidEntityId;
          error.entity_id = id;
          error.byte_offset = start;
          error.message = "STEP entity instance identifier must be a positive 64-bit integer.";
          return false;
        }
        out.kind = TokenKind::kRef;
        out.span = Span{start, pos_ - start};
        out.int_val = id;
        return true;
      }
      case '\'': {
        ++pos_;
        bool has_bs = false;
        bool closed = false;
        while (pos_ < length_) {
          const unsigned char ch = static_cast<unsigned char>(data_[pos_]);
          if (ch == '\r' || ch == '\n') {
            // ISO 10303-21 §5.6: CR and LF are legal line-wrapping characters
            // inside Part 21 string literals and are ignored during lexing.
            ++pos_;
            continue;
          }
          if (ch < 0x20U || ch >= 0x7FU) {
            error.kind = StepErrorKind::kMalformedSyntax;
            error.byte_offset = pos_;
            error.message = "STEP string literals must use the printable Part 21 ASCII repertoire.";
            return false;
          }
          if (ch == '\\') {
            has_bs = true;
            ++pos_;
            continue;
          }
          if (ch == '\'') {
            ++pos_;
            uint32_t probe = pos_;
            while (probe < length_ && (data_[probe] == '\r' || data_[probe] == '\n')) {
              ++probe;
            }
            if (probe < length_ && data_[probe] == '\'') {
              pos_ = probe + 1U;
              continue;
            }
            closed = true;
            break;
          }
          ++pos_;
        }
        if (!closed) {
          error.kind = StepErrorKind::kUnterminatedString;
          error.byte_offset = start;
          error.message = "Unterminated string literal in STEP input.";
          return false;
        }
        out.kind = TokenKind::kString;
        out.span = Span{start, pos_ - start};
        out.has_backslash = has_bs;
        if (has_bs) {
          std::string escape_err;
          if (!process_step_string(out.span.slice(data_), nullptr, &escape_err)) {
            error.kind = StepErrorKind::kInvalidStringEscape;
            error.byte_offset = start;
            error.message = std::move(escape_err);
            return false;
          }
        }
        return true;
      }
      case '"': {
        ++pos_;
        bool closed = false;
        while (pos_ < length_) {
          const unsigned char ch = static_cast<unsigned char>(data_[pos_]);
          if (ch == '"') {
            ++pos_;
            closed = true;
            break;
          }
          if (!is_ascii_hex(ch)) {
            error.kind = StepErrorKind::kMalformedSyntax;
            error.byte_offset = pos_;
            error.message = "STEP binary literal must contain hexadecimal digits.";
            return false;
          }
          ++pos_;
        }
        if (!closed) {
          error.kind = StepErrorKind::kUnterminatedString;
          error.byte_offset = start;
          error.message = "Unterminated binary literal in STEP input.";
          return false;
        }
        out.kind = TokenKind::kBinary;
        out.span = Span{start, pos_ - start};
        return true;
      }
      case '.': {
        ++pos_;
        if (pos_ >= length_) {
          error.kind = StepErrorKind::kMalformedSyntax;
          error.byte_offset = start;
          error.message = "Unterminated STEP enumeration literal.";
          return false;
        }
        const unsigned char first = static_cast<unsigned char>(data_[pos_]);
        if (!is_ascii_alpha(first) && first != '_') {
          error.kind = StepErrorKind::kMalformedSyntax;
          error.byte_offset = start;
          error.message = "Invalid STEP enumeration literal.";
          return false;
        }
        ++pos_;
        while (pos_ < length_) {
          const unsigned char ch = static_cast<unsigned char>(data_[pos_]);
          if (is_ascii_alpha(ch) || is_ascii_digit(ch) || ch == '_') {
            ++pos_;
          } else {
            break;
          }
        }
        if (pos_ >= length_ || data_[pos_] != '.') {
          error.kind = StepErrorKind::kMalformedSyntax;
          error.byte_offset = start;
          error.message = "Expected closing '.' in STEP enumeration literal.";
          return false;
        }
        ++pos_;
        out.kind = TokenKind::kEnum;
        out.span = Span{start, pos_ - start};
        return true;
      }
      default:
        break;
    }

    // Signed or unsigned integer / real literal.
    if (c == '+' || c == '-' || is_ascii_digit(c)) {
      if (c == '+' || c == '-') {
        ++pos_;
      }
      const uint32_t int_digits_start = pos_;
      while (pos_ < length_ && is_ascii_digit(static_cast<unsigned char>(data_[pos_]))) {
        ++pos_;
      }
      if (pos_ == int_digits_start) {
        error.kind = StepErrorKind::kMalformedNumber;
        error.byte_offset = start;
        error.message = "Expected digits after sign in STEP numeric literal.";
        return false;
      }
      if (pos_ < length_ && data_[pos_] == '.') {
        ++pos_;
        while (pos_ < length_ && is_ascii_digit(static_cast<unsigned char>(data_[pos_]))) {
          ++pos_;
        }
        if (pos_ < length_ && (data_[pos_] == 'E' || data_[pos_] == 'e')) {
          ++pos_;
          if (pos_ < length_ && (data_[pos_] == '+' || data_[pos_] == '-')) {
            ++pos_;
          }
          const uint32_t exp_start = pos_;
          while (pos_ < length_ && is_ascii_digit(static_cast<unsigned char>(data_[pos_]))) {
            ++pos_;
          }
          if (pos_ == exp_start) {
            error.kind = StepErrorKind::kMalformedNumber;
            error.byte_offset = start;
            error.message = "Missing exponent digits in STEP real literal.";
            return false;
          }
        }
        double val = 0.0;
        if (!parse_double_strict(data_ + start, data_ + pos_, val)) {
          error.kind = StepErrorKind::kMalformedNumber;
          error.byte_offset = start;
          error.message = "STEP real literal is non-finite or out of IEEE-754 binary64 range.";
          return false;
        }
        out.kind = TokenKind::kReal;
        out.span = Span{start, pos_ - start};
        out.real_val = val;
        return true;
      }
      int64_t val = 0;
      if (!parse_int64_strict(data_ + start, data_ + pos_, val)) {
        error.kind = StepErrorKind::kMalformedNumber;
        error.byte_offset = start;
        error.message = "STEP integer literal overflows signed 64-bit integer range.";
        return false;
      }
      out.kind = TokenKind::kInt;
      out.span = Span{start, pos_ - start};
      out.int_val = val;
      return true;
    }

    // Keyword (standard or user-defined !KEYWORD; allows '-' for ISO-10303-21).
    if (c == '!' || is_ascii_alpha(c) || c == '_') {
      if (c == '!') {
        ++pos_;
        if (pos_ >= length_) {
          error.kind = StepErrorKind::kMalformedSyntax;
          error.byte_offset = start;
          error.message = "Expected keyword identifier after '!'.";
          return false;
        }
        const unsigned char next_c = static_cast<unsigned char>(data_[pos_]);
        if (!is_ascii_alpha(next_c) && next_c != '_') {
          error.kind = StepErrorKind::kMalformedSyntax;
          error.byte_offset = start;
          error.message = "Expected keyword identifier after '!'.";
          return false;
        }
      }
      ++pos_;
      while (pos_ < length_) {
        const unsigned char ch = static_cast<unsigned char>(data_[pos_]);
        if (is_ascii_alpha(ch) || is_ascii_digit(ch) || ch == '_' || ch == '-') {
          ++pos_;
        } else {
          break;
        }
      }
      out.kind = TokenKind::kKeyword;
      out.span = Span{start, pos_ - start};
      return true;
    }

    error.kind = StepErrorKind::kMalformedSyntax;
    error.byte_offset = start;
    error.message = "Unrecognized Part 21 token.";
    return false;
  }

  const char* data_ = nullptr;
  uint32_t length_ = 0;
  uint32_t pos_ = 0;
  bool has_peeked_ = false;
  Token peeked_{};
};

struct ParseFrame {
  enum class Kind : uint8_t { kList, kTyped };
  Kind kind = Kind::kList;
  uint32_t type_name_id = kInvalidIndex;
  uint32_t value_base = 0;
  uint32_t start_offset = 0;
};

class StepParser {
 public:
  StepParser(const char* data, uint32_t length, StepDocument& doc, StepParseError& error)
      : lexer_(data, length), doc_(doc), error_(error) {
    frames_.reserve(32);
    stack_values_.reserve(64);
  }

  bool parse_file() {
    if (!expect_exact_keyword("ISO-10303-21") || !expect_token(TokenKind::kSemicolon, ";")) {
      return false;
    }
    if (!expect_exact_keyword("HEADER") || !expect_token(TokenKind::kSemicolon, ";")) {
      return false;
    }

    while (true) {
      Token tok{};
      if (!lexer_.peek(tok, error_)) {
        return false;
      }
      if (tok.kind == TokenKind::kKeyword && lexer_.text(tok) == "ENDSEC") {
        break;
      }
      if (tok.kind == TokenKind::kEof) {
        return fail_eof("Unexpected end of file inside HEADER section.");
      }
      StepEntityPart rec{};
      if (!parse_record(rec, 0) || !expect_token(TokenKind::kSemicolon, ";")) {
        return false;
      }
      doc_.header_records.push_back(rec);
    }

    if (!expect_exact_keyword("ENDSEC") || !expect_token(TokenKind::kSemicolon, ";")) {
      return false;
    }
    if (!expect_exact_keyword("DATA")) {
      return false;
    }

    // Optional ISO-10303-21 Ed.3 DATA(...) section parameter list.
    Token after_data{};
    if (!lexer_.peek(after_data, error_)) {
      return false;
    }
    if (after_data.kind == TokenKind::kLParen) {
      const std::size_t saved_values = doc_.values.size();
      uint32_t dummy_offset = 0;
      uint32_t dummy_count = 0;
      if (!parse_param_list(dummy_offset, dummy_count, 0)) {
        return false;
      }
      doc_.values.resize(saved_values);
    }
    if (!expect_token(TokenKind::kSemicolon, ";")) {
      return false;
    }

    // Rough heuristic reservation to minimize reallocations on large assemblies.
    const std::size_t est_entities =
        std::max<std::size_t>(64U, static_cast<std::size_t>(doc_.source_length) / 56U);
    doc_.entities.reserve(est_entities);
    doc_.parts.reserve(est_entities);
    doc_.values.reserve(est_entities * 4U);
    uint32_t id_cap = 256U;
    while (static_cast<std::size_t>(id_cap) * 6U < est_entities * 10U && id_cap < (1U << 30U)) {
      id_cap <<= 1U;
    }
    rehash_id_table(doc_, id_cap);

    while (true) {
      Token tok{};
      if (!lexer_.peek(tok, error_)) {
        return false;
      }
      if (tok.kind == TokenKind::kKeyword && lexer_.text(tok) == "ENDSEC") {
        break;
      }
      if (tok.kind == TokenKind::kEof) {
        return fail_eof("Unexpected end of file inside DATA section.");
      }
      if (!parse_entity_instance()) {
        return false;
      }
    }

    if (!expect_exact_keyword("ENDSEC") || !expect_token(TokenKind::kSemicolon, ";")) {
      return false;
    }

    Token trailer{};
    if (!lexer_.peek(trailer, error_)) {
      return false;
    }
    if (trailer.kind == TokenKind::kKeyword && lexer_.text(trailer) == "DATA") {
      error_.kind = StepErrorKind::kUnsupportedMultipleDataSections;
      error_.byte_offset = trailer.span.offset;
      error_.message = "Multiple DATA sections are not supported.";
      return false;
    }

    if (!expect_exact_keyword("END-ISO-10303-21") || !expect_token(TokenKind::kSemicolon, ";")) {
      return false;
    }

    Token eof_tok{};
    if (!lexer_.peek(eof_tok, error_)) {
      return false;
    }
    if (eof_tok.kind != TokenKind::kEof) {
      error_.kind = StepErrorKind::kTrailingContent;
      error_.byte_offset = eof_tok.span.offset;
      error_.message = "Unexpected content follows END-ISO-10303-21;.";
      return false;
    }

    extract_header_info();
    return true;
  }

 private:
  bool fail_eof(const char* msg, int64_t entity_id = 0) {
    error_.kind = StepErrorKind::kMalformedSyntax;
    error_.entity_id = entity_id;
    error_.byte_offset = lexer_.position();
    error_.message = msg;
    return false;
  }

  bool expect_token(TokenKind kind, const char* expected_desc, int64_t entity_id = 0) {
    Token tok{};
    if (!lexer_.next(tok, error_)) {
      return false;
    }
    if (tok.kind != kind) {
      error_.kind = StepErrorKind::kMalformedSyntax;
      error_.entity_id = entity_id;
      error_.byte_offset = tok.span.offset;
      error_.message = std::string("Expected ") + expected_desc + " in STEP exchange structure.";
      return false;
    }
    return true;
  }

  bool expect_exact_keyword(std::string_view expected) {
    Token tok{};
    if (!lexer_.next(tok, error_)) {
      return false;
    }
    if (tok.kind != TokenKind::kKeyword || lexer_.text(tok) != expected) {
      error_.kind = StepErrorKind::kMalformedSyntax;
      error_.byte_offset = tok.span.offset;
      error_.message = "Expected keyword '" + std::string(expected) + "'.";
      return false;
    }
    return true;
  }

  bool parse_entity_instance() {
    Token ref_tok{};
    if (!lexer_.next(ref_tok, error_)) {
      return false;
    }
    if (ref_tok.kind != TokenKind::kRef) {
      error_.kind = StepErrorKind::kMalformedSyntax;
      error_.byte_offset = ref_tok.span.offset;
      error_.message = "Expected entity instance reference (#id) in DATA section.";
      return false;
    }
    const int64_t entity_id = ref_tok.int_val;
    const uint32_t row = static_cast<uint32_t>(doc_.entities.size());
    if (!insert_entity_id(doc_, entity_id, row)) {
      error_.kind = StepErrorKind::kDuplicateEntityId;
      error_.entity_id = entity_id;
      error_.byte_offset = ref_tok.span.offset;
      error_.message =
          "Duplicate STEP entity instance identifier #" + std::to_string(entity_id) + ".";
      return false;
    }
    if (!expect_token(TokenKind::kEquals, "'='", entity_id)) {
      return false;
    }

    Token next_tok{};
    if (!lexer_.peek(next_tok, error_)) {
      return false;
    }

    const uint32_t part_offset = static_cast<uint32_t>(doc_.parts.size());
    uint32_t is_complex = 0;

    if (next_tok.kind == TokenKind::kLParen) {
      is_complex = 1;
      Token lp{};
      lexer_.next(lp, error_);
      ++complex_gen_;
      if (complex_gen_ == 0U) {
        part_seen_gen_.assign(part_seen_gen_.size(), 0U);
        complex_gen_ = 1U;
      }
      while (true) {
        Token pk{};
        if (!lexer_.peek(pk, error_)) {
          return false;
        }
        if (pk.kind == TokenKind::kRParen) {
          lexer_.next(pk, error_);
          break;
        }
        if (pk.kind == TokenKind::kEof) {
          return fail_eof("Unexpected end of file inside complex STEP instance.", entity_id);
        }
        StepEntityPart part{};
        if (!parse_record(part, entity_id)) {
          return false;
        }
        if (part.type_name_id >= part_seen_gen_.size()) {
          part_seen_gen_.resize(doc_.type_names.size(), 0U);
        }
        if (part_seen_gen_[part.type_name_id] == complex_gen_) {
          error_.kind = StepErrorKind::kDuplicateComplexPart;
          error_.entity_id = entity_id;
          error_.byte_offset = pk.span.offset;
          error_.message = "Complex STEP instance repeats partial entity '" +
                           doc_.type_names[part.type_name_id] + "'.";
          return false;
        }
        part_seen_gen_[part.type_name_id] = complex_gen_;
        doc_.parts.push_back(part);
      }
      if (doc_.parts.size() == part_offset) {
        error_.kind = StepErrorKind::kMalformedSyntax;
        error_.entity_id = entity_id;
        error_.byte_offset = lp.span.offset;
        error_.message = "Empty complex STEP instance is not allowed.";
        return false;
      }
    } else {
      StepEntityPart part{};
      if (!parse_record(part, entity_id)) {
        return false;
      }
      doc_.parts.push_back(part);
    }

    if (!expect_token(TokenKind::kSemicolon, "';'", entity_id)) {
      return false;
    }

    const uint32_t part_count = static_cast<uint32_t>(doc_.parts.size()) - part_offset;
    doc_.entities.push_back(
        StepEntity{entity_id, part_offset, part_count, is_complex, ref_tok.span.offset});
    return true;
  }

  bool parse_record(StepEntityPart& out, int64_t entity_id) {
    Token kw{};
    if (!lexer_.next(kw, error_)) {
      return false;
    }
    if (kw.kind != TokenKind::kKeyword) {
      error_.kind = StepErrorKind::kMalformedSyntax;
      error_.entity_id = entity_id;
      error_.byte_offset = kw.span.offset;
      error_.message = "Expected entity keyword name.";
      return false;
    }
    out.type_name_id = intern_type_name(doc_, lexer_.text(kw));
    return parse_param_list(out.arg_offset, out.arg_count, entity_id);
  }

  // Iterative, non-recursive parser for a parenthesized parameter list
  // supporting arbitrarily deep nested lists and typed parameters.
  bool parse_param_list(uint32_t& arg_offset, uint32_t& arg_count, int64_t entity_id) {
    Token lp{};
    if (!lexer_.next(lp, error_)) {
      return false;
    }
    if (lp.kind != TokenKind::kLParen) {
      error_.kind = StepErrorKind::kMalformedSyntax;
      error_.entity_id = entity_id;
      error_.byte_offset = lp.span.offset;
      error_.message = "Expected '(' starting parameter list.";
      return false;
    }

    Token after_lp{};
    if (!lexer_.peek(after_lp, error_)) {
      return false;
    }
    if (after_lp.kind == TokenKind::kRParen) {
      lexer_.next(after_lp, error_);
      arg_offset = static_cast<uint32_t>(doc_.values.size());
      arg_count = 0;
      return true;
    }

    frames_.clear();
    stack_values_.clear();
    frames_.push_back(ParseFrame{ParseFrame::Kind::kList, kInvalidIndex, 0, lp.span.offset});
    bool need_value = true;
    StepValue current{};

    while (true) {
      if (need_value) {
        Token tok{};
        if (!lexer_.next(tok, error_)) {
          return false;
        }
        switch (tok.kind) {
          case TokenKind::kLParen: {
            Token pk{};
            if (!lexer_.peek(pk, error_)) {
              return false;
            }
            if (pk.kind == TokenKind::kRParen) {
              lexer_.next(pk, error_);
              current = StepValue{};
              current.kind = StepValueKind::kList;
              current.raw_span = Span{tok.span.offset, (pk.span.offset + 1U) - tok.span.offset};
              current.child_offset = static_cast<uint32_t>(doc_.values.size());
              current.child_count = 0;
              need_value = false;
            } else {
              frames_.push_back(ParseFrame{ParseFrame::Kind::kList, kInvalidIndex,
                                           static_cast<uint32_t>(stack_values_.size()),
                                           tok.span.offset});
            }
            continue;
          }
          case TokenKind::kDollar:
            current = StepValue{};
            current.kind = StepValueKind::kNull;
            current.raw_span = tok.span;
            need_value = false;
            break;
          case TokenKind::kStar:
            current = StepValue{};
            current.kind = StepValueKind::kDerived;
            current.raw_span = tok.span;
            need_value = false;
            break;
          case TokenKind::kInt:
            current = StepValue{};
            current.kind = StepValueKind::kInt;
            current.int_val = tok.int_val;
            current.raw_span = tok.span;
            need_value = false;
            break;
          case TokenKind::kReal:
            current = StepValue{};
            current.kind = StepValueKind::kReal;
            current.real_val = tok.real_val;
            current.raw_span = tok.span;
            need_value = false;
            break;
          case TokenKind::kRef:
            current = StepValue{};
            current.kind = StepValueKind::kRef;
            current.int_val = tok.int_val;
            current.raw_span = tok.span;
            need_value = false;
            break;
          case TokenKind::kString:
            current = StepValue{};
            current.kind = StepValueKind::kString;
            current.raw_span = tok.span;
            need_value = false;
            break;
          case TokenKind::kBinary:
            current = StepValue{};
            current.kind = StepValueKind::kBinary;
            current.raw_span = tok.span;
            need_value = false;
            break;
          case TokenKind::kEnum: {
            current = StepValue{};
            current.kind = StepValueKind::kEnum;
            current.raw_span = tok.span;
            const std::string_view full = lexer_.text(tok);
            current.type_name_id = intern_type_name(doc_, full.substr(1, full.size() - 2));
            need_value = false;
            break;
          }
          case TokenKind::kKeyword: {
            const uint32_t type_id = intern_type_name(doc_, lexer_.text(tok));
            if (!expect_token(TokenKind::kLParen, "'(' after typed parameter name", entity_id)) {
              return false;
            }
            frames_.push_back(ParseFrame{ParseFrame::Kind::kTyped, type_id,
                                         static_cast<uint32_t>(stack_values_.size()),
                                         tok.span.offset});
            continue;
          }
          default:
            error_.kind = StepErrorKind::kMalformedSyntax;
            error_.entity_id = entity_id;
            error_.byte_offset = tok.span.offset;
            error_.message = "Unexpected token where a STEP parameter value was expected.";
            return false;
        }
      }

      // Reduce completed `current` against top frame.
      const ParseFrame top = frames_.back();
      if (top.kind == ParseFrame::Kind::kTyped) {
        Token rp{};
        if (!lexer_.next(rp, error_)) {
          return false;
        }
        if (rp.kind != TokenKind::kRParen) {
          error_.kind = StepErrorKind::kMalformedSyntax;
          error_.entity_id = entity_id;
          error_.byte_offset = rp.span.offset;
          error_.message = "Expected ')' closing typed parameter.";
          return false;
        }
        frames_.pop_back();
        const uint32_t inner_index = static_cast<uint32_t>(doc_.values.size());
        doc_.values.push_back(current);

        StepValue typed{};
        typed.kind = StepValueKind::kTyped;
        typed.raw_span = Span{top.start_offset, (rp.span.offset + 1U) - top.start_offset};
        typed.child_offset = inner_index;
        typed.child_count = 1;
        typed.type_name_id = top.type_name_id;
        current = typed;
        continue;
      }

      // List frame: append element to stack_values_.
      stack_values_.push_back(current);
      Token delim{};
      if (!lexer_.next(delim, error_)) {
        return false;
      }
      if (delim.kind == TokenKind::kComma) {
        need_value = true;
        continue;
      }
      if (delim.kind != TokenKind::kRParen) {
        error_.kind = StepErrorKind::kMalformedSyntax;
        error_.entity_id = entity_id;
        error_.byte_offset = delim.span.offset;
        error_.message = "Expected ',' or ')' inside STEP parameter list.";
        return false;
      }

      frames_.pop_back();
      const uint32_t count = static_cast<uint32_t>(stack_values_.size()) - top.value_base;
      const uint32_t offset = static_cast<uint32_t>(doc_.values.size());
      doc_.values.insert(doc_.values.end(), stack_values_.begin() + top.value_base,
                         stack_values_.end());
      stack_values_.resize(top.value_base);

      if (frames_.empty()) {
        arg_offset = offset;
        arg_count = count;
        return true;
      }

      StepValue list_val{};
      list_val.kind = StepValueKind::kList;
      list_val.raw_span = Span{top.start_offset, (delim.span.offset + 1U) - top.start_offset};
      list_val.child_offset = offset;
      list_val.child_count = count;
      current = list_val;
      need_value = false;
    }
  }

  static StepSchemaKind classify_schema(std::string_view schema_name) {
    // Strip leading/trailing ASCII whitespace and uppercase for prefix matching.
    std::size_t b = 0;
    std::size_t e = schema_name.size();
    while (b < e && is_ascii_space(static_cast<unsigned char>(schema_name[b]))) {
      ++b;
    }
    while (e > b && is_ascii_space(static_cast<unsigned char>(schema_name[e - 1]))) {
      --e;
    }
    std::string up;
    up.resize(e - b);
    for (std::size_t i = 0; i < e - b; ++i) {
      up[i] = static_cast<char>(ascii_upper(static_cast<unsigned char>(schema_name[b + i])));
    }
    if (up.starts_with("CONFIG_CONTROL_DESIGN") ||
        up.starts_with("AP203_CONFIGURATION_CONTROLLED_3D_DESIGN")) {
      return StepSchemaKind::kAp203;
    }
    if (up.starts_with("AUTOMOTIVE_DESIGN") || up.starts_with("AP214")) {
      return StepSchemaKind::kAp214;
    }
    if (up.starts_with("AP242_MANAGED_MODEL_BASED_3D_ENGINEERING") || up.starts_with("AP242")) {
      return StepSchemaKind::kAp242;
    }
    return StepSchemaKind::kUnknown;
  }

  void extract_header_info() {
    const uint32_t fd_id = doc_.find_type_id("FILE_DESCRIPTION");
    const uint32_t fn_id = doc_.find_type_id("FILE_NAME");
    const uint32_t fs_id = doc_.find_type_id("FILE_SCHEMA");
    std::string tmp_err;

    for (const StepEntityPart& rec : doc_.header_records) {
      if (rec.type_name_id == fd_id) {
        doc_.header.has_file_description = true;
        if (rec.arg_count >= 1U) {
          const StepValue& desc_list = doc_.values[rec.arg_offset];
          if (desc_list.kind == StepValueKind::kList) {
            for (uint32_t i = 0; i < desc_list.child_count; ++i) {
              const StepValue& elem = doc_.values[desc_list.child_offset + i];
              if (elem.kind == StepValueKind::kString) {
                std::string s;
                if (decode_step_string(doc_.slice(elem.raw_span), s, tmp_err)) {
                  doc_.header.file_description.push_back(std::move(s));
                }
              }
            }
          }
        }
        if (rec.arg_count >= 2U) {
          const StepValue& level = doc_.values[rec.arg_offset + 1U];
          if (level.kind == StepValueKind::kString) {
            decode_step_string(doc_.slice(level.raw_span), doc_.header.implementation_level,
                               tmp_err);
          }
        }
      } else if (rec.type_name_id == fn_id) {
        doc_.header.has_file_name = true;
        if (rec.arg_count >= 1U) {
          const StepValue& name_val = doc_.values[rec.arg_offset];
          if (name_val.kind == StepValueKind::kString) {
            decode_step_string(doc_.slice(name_val.raw_span), doc_.header.file_name, tmp_err);
          }
        }
        if (rec.arg_count >= 2U) {
          const StepValue& ts_val = doc_.values[rec.arg_offset + 1U];
          if (ts_val.kind == StepValueKind::kString) {
            decode_step_string(doc_.slice(ts_val.raw_span), doc_.header.time_stamp, tmp_err);
          }
        }
      } else if (rec.type_name_id == fs_id) {
        doc_.header.has_file_schema = true;
        if (rec.arg_count >= 1U) {
          const StepValue& schema_list = doc_.values[rec.arg_offset];
          if (schema_list.kind == StepValueKind::kList && schema_list.child_count >= 1U) {
            const StepValue& first = doc_.values[schema_list.child_offset];
            if (first.kind == StepValueKind::kString) {
              std::string s;
              if (decode_step_string(doc_.slice(first.raw_span), s, tmp_err)) {
                doc_.header.schema_name = s;
                doc_.header.schema = classify_schema(s);
              }
            }
          }
        }
      }
    }
  }

  StepLexer lexer_;
  StepDocument& doc_;
  StepParseError& error_;
  std::vector<ParseFrame> frames_;
  std::vector<StepValue> stack_values_;
  std::vector<uint32_t> part_seen_gen_;
  uint32_t complex_gen_ = 0U;
};

// Collect outgoing entity references for one entity in syntactic left-to-right
// order, deduplicated in O(1) per valid or dangling reference.
void collect_entity_refs(const StepDocument& doc, const StepEntity& entity, uint32_t gen,
                         std::vector<uint32_t>& seen_gen, std::vector<uint32_t>& work_stack,
                         std::unordered_set<int64_t>& dangling_seen,
                         std::vector<uint32_t>& out_rows, std::vector<int64_t>& out_ids) {
  work_stack.clear();
  dangling_seen.clear();

  // Push parts in reverse so top of stack is part 0.
  for (uint32_t p = entity.part_count; p > 0U; --p) {
    const StepEntityPart& part = doc.parts[entity.part_offset + (p - 1U)];
    for (uint32_t a = part.arg_count; a > 0U; --a) {
      work_stack.push_back(part.arg_offset + (a - 1U));
    }
  }

  while (!work_stack.empty()) {
    const uint32_t idx = work_stack.back();
    work_stack.pop_back();
    const StepValue& val = doc.values[idx];
    if (val.kind == StepValueKind::kRef) {
      const int64_t target_id = val.int_val;
      const uint32_t target_row = doc.find_entity(target_id);
      if (target_row != kInvalidIndex) {
        if (seen_gen[target_row] != gen) {
          seen_gen[target_row] = gen;
          out_rows.push_back(target_row);
          out_ids.push_back(target_id);
        }
      } else if (dangling_seen.insert(target_id).second) {
        out_rows.push_back(kInvalidIndex);
        out_ids.push_back(target_id);
      }
    } else if (val.kind == StepValueKind::kList) {
      for (uint32_t c = val.child_count; c > 0U; --c) {
        work_stack.push_back(val.child_offset + (c - 1U));
      }
    } else if (val.kind == StepValueKind::kTyped) {
      work_stack.push_back(val.child_offset);
    }
  }
}

// Build CSR outgoing reference graph and validate against dangling and cyclic
// references via iterative 3-color DFS in deterministic sorted entity ID order.
bool validate_step_graph(StepDocument& doc, StepParseError& error) {
  const uint32_t n = static_cast<uint32_t>(doc.entities.size());
  doc.ref_offsets.assign(static_cast<std::size_t>(n) + 1U, 0U);
  doc.ref_target_rows.clear();
  doc.ref_target_rows.reserve(static_cast<std::size_t>(n) * 2U);

  // Store raw target IDs in parallel during first pass so dangling references
  // are reported in deterministic DFS order from sorted roots (matching _step.py).
  std::vector<int64_t> all_target_ids;
  all_target_ids.reserve(static_cast<std::size_t>(n) * 2U);

  std::vector<uint32_t> seen_gen(n, 0U);
  std::vector<uint32_t> work_stack;
  work_stack.reserve(64);
  std::unordered_set<int64_t> dangling_seen;

  for (uint32_t row = 0; row < n; ++row) {
    doc.ref_offsets[row] = static_cast<uint32_t>(doc.ref_target_rows.size());
    collect_entity_refs(doc, doc.entities[row], row + 1U, seen_gen, work_stack, dangling_seen,
                        doc.ref_target_rows, all_target_ids);
  }
  doc.ref_offsets[n] = static_cast<uint32_t>(doc.ref_target_rows.size());

  // Deterministic traversal order: ascending entity ID.
  std::vector<uint32_t> sorted_rows(n);
  for (uint32_t i = 0; i < n; ++i) {
    sorted_rows[i] = i;
  }
  std::sort(sorted_rows.begin(), sorted_rows.end(),
            [&](uint32_t a, uint32_t b) { return doc.entities[a].id < doc.entities[b].id; });

  // 0 = unvisited, 1 = active on stack, 2 = completed.
  std::vector<uint8_t> state(n, 0U);
  std::vector<uint32_t> depth(n, 0U);

  struct DfsFrame {
    uint32_t row;
    uint32_t edge_cursor;
  };
  std::vector<DfsFrame> stack;
  stack.reserve(128);
  uint32_t max_depth = 0U;

  for (uint32_t root : sorted_rows) {
    if (state[root] == 2U) {
      continue;
    }
    state[root] = 1U;
    stack.push_back(DfsFrame{root, doc.ref_offsets[root]});

    while (!stack.empty()) {
      DfsFrame& top = stack.back();
      const uint32_t edge_end = doc.ref_offsets[top.row + 1U];
      if (top.edge_cursor < edge_end) {
        const uint32_t edge_idx = top.edge_cursor++;
        const uint32_t target_row = doc.ref_target_rows[edge_idx];
        const int64_t target_id = all_target_ids[edge_idx];

        if (target_row == kInvalidIndex) {
          error.kind = StepErrorKind::kDanglingReference;
          error.entity_id = target_id;
          error.byte_offset = doc.entities[top.row].byte_offset;
          error.ref_chain.clear();
          error.ref_chain.reserve(stack.size() + 1U);
          for (const DfsFrame& f : stack) {
            error.ref_chain.push_back(doc.entities[f.row].id);
          }
          error.ref_chain.push_back(target_id);
          error.message =
              "Dangling reference to absent STEP entity #" + std::to_string(target_id) + ".";
          return false;
        }

        if (state[target_row] == 1U) {
          error.kind = StepErrorKind::kCyclicReference;
          error.entity_id = target_id;
          error.byte_offset = doc.entities[target_row].byte_offset;
          error.ref_chain.clear();
          // Emit the exact cycle chain starting and ending at target_id.
          std::size_t cycle_start = 0;
          while (cycle_start < stack.size() && stack[cycle_start].row != target_row) {
            ++cycle_start;
          }
          error.ref_chain.reserve((stack.size() - cycle_start) + 1U);
          for (std::size_t k = cycle_start; k < stack.size(); ++k) {
            error.ref_chain.push_back(doc.entities[stack[k].row].id);
          }
          error.ref_chain.push_back(target_id);
          error.message =
              "Cyclic STEP entity reference involving #" + std::to_string(target_id) + ".";
          return false;
        }

        if (state[target_row] == 0U) {
          state[target_row] = 1U;
          stack.push_back(DfsFrame{target_row, doc.ref_offsets[target_row]});
        }
        continue;
      }

      uint32_t child_max = 0U;
      for (uint32_t e = doc.ref_offsets[top.row]; e < edge_end; ++e) {
        const uint32_t child_row = doc.ref_target_rows[e];
        if (depth[child_row] > child_max) {
          child_max = depth[child_row];
        }
      }
      depth[top.row] = child_max + 1U;
      if (depth[top.row] > max_depth) {
        max_depth = depth[top.row];
      }
      state[top.row] = 2U;
      stack.pop_back();
    }
  }

  doc.max_ref_depth = max_depth;
  return true;
}

bool extract_number_value(const StepDocument& doc, const StepValue& val, double& out_val,
                          Span& out_span) noexcept {
  const StepValue* cur = &val;
  while (cur->kind == StepValueKind::kTyped) {
    cur = &doc.values[cur->child_offset];
  }
  if (cur->kind == StepValueKind::kReal) {
    out_val = cur->real_val;
    out_span = cur->raw_span;
    return true;
  }
  if (cur->kind == StepValueKind::kInt) {
    out_val = static_cast<double>(cur->int_val);
    out_span = cur->raw_span;
    return true;
  }
  return false;
}

bool extract_bool_enum(const StepDocument& doc, const StepValue& val, uint8_t& out) noexcept {
  if (val.kind != StepValueKind::kEnum || val.type_name_id == kInvalidIndex) {
    return false;
  }
  const std::string& name = doc.type_names[val.type_name_id];
  if (name == "T") {
    out = 1U;
    return true;
  }
  if (name == "F") {
    out = 0U;
    return true;
  }
  return false;
}

}  // namespace

void StepDocument::clear() {
  source_data = nullptr;
  source_length = 0;
  type_names.clear();
  type_table.clear();
  values.clear();
  header_records.clear();
  parts.clear();
  entities.clear();
  id_table.clear();
  ref_offsets.clear();
  ref_target_rows.clear();
  max_ref_depth = 0;
  header = StepHeaderInfo{};
}

uint32_t StepDocument::find_entity(int64_t entity_id) const noexcept {
  if (entity_id <= 0 || id_table.empty()) {
    return kInvalidIndex;
  }
  const uint32_t mask = static_cast<uint32_t>(id_table.size() - 1U);
  uint32_t slot = static_cast<uint32_t>(hash_id64(entity_id)) & mask;
  while (id_table[slot].row != kInvalidIndex) {
    if (id_table[slot].id == entity_id) {
      return id_table[slot].row;
    }
    slot = (slot + 1U) & mask;
  }
  return kInvalidIndex;
}

uint32_t StepDocument::find_type_id(std::string_view ascii_name) const noexcept {
  if (type_table.empty()) {
    return kInvalidIndex;
  }
  const uint32_t mask = static_cast<uint32_t>(type_table.size() - 1U);
  uint32_t slot = static_cast<uint32_t>(hash_upper_ascii(ascii_name)) & mask;
  while (type_table[slot] != kInvalidIndex) {
    const uint32_t id = type_table[slot];
    if (equals_upper_ascii(type_names[id], ascii_name)) {
      return id;
    }
    slot = (slot + 1U) & mask;
  }
  return kInvalidIndex;
}

bool decode_step_string(std::string_view raw_quoted, std::string& decoded,
                        std::string& error_message) {
  error_message.clear();
  return process_step_string(raw_quoted, &decoded, &error_message);
}

bool parse_step(const char* data, int64_t length, StepDocument& out, StepParseError& error,
                StepParseOptions options) {
  out.clear();
  error.clear();

  if (length < 0 || (data == nullptr && length > 0)) {
    error.kind = StepErrorKind::kInvalidInput;
    error.message = "Invalid STEP input buffer pointer or negative length.";
    return false;
  }
  if (static_cast<uint64_t>(length) > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
    error.kind = StepErrorKind::kInvalidInput;
    error.message = "STEP input exceeds 4 GiB Span addressing limit.";
    return false;
  }

  out.source_data = data;
  out.source_length = static_cast<uint32_t>(length);

  StepParser parser(data, out.source_length, out, error);
  if (!parser.parse_file()) {
    return false;
  }
  if (options.validate_graph && !validate_step_graph(out, error)) {
    return false;
  }
  return true;
}

std::vector<StepTypeCount> count_entities_by_type(const StepDocument& doc) {
  std::vector<uint32_t> counts(doc.type_names.size(), 0U);
  for (const StepEntityPart& part : doc.parts) {
    if (part.type_name_id < counts.size()) {
      ++counts[part.type_name_id];
    }
  }
  std::vector<StepTypeCount> result;
  for (uint32_t i = 0; i < static_cast<uint32_t>(counts.size()); ++i) {
    if (counts[i] > 0U) {
      result.push_back(StepTypeCount{i, counts[i]});
    }
  }
  return result;
}

uint32_t count_entities_of_type(const StepDocument& doc, std::string_view type_name) noexcept {
  const uint32_t target_id = doc.find_type_id(type_name);
  if (target_id == kInvalidIndex) {
    return 0U;
  }
  uint32_t count = 0U;
  for (const StepEntityPart& part : doc.parts) {
    if (part.type_name_id == target_id) {
      ++count;
    }
  }
  return count;
}

StepCsrGraph extract_reference_graph(const StepDocument& doc) {
  StepCsrGraph graph;
  const uint32_t n = static_cast<uint32_t>(doc.entities.size());
  std::vector<uint32_t> seen_gen;
  std::vector<uint32_t> work_stack;
  std::unordered_set<int64_t> dangling_seen;
  detail::extract_reference_graph_csr(
      n, doc.ref_offsets, doc.ref_target_rows, graph.offsets, graph.target_rows, graph.target_ids,
      [&](uint32_t row) -> int64_t { return doc.entities[row].id; },
      [&](uint32_t row) {
        if (seen_gen.empty()) seen_gen.assign(n, 0U);
        collect_entity_refs(doc, doc.entities[row], row + 1U, seen_gen, work_stack, dangling_seen,
                            graph.target_rows, graph.target_ids);
      });
  return graph;
}

void StepPackedTopology::clear() {
  cartesian_points = StepPackedPoints{};
  directions = StepPackedPoints{};
  vectors = StepPackedVectors{};
  vertex_points = StepPackedVertices{};
  edge_curves = StepPackedEdges{};
  advanced_faces = StepPackedFaces{};
  closed_shells = StepPackedShells{};
  manifold_solid_breps = StepPackedSolids{};
}

bool extract_packed_topology(const StepDocument& doc, StepPackedTopology& out,
                             StepParseError* error) {
  out.clear();
  if (error != nullptr) {
    error->clear();
  }

  const uint32_t id_point = doc.find_type_id("CARTESIAN_POINT");
  const uint32_t id_dir = doc.find_type_id("DIRECTION");
  const uint32_t id_vec = doc.find_type_id("VECTOR");
  const uint32_t id_vtx = doc.find_type_id("VERTEX_POINT");
  const uint32_t id_edge = doc.find_type_id("EDGE_CURVE");
  const uint32_t id_face = doc.find_type_id("ADVANCED_FACE");
  const uint32_t id_shell = doc.find_type_id("CLOSED_SHELL");
  const uint32_t id_solid = doc.find_type_id("MANIFOLD_SOLID_BREP");

  out.advanced_faces.bound_offsets.push_back(0U);
  out.closed_shells.face_offsets.push_back(0U);

  auto set_error = [&](const StepEntity& e, const char* msg) -> bool {
    if (error != nullptr) {
      error->kind = StepErrorKind::kMalformedSyntax;
      error->entity_id = e.id;
      error->byte_offset = e.byte_offset;
      error->message = msg;
    }
    return false;
  };

  auto extract_point_like = [&](const StepEntity& e, const StepEntityPart& part,
                                StepPackedPoints& dst, const char* kind_name) -> bool {
    if (part.arg_count != 2U) {
      return set_error(e, kind_name);
    }
    const StepValue& coords_val = doc.values[part.arg_offset + 1U];
    if (coords_val.kind != StepValueKind::kList ||
        (coords_val.child_count != 2U && coords_val.child_count != 3U)) {
      return set_error(e, kind_name);
    }
    double c[3] = {0.0, 0.0, 0.0};
    Span s[3] = {};
    for (uint32_t k = 0; k < coords_val.child_count; ++k) {
      if (!extract_number_value(doc, doc.values[coords_val.child_offset + k], c[k], s[k])) {
        return set_error(e, kind_name);
      }
    }
    dst.entity_ids.push_back(e.id);
    dst.coords.push_back(c[0]);
    dst.coords.push_back(c[1]);
    dst.coords.push_back(c[2]);
    dst.coord_spans.push_back(s[0]);
    dst.coord_spans.push_back(s[1]);
    dst.coord_spans.push_back(s[2]);
    dst.dims.push_back(static_cast<uint8_t>(coords_val.child_count));
    return true;
  };

  for (const StepEntity& e : doc.entities) {
    if (e.is_complex != 0U || e.part_count != 1U) {
      continue;
    }
    const StepEntityPart& part = doc.parts[e.part_offset];
    const uint32_t tid = part.type_name_id;

    if (tid == id_point) {
      if (!extract_point_like(e, part, out.cartesian_points,
                              "Malformed CARTESIAN_POINT parameter layout.")) {
        return false;
      }
    } else if (tid == id_dir) {
      if (!extract_point_like(e, part, out.directions, "Malformed DIRECTION parameter layout.")) {
        return false;
      }
    } else if (tid == id_vec) {
      if (part.arg_count != 3U) {
        return set_error(e, "Malformed VECTOR parameter count.");
      }
      const StepValue& dir_ref = doc.values[part.arg_offset + 1U];
      const StepValue& mag_val = doc.values[part.arg_offset + 2U];
      double mag = 0.0;
      Span mag_span{};
      if (dir_ref.kind != StepValueKind::kRef ||
          !extract_number_value(doc, mag_val, mag, mag_span)) {
        return set_error(e, "Malformed VECTOR arguments.");
      }
      out.vectors.entity_ids.push_back(e.id);
      out.vectors.direction_refs.push_back(dir_ref.int_val);
      out.vectors.magnitudes.push_back(mag);
      out.vectors.magnitude_spans.push_back(mag_span);
    } else if (tid == id_vtx) {
      if (part.arg_count != 2U) {
        return set_error(e, "Malformed VERTEX_POINT parameter count.");
      }
      const StepValue& pt_ref = doc.values[part.arg_offset + 1U];
      if (pt_ref.kind != StepValueKind::kRef) {
        return set_error(e, "Malformed VERTEX_POINT geometry reference.");
      }
      out.vertex_points.entity_ids.push_back(e.id);
      out.vertex_points.point_refs.push_back(pt_ref.int_val);
    } else if (tid == id_edge) {
      if (part.arg_count != 5U) {
        return set_error(e, "Malformed EDGE_CURVE parameter count.");
      }
      const StepValue& v0 = doc.values[part.arg_offset + 1U];
      const StepValue& v1 = doc.values[part.arg_offset + 2U];
      const StepValue& cv = doc.values[part.arg_offset + 3U];
      const StepValue& ss = doc.values[part.arg_offset + 4U];
      uint8_t sense = 0U;
      if (v0.kind != StepValueKind::kRef || v1.kind != StepValueKind::kRef ||
          cv.kind != StepValueKind::kRef || !extract_bool_enum(doc, ss, sense)) {
        return set_error(e, "Malformed EDGE_CURVE arguments.");
      }
      out.edge_curves.entity_ids.push_back(e.id);
      out.edge_curves.start_vertex_refs.push_back(v0.int_val);
      out.edge_curves.end_vertex_refs.push_back(v1.int_val);
      out.edge_curves.curve_refs.push_back(cv.int_val);
      out.edge_curves.same_sense.push_back(sense);
    } else if (tid == id_face) {
      if (part.arg_count != 4U) {
        return set_error(e, "Malformed ADVANCED_FACE parameter count.");
      }
      const StepValue& bounds = doc.values[part.arg_offset + 1U];
      const StepValue& surf = doc.values[part.arg_offset + 2U];
      const StepValue& ss = doc.values[part.arg_offset + 3U];
      uint8_t sense = 0U;
      if (bounds.kind != StepValueKind::kList || surf.kind != StepValueKind::kRef ||
          !extract_bool_enum(doc, ss, sense)) {
        return set_error(e, "Malformed ADVANCED_FACE arguments.");
      }
      for (uint32_t k = 0; k < bounds.child_count; ++k) {
        const StepValue& b = doc.values[bounds.child_offset + k];
        if (b.kind != StepValueKind::kRef) {
          return set_error(e, "Malformed ADVANCED_FACE bound reference.");
        }
        out.advanced_faces.bound_refs.push_back(b.int_val);
      }
      out.advanced_faces.entity_ids.push_back(e.id);
      out.advanced_faces.bound_offsets.push_back(
          static_cast<uint32_t>(out.advanced_faces.bound_refs.size()));
      out.advanced_faces.surface_refs.push_back(surf.int_val);
      out.advanced_faces.same_sense.push_back(sense);
    } else if (tid == id_shell) {
      if (part.arg_count != 2U) {
        return set_error(e, "Malformed CLOSED_SHELL parameter count.");
      }
      const StepValue& faces = doc.values[part.arg_offset + 1U];
      if (faces.kind != StepValueKind::kList) {
        return set_error(e, "Malformed CLOSED_SHELL face list.");
      }
      for (uint32_t k = 0; k < faces.child_count; ++k) {
        const StepValue& f = doc.values[faces.child_offset + k];
        if (f.kind != StepValueKind::kRef) {
          return set_error(e, "Malformed CLOSED_SHELL face reference.");
        }
        out.closed_shells.face_refs.push_back(f.int_val);
      }
      out.closed_shells.entity_ids.push_back(e.id);
      out.closed_shells.face_offsets.push_back(
          static_cast<uint32_t>(out.closed_shells.face_refs.size()));
    } else if (tid == id_solid) {
      if (part.arg_count != 2U) {
        return set_error(e, "Malformed MANIFOLD_SOLID_BREP parameter count.");
      }
      const StepValue& shell = doc.values[part.arg_offset + 1U];
      if (shell.kind != StepValueKind::kRef) {
        return set_error(e, "Malformed MANIFOLD_SOLID_BREP outer shell reference.");
      }
      out.manifold_solid_breps.entity_ids.push_back(e.id);
      out.manifold_solid_breps.outer_shell_refs.push_back(shell.int_val);
    }
  }

  return true;
}

int32_t extract_step_cartesian_points(const StepDocument& doc, std::string_view entity_type_name,
                                      StepBulkPoints& out) {
  out = StepBulkPoints{};
  const std::string_view target = entity_type_name.empty() ? "CARTESIAN_POINT" : entity_type_name;

  enum class Mode : uint8_t { kSinglePoint, kPointList3D, kCoordinatesList };
  Mode mode = Mode::kSinglePoint;
  if (equals_upper_ascii(target, "CARTESIAN_POINT") || equals_upper_ascii(target, "DIRECTION")) {
    mode = Mode::kSinglePoint;
  } else if (equals_upper_ascii(target, "CARTESIAN_POINT_LIST_3D")) {
    mode = Mode::kPointList3D;
  } else if (equals_upper_ascii(target, "COORDINATES_LIST")) {
    mode = Mode::kCoordinatesList;
  } else {
    return PHX_MC_INVALID_ARGUMENT;
  }

  const uint32_t tid = doc.find_type_id(target);
  if (tid == kInvalidIndex) {
    return PHX_MC_OK;
  }

  auto append_triple_list = [&](int64_t entity_id, const StepValue& list_val) -> bool {
    if (list_val.kind != StepValueKind::kList) return false;
    for (uint32_t i = 0; i < list_val.child_count; ++i) {
      const StepValue& row = doc.values[list_val.child_offset + i];
      if (row.kind != StepValueKind::kList || row.child_count != 3U) return false;
      double c[3] = {0.0, 0.0, 0.0};
      Span sp{};
      for (uint32_t k = 0; k < 3U; ++k) {
        if (!extract_number_value(doc, doc.values[row.child_offset + k], c[k], sp) ||
            !std::isfinite(c[k])) {
          return false;
        }
      }
      out.entity_ids.push_back(entity_id);
      out.coords.push_back(c[0]);
      out.coords.push_back(c[1]);
      out.coords.push_back(c[2]);
      out.dims.push_back(3U);
    }
    return true;
  };

  for (const StepEntity& e : doc.entities) {
    if (e.is_complex != 0U || e.part_count != 1U) continue;
    const StepEntityPart& part = doc.parts[e.part_offset];
    if (part.type_name_id != tid) continue;

    if (mode == Mode::kSinglePoint) {
      if (part.arg_count != 2U) return PHX_MC_INVALID_INPUT;
      const StepValue& coords_val = doc.values[part.arg_offset + 1U];
      if (coords_val.kind != StepValueKind::kList ||
          (coords_val.child_count != 2U && coords_val.child_count != 3U)) {
        return PHX_MC_INVALID_INPUT;
      }
      double c[3] = {0.0, 0.0, 0.0};
      Span sp{};
      for (uint32_t k = 0; k < coords_val.child_count; ++k) {
        if (!extract_number_value(doc, doc.values[coords_val.child_offset + k], c[k], sp) ||
            !std::isfinite(c[k])) {
          return PHX_MC_INVALID_INPUT;
        }
      }
      out.entity_ids.push_back(e.id);
      out.coords.push_back(c[0]);
      out.coords.push_back(c[1]);
      out.coords.push_back(c[2]);
      out.dims.push_back(static_cast<uint8_t>(coords_val.child_count));
    } else if (mode == Mode::kPointList3D) {
      if (part.arg_count != 2U) return PHX_MC_INVALID_INPUT;
      if (!append_triple_list(e.id, doc.values[part.arg_offset + 1U])) {
        return PHX_MC_INVALID_INPUT;
      }
    } else {
      if (part.arg_count != 3U) return PHX_MC_INVALID_INPUT;
      const StepValue* npts_val = &doc.values[part.arg_offset + 1U];
      while (npts_val->kind == StepValueKind::kTyped) {
        npts_val = &doc.values[npts_val->child_offset];
      }
      if (npts_val->kind != StepValueKind::kInt || npts_val->int_val < 0) {
        return PHX_MC_INVALID_INPUT;
      }
      const StepValue& list_val = doc.values[part.arg_offset + 2U];
      if (list_val.kind != StepValueKind::kList ||
          static_cast<int64_t>(list_val.child_count) != npts_val->int_val) {
        return PHX_MC_INVALID_INPUT;
      }
      if (!append_triple_list(e.id, list_val)) {
        return PHX_MC_INVALID_INPUT;
      }
    }
  }
  return PHX_MC_OK;
}

int32_t extract_step_entity_int_lists(const StepDocument& doc, std::string_view entity_type_name,
                                      int32_t arg_index, int32_t value_mode,
                                      StepBulkIntLists& out) {
  out = StepBulkIntLists{};
  out.entity_offsets.push_back(0);
  out.list_offsets.push_back(0);
  if (entity_type_name.empty() || arg_index < 0 || (value_mode != 0 && value_mode != 1)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  const uint32_t tid = doc.find_type_id(entity_type_name);
  if (tid == kInvalidIndex) {
    return PHX_MC_OK;
  }

  auto extract_scalar = [&](const StepValue& val, int64_t& dst) noexcept -> bool {
    const StepValue* cur = &val;
    if (value_mode == 0) {
      while (cur->kind == StepValueKind::kTyped) {
        cur = &doc.values[cur->child_offset];
      }
      if (cur->kind != StepValueKind::kInt) return false;
      dst = cur->int_val;
      return true;
    }
    if (cur->kind != StepValueKind::kRef) return false;
    dst = cur->int_val;
    return true;
  };

  for (const StepEntity& e : doc.entities) {
    for (uint32_t p = 0; p < e.part_count; ++p) {
      const StepEntityPart& part = doc.parts[e.part_offset + p];
      if (part.type_name_id != tid) continue;
      if (static_cast<uint32_t>(arg_index) >= part.arg_count) {
        return PHX_MC_INVALID_INPUT;
      }
      out.entity_ids.push_back(e.id);
      const StepValue& arg = doc.values[part.arg_offset + static_cast<uint32_t>(arg_index)];
      if (arg.kind == StepValueKind::kNull) {
        // Explicit null ($) yields zero inner lists for this entity.
      } else if (arg.kind == StepValueKind::kList) {
        if (arg.child_count > 0U) {
          const StepValue& first = doc.values[arg.child_offset];
          if (first.kind == StepValueKind::kList) {
            for (uint32_t sub_i = 0; sub_i < arg.child_count; ++sub_i) {
              const StepValue& sub = doc.values[arg.child_offset + sub_i];
              if (sub.kind != StepValueKind::kList) return PHX_MC_INVALID_INPUT;
              for (uint32_t k = 0; k < sub.child_count; ++k) {
                int64_t v = 0;
                if (!extract_scalar(doc.values[sub.child_offset + k], v)) {
                  return PHX_MC_INVALID_INPUT;
                }
                out.values.push_back(v);
              }
              out.list_offsets.push_back(static_cast<int64_t>(out.values.size()));
            }
          } else {
            for (uint32_t k = 0; k < arg.child_count; ++k) {
              int64_t v = 0;
              if (!extract_scalar(doc.values[arg.child_offset + k], v)) {
                return PHX_MC_INVALID_INPUT;
              }
              out.values.push_back(v);
            }
            out.list_offsets.push_back(static_cast<int64_t>(out.values.size()));
          }
        }
      } else {
        return PHX_MC_INVALID_INPUT;
      }
      out.entity_offsets.push_back(static_cast<int64_t>(out.list_offsets.size()) - 1);
    }
  }
  return PHX_MC_OK;
}

}  // namespace phx::mc::codec
