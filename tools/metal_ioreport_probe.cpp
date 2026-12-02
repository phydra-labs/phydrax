//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Unshipped developer-only Apple Silicon libIOReport probe.
// Reports system-wide (not process-isolated) GPU/DRAM hardware telemetry
// via weak-linked libIOReport and CoreFoundation.
//

#include <CoreFoundation/CoreFoundation.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

extern "C" {

__attribute__((weak_import)) CFDictionaryRef IOReportCopyAllChannels(uint64_t a, uint64_t b);

__attribute__((weak_import)) CFDictionaryRef IOReportCopyChannelsInGroup(CFStringRef group,
                                                                         CFStringRef subgroup,
                                                                         uint64_t a, uint64_t b,
                                                                         uint64_t c);

__attribute__((weak_import)) void IOReportMergeChannels(CFMutableDictionaryRef dst,
                                                        CFDictionaryRef src, CFTypeRef unused);

__attribute__((weak_import)) CFTypeRef IOReportCreateSubscription(
    CFAllocatorRef allocator, CFMutableDictionaryRef desired_channels,
    CFMutableDictionaryRef* subscribed_channels, uint64_t channel_id, CFTypeRef unused);

__attribute__((weak_import)) CFDictionaryRef IOReportCreateSamples(
    CFTypeRef subscription, CFMutableDictionaryRef subscribed_channels, CFTypeRef unused);

__attribute__((weak_import)) CFDictionaryRef IOReportCreateSamplesDelta(
    CFDictionaryRef before_samples, CFDictionaryRef after_samples, CFTypeRef unused);

__attribute__((weak_import)) CFStringRef IOReportChannelGetGroup(CFDictionaryRef channel);

__attribute__((weak_import)) CFStringRef IOReportChannelGetSubGroup(CFDictionaryRef channel);

__attribute__((weak_import)) CFStringRef IOReportChannelGetChannelName(CFDictionaryRef channel);

__attribute__((weak_import)) CFStringRef IOReportChannelGetUnitLabel(CFDictionaryRef channel);

__attribute__((weak_import)) uint8_t IOReportChannelGetFormat(CFDictionaryRef channel);

__attribute__((weak_import)) int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef channel,
                                                                   int32_t index);

__attribute__((weak_import)) int32_t IOReportStateGetCount(CFDictionaryRef channel);

__attribute__((weak_import)) CFStringRef IOReportStateGetNameForIndex(CFDictionaryRef channel,
                                                                      int32_t index);

// Exported by macOS libIOReport; returns state residency duration in ticks
// (24 MHz ticks on Apple Silicon GPU Performance States).
__attribute__((weak_import)) int64_t IOReportStateGetResidency(CFDictionaryRef channel,
                                                               int32_t index);

}  // extern "C"

namespace {

constexpr const char* kScopeValue = "system_wide_apple_silicon_counters";
constexpr std::array<const char*, 3> kTargetGroups = {
    "Energy Model",
    "GPU Stats",
    "AMC Stats",
};

constexpr int32_t kFormatSimple = 1;
constexpr int32_t kFormatState = 2;

template <typename T>
class CFRef {
 public:
  CFRef() noexcept : ref_(nullptr) {}
  explicit CFRef(T ref) noexcept : ref_(ref) {}
  ~CFRef() noexcept { reset(); }

  CFRef(const CFRef&) = delete;
  CFRef& operator=(const CFRef&) = delete;

  CFRef(CFRef&& other) noexcept : ref_(other.ref_) { other.ref_ = nullptr; }

  CFRef& operator=(CFRef&& other) noexcept {
    if (this != &other) {
      reset();
      ref_ = other.ref_;
      other.ref_ = nullptr;
    }
    return *this;
  }

  void reset(T ref = nullptr) noexcept {
    if (ref_ != nullptr) {
      CFRelease(ref_);
    }
    ref_ = ref;
  }

  T get() const noexcept { return ref_; }
  explicit operator bool() const noexcept { return ref_ != nullptr; }

 private:
  T ref_;
};

bool ioreport_symbols_available() noexcept {
  return (&IOReportCopyAllChannels != nullptr) && (&IOReportCopyChannelsInGroup != nullptr) &&
         (&IOReportMergeChannels != nullptr) && (&IOReportCreateSubscription != nullptr) &&
         (&IOReportCreateSamples != nullptr) && (&IOReportCreateSamplesDelta != nullptr) &&
         (&IOReportChannelGetGroup != nullptr) && (&IOReportChannelGetSubGroup != nullptr) &&
         (&IOReportChannelGetChannelName != nullptr) && (&IOReportChannelGetUnitLabel != nullptr) &&
         (&IOReportChannelGetFormat != nullptr) && (&IOReportSimpleGetIntegerValue != nullptr) &&
         (&IOReportStateGetCount != nullptr) && (&IOReportStateGetNameForIndex != nullptr) &&
         (&IOReportStateGetResidency != nullptr);
}

CFRef<CFStringRef> make_cf_string(const char* text) {
  return CFRef<CFStringRef>(
      CFStringCreateWithCString(kCFAllocatorDefault, text, kCFStringEncodingUTF8));
}

std::string cf_string_to_std(CFStringRef value) {
  if (value == nullptr) {
    return "";
  }
  const char* direct = CFStringGetCStringPtr(value, kCFStringEncodingUTF8);
  if (direct != nullptr) {
    return std::string(direct);
  }
  const CFIndex length = CFStringGetLength(value);
  const CFIndex max_bytes = CFStringGetMaximumSizeForEncoding(length, kCFStringEncodingUTF8) + 1;
  if (max_bytes <= 1) {
    return "";
  }
  std::string buffer(static_cast<std::size_t>(max_bytes), '\0');
  if (!CFStringGetCString(value, buffer.data(), max_bytes, kCFStringEncodingUTF8)) {
    return "";
  }
  buffer.resize(std::strlen(buffer.c_str()));
  return buffer;
}

std::string json_escape(std::string_view input) {
  std::string out;
  out.reserve(input.size() + 8);
  out.push_back('"');
  for (unsigned char ch : input) {
    switch (ch) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (ch < 0x20) {
          char hex[7];
          std::snprintf(hex, sizeof(hex), "\\u%04x", static_cast<unsigned int>(ch));
          out += hex;
        } else {
          out.push_back(static_cast<char>(ch));
        }
        break;
    }
  }
  out.push_back('"');
  return out;
}

bool starts_with(std::string_view value, std::string_view prefix) noexcept {
  return value.size() >= prefix.size() && value.substr(0, prefix.size()) == prefix;
}

bool contains(std::string_view value, std::string_view needle) noexcept {
  return value.find(needle) != std::string_view::npos;
}

bool is_target_group(std::string_view group) noexcept {
  for (const char* target : kTargetGroups) {
    if (group == target) {
      return true;
    }
  }
  return false;
}

bool is_meter_channel(std::string_view group, std::string_view subgroup, std::string_view name,
                      std::string_view unit) noexcept {
  if (group == "Energy Model") {
    return contains(name, "GPU") || contains(name, "DRAM") || contains(name, "DCS") ||
           contains(name, "AMCC");
  }
  if (group == "GPU Stats") {
    return subgroup == "GPU Performance States" || name == "GPUPH";
  }
  if (group == "AMC Stats") {
    if (!subgroup.empty() && subgroup != "Perf Counters") {
      return false;
    }
    const bool matches_name = starts_with(name, "GFX") || starts_with(name, "GPU") ||
                              starts_with(name, "DCS") || starts_with(name, "AF");
    if (!matches_name) {
      return false;
    }
    return unit == "B" || unit == "KB" || unit == "KiB" || unit == "MB" || unit == "MiB" ||
           unit == "GB" || unit == "GiB";
  }
  return false;
}

CFArrayRef extract_channels_array(CFDictionaryRef container) {
  if (container == nullptr) {
    return nullptr;
  }
  CFRef<CFStringRef> key = make_cf_string("IOReportChannels");
  if (!key) {
    return nullptr;
  }
  const void* raw = CFDictionaryGetValue(container, key.get());
  if (raw == nullptr || CFGetTypeID(raw) != CFArrayGetTypeID()) {
    return nullptr;
  }
  return static_cast<CFArrayRef>(raw);
}

void merge_into(CFRef<CFMutableDictionaryRef>& merged, CFDictionaryRef src) {
  if (src == nullptr) {
    return;
  }
  if (!merged) {
    merged.reset(CFDictionaryCreateMutableCopy(kCFAllocatorDefault, 0, src));
  } else {
    IOReportMergeChannels(merged.get(), src, nullptr);
  }
}

CFRef<CFMutableDictionaryRef> copy_channels_for_mode(bool meter_mode) {
  CFRef<CFMutableDictionaryRef> merged;
  struct GroupSpec {
    const char* group;
    const char* preferred_subgroup;
  };
  const std::array<GroupSpec, 3> specs = {
      GroupSpec{"Energy Model", nullptr},
      GroupSpec{"GPU Stats", meter_mode ? "GPU Performance States" : nullptr},
      GroupSpec{"AMC Stats", meter_mode ? "Perf Counters" : nullptr},
  };
  for (const GroupSpec& spec : specs) {
    CFRef<CFStringRef> group_cf = make_cf_string(spec.group);
    if (!group_cf) {
      continue;
    }
    CFRef<CFDictionaryRef> group_dict;
    if (spec.preferred_subgroup != nullptr) {
      CFRef<CFStringRef> subgroup_cf = make_cf_string(spec.preferred_subgroup);
      if (subgroup_cf) {
        group_dict.reset(IOReportCopyChannelsInGroup(group_cf.get(), subgroup_cf.get(), 0, 0, 0));
      }
    }
    if (!group_dict) {
      group_dict.reset(IOReportCopyChannelsInGroup(group_cf.get(), nullptr, 0, 0, 0));
    }
    merge_into(merged, group_dict.get());
  }
  if (merged) {
    return merged;
  }
  CFRef<CFDictionaryRef> all_channels(IOReportCopyAllChannels(0, 0));
  if (!all_channels) {
    return CFRef<CFMutableDictionaryRef>();
  }
  return CFRef<CFMutableDictionaryRef>(
      CFDictionaryCreateMutableCopy(kCFAllocatorDefault, 0, all_channels.get()));
}

struct SubscriptionHandle {
  CFRef<CFTypeRef> subscription;
  CFRef<CFMutableDictionaryRef> subscribed_channels;
};

SubscriptionHandle create_subscription(bool meter_mode) {
  SubscriptionHandle handle;
  CFRef<CFMutableDictionaryRef> desired = copy_channels_for_mode(meter_mode);
  if (!desired) {
    return handle;
  }
  CFMutableDictionaryRef subscribed_raw = nullptr;
  CFRef<CFTypeRef> sub(
      IOReportCreateSubscription(nullptr, desired.get(), &subscribed_raw, 0, nullptr));
  CFRef<CFMutableDictionaryRef> subscribed(subscribed_raw);
  if (!sub || !subscribed) {
    return handle;
  }
  handle.subscription = std::move(sub);
  handle.subscribed_channels = std::move(subscribed);
  return handle;
}

struct ChannelRecord {
  std::string group;
  std::string subgroup;
  std::string name;
  int32_t format = 0;
  std::string unit;
  bool has_value = false;
  int64_t value = 0;
  bool has_states = false;
  std::vector<std::pair<std::string, int64_t>> states;
};

std::vector<ChannelRecord> collect_records(CFDictionaryRef sample, bool meter_mode) {
  std::vector<ChannelRecord> records;
  CFArrayRef array = extract_channels_array(sample);
  if (array == nullptr) {
    return records;
  }
  const CFIndex count = CFArrayGetCount(array);
  records.reserve(static_cast<std::size_t>(count));
  for (CFIndex idx = 0; idx < count; ++idx) {
    const void* item_raw = CFArrayGetValueAtIndex(array, idx);
    if (item_raw == nullptr || CFGetTypeID(item_raw) != CFDictionaryGetTypeID()) {
      continue;
    }
    auto channel = static_cast<CFDictionaryRef>(item_raw);
    std::string group = cf_string_to_std(IOReportChannelGetGroup(channel));
    if (!is_target_group(group)) {
      continue;
    }
    std::string subgroup = cf_string_to_std(IOReportChannelGetSubGroup(channel));
    std::string name = cf_string_to_std(IOReportChannelGetChannelName(channel));
    std::string unit = cf_string_to_std(IOReportChannelGetUnitLabel(channel));
    if (meter_mode && !is_meter_channel(group, subgroup, name, unit)) {
      continue;
    }
    const int32_t format = static_cast<int32_t>(IOReportChannelGetFormat(channel));
    ChannelRecord rec;
    rec.group = std::move(group);
    rec.subgroup = std::move(subgroup);
    rec.name = std::move(name);
    rec.format = format;
    rec.unit = std::move(unit);
    if (meter_mode) {
      if (format == kFormatSimple) {
        rec.has_value = true;
        rec.value = IOReportSimpleGetIntegerValue(channel, 0);
      } else if (format == kFormatState) {
        rec.has_states = true;
        const int32_t state_count = IOReportStateGetCount(channel);
        if (state_count > 0) {
          rec.states.reserve(static_cast<std::size_t>(state_count));
        }
        for (int32_t state_idx = 0; state_idx < state_count; ++state_idx) {
          std::string state_name =
              cf_string_to_std(IOReportStateGetNameForIndex(channel, state_idx));
          if (state_name.empty()) {
            state_name = "state_" + std::to_string(state_idx);
          }
          const int64_t ticks = IOReportStateGetResidency(channel, state_idx);
          rec.states.emplace_back(std::move(state_name), ticks);
        }
      }
    }
    records.push_back(std::move(rec));
  }
  std::stable_sort(records.begin(), records.end(),
                   [](const ChannelRecord& lhs, const ChannelRecord& rhs) {
                     return std::tie(lhs.group, lhs.subgroup, lhs.name, lhs.format, lhs.unit) <
                            std::tie(rhs.group, rhs.subgroup, rhs.name, rhs.format, rhs.unit);
                   });
  return records;
}

std::string serialize_records(const std::vector<ChannelRecord>& records, bool include_elapsed,
                              double elapsed_seconds) {
  std::ostringstream out;
  out << "{\"available\": true, \"scope\": " << json_escape(kScopeValue)
      << ", \"not_process_isolated\": true";
  if (include_elapsed) {
    char elapsed_buf[64];
    if (std::isfinite(elapsed_seconds)) {
      std::snprintf(elapsed_buf, sizeof(elapsed_buf), "%.9f", elapsed_seconds);
    } else {
      std::snprintf(elapsed_buf, sizeof(elapsed_buf), "null");
    }
    out << ", \"elapsed_seconds\": " << elapsed_buf;
  }
  out << ", \"channels\": [";
  for (std::size_t idx = 0; idx < records.size(); ++idx) {
    const ChannelRecord& rec = records[idx];
    if (idx > 0) {
      out << ", ";
    }
    out << "{\"group\": " << json_escape(rec.group)
        << ", \"subgroup\": " << json_escape(rec.subgroup)
        << ", \"name\": " << json_escape(rec.name) << ", \"format\": " << rec.format
        << ", \"unit\": " << json_escape(rec.unit);
    if (rec.has_value) {
      out << ", \"value\": " << rec.value;
    } else if (rec.has_states) {
      out << ", \"states\": {";
      for (std::size_t state_idx = 0; state_idx < rec.states.size(); ++state_idx) {
        if (state_idx > 0) {
          out << ", ";
        }
        out << json_escape(rec.states[state_idx].first) << ": " << rec.states[state_idx].second;
      }
      out << "}";
    }
    out << "}";
  }
  out << "]}";
  return out.str();
}

std::string serialize_unavailable(std::string_view reason, bool include_elapsed,
                                  double elapsed_seconds) {
  std::ostringstream out;
  out << "{\"available\": false, \"unavailable_reason\": " << json_escape(reason)
      << ", \"scope\": " << json_escape(kScopeValue) << ", \"not_process_isolated\": true";
  if (include_elapsed) {
    char elapsed_buf[64];
    if (std::isfinite(elapsed_seconds)) {
      std::snprintf(elapsed_buf, sizeof(elapsed_buf), "%.9f", elapsed_seconds);
    } else {
      std::snprintf(elapsed_buf, sizeof(elapsed_buf), "null");
    }
    out << ", \"elapsed_seconds\": " << elapsed_buf;
  }
  out << ", \"channels\": []}";
  return out.str();
}

int run_list_channels() {
  if (!ioreport_symbols_available()) {
    std::cout << serialize_unavailable("libIOReport symbols unavailable on this host", false, 0.0)
              << '\n';
    std::cout.flush();
    return 0;
  }
  SubscriptionHandle handle = create_subscription(false);
  if (!handle.subscription || !handle.subscribed_channels) {
    std::cout << serialize_unavailable(
                     "IOReport subscription returned no target channels on this host", false, 0.0)
              << '\n';
    std::cout.flush();
    return 0;
  }
  CFRef<CFDictionaryRef> sample(
      IOReportCreateSamples(handle.subscription.get(), handle.subscribed_channels.get(), nullptr));
  if (!sample) {
    std::cout << serialize_unavailable("IOReportCreateSamples returned null on this host", false,
                                       0.0)
              << '\n';
    std::cout.flush();
    return 0;
  }
  const std::vector<ChannelRecord> records = collect_records(sample.get(), false);
  std::cout << serialize_records(records, false, 0.0) << '\n';
  std::cout.flush();
  return 0;
}

int run_meter() {
  const bool symbols_ok = ioreport_symbols_available();
  SubscriptionHandle handle;
  std::string unavailable_reason;
  if (!symbols_ok) {
    unavailable_reason = "libIOReport symbols unavailable on this host";
  } else {
    handle = create_subscription(true);
    if (!handle.subscription || !handle.subscribed_channels) {
      unavailable_reason = "IOReport subscription returned no target channels on this host";
    }
  }

  CFRef<CFDictionaryRef> before_sample;
  bool started = false;
  std::chrono::steady_clock::time_point start_time{};

  std::string line;
  while (std::getline(std::cin, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line == "START") {
      start_time = std::chrono::steady_clock::now();
      started = true;
      if (unavailable_reason.empty()) {
        before_sample.reset(IOReportCreateSamples(handle.subscription.get(),
                                                  handle.subscribed_channels.get(), nullptr));
      } else {
        before_sample.reset();
      }
      std::cout << "OK\n";
      std::cout.flush();
    } else if (line == "STOP") {
      const auto stop_time = std::chrono::steady_clock::now();
      const double elapsed_seconds =
          started ? std::chrono::duration<double>(stop_time - start_time).count() : 0.0;
      if (!started) {
        std::cout << serialize_unavailable("STOP received without preceding START", true, 0.0)
                  << '\n';
      } else if (!unavailable_reason.empty()) {
        std::cout << serialize_unavailable(unavailable_reason, true, elapsed_seconds) << '\n';
      } else if (!before_sample) {
        std::cout << serialize_unavailable("IOReportCreateSamples returned null at START", true,
                                           elapsed_seconds)
                  << '\n';
      } else {
        CFRef<CFDictionaryRef> after_sample(IOReportCreateSamples(
            handle.subscription.get(), handle.subscribed_channels.get(), nullptr));
        if (!after_sample) {
          std::cout << serialize_unavailable("IOReportCreateSamples returned null at STOP", true,
                                             elapsed_seconds)
                    << '\n';
        } else {
          CFRef<CFDictionaryRef> delta(
              IOReportCreateSamplesDelta(before_sample.get(), after_sample.get(), nullptr));
          if (!delta) {
            std::cout << serialize_unavailable("IOReportCreateSamplesDelta returned null", true,
                                               elapsed_seconds)
                      << '\n';
          } else {
            const std::vector<ChannelRecord> records = collect_records(delta.get(), true);
            std::cout << serialize_records(records, true, elapsed_seconds) << '\n';
          }
        }
      }
      before_sample.reset();
      started = false;
      std::cout.flush();
    } else if (line == "QUIT") {
      return 0;
    } else if (line.empty()) {
      continue;
    } else {
      std::cerr << "Unknown meter command: " << line << '\n';
      std::cerr.flush();
      return 2;
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "Usage: metal_ioreport_probe (--list-channels | --meter)\n";
    return 2;
  }
  const std::string_view mode(argv[1]);
  if (mode == "--list-channels") {
    return run_list_channels();
  }
  if (mode == "--meter") {
    return run_meter();
  }
  std::cerr << "Unknown option: " << mode
            << "\nUsage: metal_ioreport_probe (--list-channels | --meter)\n";
  return 2;
}
