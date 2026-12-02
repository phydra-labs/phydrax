// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#pragma once
#include <exception>
#include <stdexcept>
#include <string>
#include <thread>

namespace phx::amgx {
// Selection or drain failures leave handles definitely live. A failed vendor
// destroy has unspecified ownership: quarantine, never reuse or destroy twice.
struct Retirement {
  bool pending = false;
  bool uncertain_finalize = false;
  int restore_device = -1;
  std::thread::id restore_thread{};
  void require_available() const {
    if (pending) throw std::runtime_error("AmgX resources are retiring or quarantined");
  }
};

template <class Map, class Operations>
void retire(Map& resources, bool& initialized, Retirement& state, Operations& ops) {
  if (resources.empty() && !initialized && state.restore_device < 0) {
    state.pending = false;
    return;
  }
  if (state.restore_device >= 0 && state.restore_thread != std::this_thread::get_id())
    throw std::runtime_error("AmgX device restoration requires its original caller thread");
  state.pending = true;
  if (state.restore_device < 0) {
    state.restore_device = ops.current();
    state.restore_thread = std::this_thread::get_id();
  }
  std::string primary;
  for (auto it = resources.begin(); it != resources.end();) {
    auto& item = it->second;
    try {
      if (item.uncertain) throw std::runtime_error("AmgX teardown: uncertain handle ownership");
      ops.select(it->first);
      ops.drain();
      if (item.handle) {
        item.uncertain = true;
        ops.destroy_resource(item.handle);
        item.handle = nullptr;
        item.uncertain = false;
      }
      if (item.config) {
        item.uncertain = true;
        ops.destroy_config(item.config);
        item.config = nullptr;
        item.uncertain = false;
      }
      it = resources.erase(it);
    } catch (const std::exception& e) {
      if (!primary.empty()) primary += "; ";
      primary += e.what();
      ++it;
    }
  }
  if (resources.empty() && initialized && primary.empty()) {
    try {
      if (state.uncertain_finalize)
        throw std::runtime_error("AmgX finalization ownership uncertain");
      state.uncertain_finalize = true;
      ops.finalize();
      initialized = false;
      state.uncertain_finalize = false;
    } catch (const std::exception& e) {
      primary = e.what();
    }
  }
  try {
    ops.select(state.restore_device);
    state.restore_device = -1;
    state.restore_thread = {};
  } catch (const std::exception& e) {
    if (!primary.empty()) primary += "; ";
    primary += "AmgX device restore: ";
    primary += e.what();
  }
  if (!primary.empty()) throw std::runtime_error(primary);
  state.pending = false;
}
}  // namespace phx::amgx
