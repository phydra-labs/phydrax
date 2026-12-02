"""Ownership after partial vendor teardown, using the production retirement routine."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest


_SOURCE = r"""
#include "resource_retirement.hpp"
#include <cassert>
#include <map>
#include <vector>
struct Entry { int* handle; int* config; bool uncertain = false; };
struct Ops {
  int device = 7;
  std::string fail;
  std::vector<int> freed;
  int finals = 0;
  int current() { return device; }
  void select(int n) { if (n == 7 && fail.find("restore") != std::string::npos) throw std::runtime_error("restore-failure"); if (n==2 && fail=="select") throw std::runtime_error("select-failure"); device = n; }
  void drain() { if (device == 2 && fail == "drain") throw std::runtime_error("drain-failure"); }
  void destroy_resource(int* p) { assert(*p == device); if (device==2 && fail=="resource") throw std::runtime_error("resource-failure"); freed.push_back(*p); }
  void destroy_config(int* p) { assert(*p == 10 + device); if (device == 2 && fail.find("config") != std::string::npos) throw std::runtime_error("config-failure"); freed.push_back(*p); }
  void finalize() { ++finals; if (fail == "final") throw std::runtime_error("final-failure"); }
};
int main(int argc, char** argv) {
  assert(argc == 2); int a=1,b=2,c=11,d=12;
  std::map<int,Entry> m{{1,{&a,&c}}, {2,{&b,&d}}};
  int third=3, third_config=13;
  if (std::string(argv[1]).find("config")!=std::string::npos || std::string(argv[1])=="resource") m.emplace(3,Entry{&third,&third_config});
  Ops ops; ops.fail = argv[1]; bool initialized = true; phx::amgx::Retirement state;
  std::string reason;
  try { phx::amgx::retire(m,initialized,state,ops); } catch(const std::exception& e) { reason=e.what(); }
  assert(!reason.empty() && state.pending && !m.count(1));
  assert(!m.count(3));  // Known handles after a quarantined owner still retire.
  bool denied=false; try { state.require_available(); } catch(const std::runtime_error&) { denied=true; }
  assert(denied);
  if (ops.fail.find("restore") != std::string::npos) {
    bool other_denied=false;
    std::thread other([&] { try { phx::amgx::retire(m,initialized,state,ops); } catch (const std::runtime_error& e) { other_denied=std::string(e.what()).find("original caller thread")!=std::string::npos; } });
    other.join(); assert(other_denied);
  }
  if (ops.fail.find("restore") == std::string::npos) assert(ops.device==7);
  if (ops.fail.find("config") != std::string::npos) {
    assert(m.at(2).handle==nullptr && m.at(2).config!=nullptr && m.at(2).uncertain);
    assert(reason.find("config-failure")==0);
    if (ops.fail=="config-restore") assert(reason.find("restore-failure")!=std::string::npos);
  }
  auto previously_freed=ops.freed; ops.fail.clear();
  try { phx::amgx::retire(m,initialized,state,ops); }
  catch(const std::exception&) { assert(ops.freed==previously_freed && state.pending && ops.finals<=1 && ops.device==7); return 0; }
  assert(m.empty() && !initialized && !state.pending && ops.device==7 && ops.finals==1);
  phx::amgx::retire(m,initialized,state,ops);
  assert(ops.finals==1 && ops.device==7);
  state.require_available();
  assert((ops.freed==std::vector<int>{1,11,2,12}));
}
"""


@pytest.fixture(scope="module")
def retirement_harness(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("amgx-retirement")
    include = Path(__file__).resolve().parents[2] / "native/cuda/src/amgx"
    source = directory / "retire.cpp"
    source.write_text(_SOURCE)
    windows = os.name == "nt"
    compiler = shutil.which("cl" if windows else "c++")
    if compiler is None:
        pytest.fail("AmgX retirement tests require a C++ compiler.")
    target = directory / ("retire.exe" if windows else "retire")
    flags = (
        ["/std:c++17", "/EHsc", f"/I{include}", str(source), f"/Fe{target}"]
        if windows
        else ["-std=c++17", "-I", str(include), str(source), "-o", str(target)]
    )
    subprocess.run([compiler, *flags], cwd=directory, check=True)
    return target


@pytest.mark.parametrize(
    "failure",
    ["select", "drain", "resource", "config", "restore", "config-restore", "final"],
)
def test_partial_retirement_preserves_ownership(
    retirement_harness: Path, failure: str
) -> None:
    subprocess.run([str(retirement_harness), failure], check=True)
