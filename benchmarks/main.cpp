#include <cstdio>
#include <string>
#include <vector>

#include "benchmarks.hpp"

// Runs every benchmark in this directory and prints one summary table. Each benchmark measures
// seven_jit::JitExecutor against the plain seven::Executor on a different instruction mix -- see
// the individual bench_*.cpp files for what each one is actually exercising and why. This is meant
// to be re-run any time BlockCompiler or JitExecutor changes, not a one-off measurement -- numbers
// here should always reflect the current build, not a remembered figure from a design note.
int main() {
  const std::vector<bench::Result> results = {
      bench::run_alu_register_chain(),
      bench::run_shift_rotate_chain(),
      bench::run_memory_basedisp_chain(),
      bench::run_memory_sib_chain(),
      bench::run_memory_rip_relative_chain(),
      bench::run_direct_branch_loop(),
      bench::run_indirect_branch_loop(),
      bench::run_call_ret_roundtrip(),
      bench::run_push_pop_prologue(),
      bench::run_callout_bridge_mix(),
      bench::run_unrelated_code_write(),
      bench::run_mixed_representative_workload(),
  };

  std::printf("%-32s %10s %14s %14s %10s %8s\n", "benchmark", "instrs", "jit ns/instr",
              "interp ns/instr", "speedup", "status");
  std::printf("%s\n", std::string(96, '-').c_str());

  bool any_failed = false;
  for (const auto& r : results) {
    const char* status = r.matched_interpreter ? "OK" : "MISMATCH";
    if (!r.matched_interpreter) any_failed = true;
    std::printf("%-32s %10llu %14.4f %14.4f %9.2fx %8s\n", r.name.c_str(),
                static_cast<unsigned long long>(r.instructions), r.jit_ns_per_instr(),
                r.interp_ns_per_instr(), r.speedup(), status);
  }

  std::printf("\n");
  for (const auto& r : results) {
    std::printf("%-32s %s\n", r.name.c_str(), r.description.c_str());
  }

  if (any_failed) {
    std::printf("\nAt least one benchmark's JIT output did not match the interpreter -- its "
                "numbers above are not meaningful, treat this as a correctness bug, not a "
                "performance result.\n");
    return 1;
  }
  return 0;
}
