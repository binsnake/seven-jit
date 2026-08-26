#pragma once

#include "bench_common.hpp"

// One function per benchmark, each implemented in its own bench_*.cpp. main.cpp calls all of them and
// prints a summary table. Every implementation runs the same instruction bytes through both
// seven_jit::JitExecutor and the plain seven::Executor, checks the two land on the same final
// state, and only then reports timing -- see bench_common.hpp's Result::matched_interpreter.

namespace bench {

Result run_alu_register_chain();
Result run_shift_rotate_chain();
Result run_memory_basedisp_chain();
Result run_memory_sib_chain();
Result run_memory_rip_relative_chain();
Result run_direct_branch_loop();
Result run_indirect_branch_loop();
Result run_call_ret_roundtrip();
Result run_push_pop_prologue();
Result run_callout_bridge_mix();
Result run_unrelated_code_write();
Result run_mixed_representative_workload();

}  // namespace bench
