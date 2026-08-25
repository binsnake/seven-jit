#include "benchmarks.hpp"

#include <cstdint>
#include <vector>

#include "seven/executor.hpp"
#include "seven/memory.hpp"
#include "seven/types.hpp"

#include "seven_jit/jit_executor.hpp"

namespace bench {

namespace {
constexpr std::uint64_t kBase = 0x1000;
constexpr std::uint64_t kPassCount = 20'000'000;
constexpr std::size_t kMaxInstructions = static_cast<std::size_t>(kPassCount) * 2;
}  // namespace

Result run_indirect_branch_loop() {
  // sub ecx, 1 ; jmp rax -- same decrement-and-branch shape as direct_branch_loop, but the back
  // edge is an indirect jump through a register instead of a direct jne. rax holds kBase for the
  // whole run, so every pass's jmp lands back on the same compiled cache entry.
  const std::vector<std::uint8_t> bytes = {
      0x83, 0xE9, 0x01,  // sub ecx, 1
      0xFF, 0xE0,        // jmp rax
  };

  seven::Memory jit_memory{};
  jit_memory.map(kBase, 0x1000);
  (void)jit_memory.write(kBase, bytes.data(), bytes.size());
  seven::CpuState jit_state{};
  jit_state.mode = seven::ExecutionMode::long64;
  jit_state.rip = kBase;
  jit_state.gpr[0] = kBase;          // rax -- jump target
  jit_state.gpr[1] = 0x7FFFFFFFull;  // rcx -- large enough it never hits zero in this run

  seven_jit::JitExecutor jit_executor;
  Timer jit_timer;
  jit_timer.start();
  const auto jit_result = jit_executor.run(jit_state, jit_memory, kMaxInstructions);
  const double jit_ns = jit_timer.stop_ns();

  seven::Memory interp_memory{};
  interp_memory.map(kBase, 0x1000);
  (void)interp_memory.write(kBase, bytes.data(), bytes.size());
  seven::CpuState interp_state{};
  interp_state.mode = seven::ExecutionMode::long64;
  interp_state.rip = kBase;
  interp_state.gpr[0] = kBase;
  interp_state.gpr[1] = 0x7FFFFFFFull;

  seven::Executor interpreter{};
  Timer interp_timer;
  interp_timer.start();
  const auto interp_result = interpreter.run(interp_state, interp_memory, kMaxInstructions);
  const double interp_ns = interp_timer.stop_ns();

  Result result;
  result.name = "indirect_branch_loop";
  result.description =
      "Times a decrement-and-branch loop whose back edge is an indirect jmp through a register "
      "(rax) instead of a direct jne, to see how much the JIT's per-pass cache lookup costs when "
      "the target isn't a fixed displacement.";
  result.instructions = jit_result.retired;
  result.jit_ns = jit_ns;
  result.interp_ns = interp_ns;
  result.matched_interpreter = jit_result.reason == seven::StopReason::execution_limit &&
                                interp_result.reason == seven::StopReason::execution_limit &&
                                jit_result.retired == interp_result.retired &&
                                jit_state.gpr[1] == interp_state.gpr[1] &&
                                jit_state.rip == interp_state.rip;

  return result;
}

}  // namespace bench
