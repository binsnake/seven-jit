#include <cstdint>
#include <vector>

#include "benchmarks.hpp"

#include "seven/executor.hpp"
#include "seven/memory.hpp"
#include "seven/types.hpp"
#include "seven_jit/jit_executor.hpp"

namespace bench {

namespace {

constexpr std::uint64_t kBase = 0x1000;
constexpr std::uint64_t kStackTop = 0x6000;
constexpr std::uint32_t kAddend = 0x11;
constexpr std::uint64_t kSeedRbx = 0x1234;
constexpr std::uint64_t kDesiredPasses = 20'000'000;
constexpr std::uint64_t kInstructionsPerPass = 5;  // push, add, pop, sub, jne
constexpr std::size_t kMaxInstructions = kDesiredPasses * kInstructionsPerPass;

// loop_start:
//   push rbx                53
//   add eax, ecx            01 C8
//   pop rbx                 5B
//   sub edx, 1               83 EA 01
//   jne loop_start           75 F7  (rel8 = -9, back to the push)
// The callee-saved-register-spill shape a real non-leaf function's prologue/epilogue takes around
// its body, isolating PUSH/POP's own cost the way call_ret_roundtrip isolates CALL/RET's.
const std::vector<std::uint8_t> kBytes = {
    0x53,
    0x01, 0xC8,
    0x5B,
    0x83, 0xEA, 0x01,
    0x75, 0xF7,
};

seven::CpuState seed_state() {
  seven::CpuState state{};
  state.mode = seven::ExecutionMode::long64;
  state.rip = kBase;
  state.gpr[4] = kStackTop;   // rsp
  state.gpr[1] = kAddend;     // rcx
  state.gpr[2] = static_cast<std::uint32_t>(kDesiredPasses);  // rdx -- loop counter
  state.gpr[3] = kSeedRbx;    // rbx -- pushed and popped every pass, must survive unchanged
  return state;
}

}  // namespace

Result run_push_pop_prologue() {
  Result result;
  result.name = "push_pop_prologue";
  result.description =
      "Times a push rbx / add eax,ecx / pop rbx / sub edx,1 / jne loop, the callee-saved-register "
      "spill shape a real function prologue and epilogue take around its body, for 20 million "
      "passes on both the JIT and the interpreter. Before PUSH/POP had native codegen, PUSH wasn't "
      "even callout-eligible, so this exact shape would have permanently fragmented into three "
      "cache entries on every visit instead of compiling as one resident block.";

  seven::Memory jit_memory{};
  jit_memory.map(kBase, 0x1000);
  bool ok = jit_memory.write(kBase, kBytes.data(), kBytes.size());
  jit_memory.map(kStackTop - 0x1000, 0x2000, seven::kMemoryPermissionReadWrite);

  seven::CpuState jit_state = seed_state();
  seven_jit::JitExecutor jit_executor;

  Timer jit_timer;
  jit_timer.start();
  const auto jit_result = jit_executor.run(jit_state, jit_memory, kMaxInstructions);
  result.jit_ns = jit_timer.stop_ns();

  seven::Memory interp_memory{};
  interp_memory.map(kBase, 0x1000);
  ok = ok && interp_memory.write(kBase, kBytes.data(), kBytes.size());
  interp_memory.map(kStackTop - 0x1000, 0x2000, seven::kMemoryPermissionReadWrite);

  seven::CpuState interp_state = seed_state();
  seven::Executor interpreter{};

  Timer interp_timer;
  interp_timer.start();
  const auto interp_result = interpreter.run(interp_state, interp_memory, kMaxInstructions);
  result.interp_ns = interp_timer.stop_ns();

  result.instructions = jit_result.retired;

  result.matched_interpreter =
      ok &&
      jit_result.reason == seven::StopReason::execution_limit &&
      interp_result.reason == seven::StopReason::execution_limit &&
      jit_result.retired == interp_result.retired &&
      jit_state.gpr[0] == interp_state.gpr[0] &&  // eax -- accumulated by the loop body each pass
      jit_state.gpr[3] == interp_state.gpr[3] &&  // rbx -- must survive every push/pop round trip
      jit_state.gpr[3] == kSeedRbx &&
      jit_state.gpr[4] == interp_state.gpr[4] &&  // rsp -- must be balanced by push/pop
      jit_state.gpr[4] == kStackTop &&
      jit_state.rip == interp_state.rip;

  return result;
}

}  // namespace bench
