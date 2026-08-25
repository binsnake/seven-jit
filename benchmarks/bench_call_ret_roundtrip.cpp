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
constexpr std::uint64_t kCallee = kBase + 0x100;
constexpr std::uint64_t kStackTop = 0x6000;
constexpr std::uint32_t kInitialRcx = 0x7FFFFFFF;
constexpr std::uint32_t kAddend = 0x00000007;  // rbx, added into eax by the callee each pass
constexpr std::uint64_t kDesiredPasses = 3'000'000;
constexpr std::uint64_t kInstructionsPerPass = 5;  // call, add, ret, sub, jne
constexpr std::size_t kMaxInstructions = kDesiredPasses * kInstructionsPerPass;

// caller: call callee ; sub ecx, 1 ; jne caller (back to the call)
// callee: add eax, ebx ; ret
// disp32 for the call and rel8 for the jne were both cross-checked against
// KuberaJitExecutor.CallJumpsToCalleeAndRetReturnsToCallerAcrossSeparateCacheEntries and
// KuberaJitExecutor.TightLoopStaysInCompiledCodeAcrossIterations in
// tests/kubera_jit_executor_tests.cpp: call's disp32 = kCallee - (kBase+5) = 0xFB, matching that
// test exactly since call is likewise the first instruction at kBase there; jne's rel8 here is
// -10 (0xF6) instead of that test's -5 (0xFB) only because the call instruction now sits between
// the jne and its target -- same "jump to the start of the loop body" shape, just a wider gap.
const std::vector<std::uint8_t> kCallerBytes = {
    0xE8, 0xFB, 0x00, 0x00, 0x00,  // call kCallee
    0x83, 0xE9, 0x01,              // sub ecx, 1
    0x75, 0xF6,                    // jne caller_start (rel8 = -10)
};
const std::vector<std::uint8_t> kCalleeBytes = {
    0x01, 0xD8,  // add eax, ebx
    0xC3,        // ret
};

seven::CpuState seed_state() {
  seven::CpuState state{};
  state.mode = seven::ExecutionMode::long64;
  state.rip = kBase;
  state.gpr[4] = kStackTop;      // rsp
  state.gpr[1] = kInitialRcx;    // rcx -- large enough the loop never naturally exits
  state.gpr[3] = kAddend;        // rbx -- callee's addend
  return state;
}

}  // namespace

Result run_call_ret_roundtrip() {
  Result result;
  result.name = "call_ret_roundtrip";
  result.description =
      "Times a caller loop that CALLs a small callee (one ALU op + RET) and then loops back with "
      "sub/jne every pass, comparing JIT and interpreter throughput on repeated CALL/RET "
      "push/pop round trips rather than a single call.";

  seven::Memory jit_memory{};
  jit_memory.map(kBase, 0x1000);
  bool ok = jit_memory.write(kBase, kCallerBytes.data(), kCallerBytes.size());
  ok = ok && jit_memory.write(kCallee, kCalleeBytes.data(), kCalleeBytes.size());
  jit_memory.map(kStackTop - 0x1000, 0x2000, seven::kMemoryPermissionReadWrite);

  seven::CpuState jit_state = seed_state();
  seven_jit::JitExecutor jit_executor;

  Timer jit_timer;
  jit_timer.start();
  const auto jit_result = jit_executor.run(jit_state, jit_memory, kMaxInstructions);
  result.jit_ns = jit_timer.stop_ns();

  seven::Memory interp_memory{};
  interp_memory.map(kBase, 0x1000);
  ok = ok && interp_memory.write(kBase, kCallerBytes.data(), kCallerBytes.size());
  ok = ok && interp_memory.write(kCallee, kCalleeBytes.data(), kCalleeBytes.size());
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
      jit_state.gpr[0] == interp_state.gpr[0] &&  // eax -- accumulated by the callee each pass
      jit_state.gpr[1] == interp_state.gpr[1] &&  // rcx -- loop counter
      jit_state.gpr[4] == interp_state.gpr[4] &&  // rsp -- must be balanced by call/ret
      jit_state.gpr[4] == kStackTop &&
      jit_state.rip == interp_state.rip;

  return result;
}

}  // namespace bench
