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
constexpr std::uint64_t kStackTop = 0x5000;

// Same seed as KuberaJit.ShiftRotateChainMatchesInterpreter -- reused verbatim so the starting
// values line up with a chain already differentially tested against the interpreter.
seven::CpuState seed_state() {
  seven::CpuState state{};
  state.mode = seven::ExecutionMode::long64;
  state.rip = kBase;
  state.gpr[4] = kStackTop;                // rsp
  state.gpr[0] = 0x0000'0000'FFFF'FFF0ull;  // rax
  state.gpr[1] = 0x0000'0000'0000'0011ull;  // rcx
  state.gpr[2] = 0x0000'0000'8000'0001ull;  // rdx
  state.gpr[3] = 0x0000'0000'0000'0007ull;  // rbx
  state.gpr[6] = 0x0F0F'0F0F'0F0F'0F0Full;  // rsi
  state.gpr[7] = 0x1234'5678'9ABC'DEF0ull;  // rdi
  return state;
}

}  // namespace

Result run_shift_rotate_chain() {
  // SHL/SHR/SAR/ROL/ROR by both count-1 and count-imm8 forms, both 32- and 64-bit widths.
  // Byte-for-byte the same chain as KuberaJit.ShiftRotateChainMatchesInterpreter.
  const std::vector<std::uint8_t> bytes = {
      0xD1, 0xE0,              // shl eax, 1
      0xD1, 0xEB,              // shr ebx, 1
      0xD1, 0xF9,              // sar ecx, 1
      0xD1, 0xC2,              // rol edx, 1
      0xD1, 0xCE,              // ror esi, 1
      0xC1, 0xE7, 0x05,        // shl edi, 5
      0xC1, 0xE8, 0x03,        // shr eax, 3
      0xC1, 0xFB, 0x02,        // sar ebx, 2
      0xC1, 0xC1, 0x03,        // rol ecx, 3
      0xC1, 0xCA, 0x04,        // ror edx, 4
      0x48, 0xD1, 0xE0,        // shl rax, 1
      0x48, 0xD1, 0xEB,        // shr rbx, 1
      0x48, 0xD1, 0xF9,        // sar rcx, 1
      0x48, 0xD1, 0xC2,        // rol rdx, 1
      0x48, 0xD1, 0xCE,        // ror rsi, 1
      0x48, 0xC1, 0xE7, 0x07,  // shl rdi, 7
      0x48, 0xC1, 0xE8, 0x06,  // shr rax, 6
      0x48, 0xC1, 0xFB, 0x05,  // sar rbx, 5
      0x48, 0xC1, 0xC1, 0x09,  // rol rcx, 9
      0x48, 0xC1, 0xCA, 0x02,  // ror rdx, 2
  };
  constexpr std::size_t kInstrsPerPass = 20;
  constexpr std::size_t kPasses = 2'000'000;  // 40M retired instructions per path

  Result result;
  result.name = "shift_rotate_chain";
  result.description =
      "Runs a 20-instruction SHL/SHR/SAR/ROL/ROR chain (immediate counts, 32- and 64-bit widths, "
      "register operands only) repeatedly and compares JIT vs interpreter throughput.";

  // JIT path.
  seven::CpuState jit_state = seed_state();
  seven::Memory jit_memory{};
  jit_memory.map(kBase, 0x1000);
  if (!jit_memory.write(kBase, bytes.data(), bytes.size())) {
    result.matched_interpreter = false;
    return result;
  }

  seven_jit::JitExecutor jit_executor;
  std::uint64_t jit_retired = 0;
  Timer jit_timer;
  jit_timer.start();
  for (std::size_t pass = 0; pass < kPasses; ++pass) {
    jit_state.rip = kBase;
    const auto pass_result = jit_executor.run(jit_state, jit_memory, kInstrsPerPass);
    jit_retired += pass_result.retired;
  }
  result.jit_ns = jit_timer.stop_ns();

  // Interpreter path -- also serves as the correctness-gate reference run.
  seven::CpuState interp_state = seed_state();
  seven::Memory interp_memory{};
  interp_memory.map(kBase, 0x1000);
  if (!interp_memory.write(kBase, bytes.data(), bytes.size())) {
    result.matched_interpreter = false;
    return result;
  }

  seven::Executor executor;
  std::uint64_t interp_retired = 0;
  Timer interp_timer;
  interp_timer.start();
  for (std::size_t pass = 0; pass < kPasses; ++pass) {
    interp_state.rip = kBase;
    const auto pass_result = executor.run(interp_state, interp_memory, kInstrsPerPass);
    interp_retired += pass_result.retired;
  }
  result.interp_ns = interp_timer.stop_ns();

  result.instructions = jit_retired;

  bool matched = jit_retired == interp_retired;
  for (std::size_t i = 0; i < 8; ++i) {
    matched = matched && jit_state.gpr[i] == interp_state.gpr[i];
  }
  matched = matched && (jit_state.rflags & seven::kAluStatusFlagsMask) ==
                            (interp_state.rflags & seven::kAluStatusFlagsMask);
  result.matched_interpreter = matched;

  return result;
}

}  // namespace bench
