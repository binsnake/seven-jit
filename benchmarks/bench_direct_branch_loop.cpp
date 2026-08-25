#include "benchmarks.hpp"

#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include <iced_x86/decoder.hpp>

#include "seven/executor.hpp"
#include "seven/memory.hpp"
#include "seven/types.hpp"
#include "seven_jit/jit_executor.hpp"

namespace bench {

namespace {

constexpr std::uint64_t kBase = 0x1000;
constexpr std::uint32_t kLoopPasses = 20'000'000;
constexpr std::size_t kMaxInstructions = static_cast<std::size_t>(kLoopPasses) * 2;

seven::CpuState seed_state() {
  seven::CpuState state{};
  state.mode = seven::ExecutionMode::long64;
  state.rip = kBase;
  state.gpr[1] = 0x7FFF'FFFFull;  // rcx -- loop counter, never hits 0 within kLoopPasses
  return state;
}

}  // namespace

Result run_direct_branch_loop() {
  const std::vector<std::uint8_t> bytes = {
      0x83, 0xE9, 0x01,  // sub ecx, 1
      0x75, 0xFB,        // jne loop_start (rel8 = -5, back to the sub)
  };

  std::vector<iced_x86::Instruction> instrs;
  {
    iced_x86::Decoder decoder(64, std::span<const std::uint8_t>(bytes.data(), bytes.size()), kBase,
        iced_x86::DecoderOptions::NO_INVALID_CHECK);
    for (;;) {
      const auto decoded = decoder.decode();
      if (!decoded.has_value()) break;
      instrs.push_back(*decoded);
    }
  }
  if (instrs.size() != 2 || instrs[1].near_branch64() != kBase) {
    throw std::runtime_error("bench_direct_branch_loop: hand-assembled jne target isn't kBase");
  }

  seven::Memory jit_memory{};
  jit_memory.map(kBase, 0x1000);
  if (!jit_memory.write(kBase, bytes.data(), bytes.size())) {
    throw std::runtime_error("bench_direct_branch_loop: failed to write JIT code page");
  }
  seven::CpuState jit_state = seed_state();
  seven_jit::JitExecutor jit_executor;

  Timer jit_timer;
  jit_timer.start();
  const auto jit_result = jit_executor.run(jit_state, jit_memory, kMaxInstructions);
  const double jit_ns = jit_timer.stop_ns();

  seven::Memory interp_memory{};
  interp_memory.map(kBase, 0x1000);
  if (!interp_memory.write(kBase, bytes.data(), bytes.size())) {
    throw std::runtime_error("bench_direct_branch_loop: failed to write interpreter code page");
  }
  seven::CpuState interp_state = seed_state();
  seven::Executor interpreter{};

  Timer interp_timer;
  interp_timer.start();
  const auto interp_result = interpreter.run(interp_state, interp_memory, kMaxInstructions);
  const double interp_ns = interp_timer.stop_ns();

  Result result;
  result.name = "direct_branch_loop";
  result.description =
      "Times a tight sub ecx,1 / jne back-edge loop staying resident in one compiled block across "
      "20 million passes, against the interpreter stepping the same loop one instruction at a time.";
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
