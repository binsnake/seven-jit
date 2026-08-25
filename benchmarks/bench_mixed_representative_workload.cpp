#include "benchmarks.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include "seven/executor.hpp"
#include "seven/memory.hpp"
#include "seven/types.hpp"
#include "seven_jit/jit_executor.hpp"

namespace bench {

namespace {

constexpr std::uint64_t kBase = 0x1000;
constexpr std::uint64_t kDataBase = 0x2000;
constexpr std::uint64_t kPassCount = 20'000'000;
constexpr std::size_t kLoopInstrCount = 5;
// Generously larger than 5 * kPassCount so the loop's own natural exit (r15 hitting 0, then the
// hlt right after it) is what stops run(), never the instruction budget.
constexpr std::size_t kMaxInstructions = static_cast<std::size_t>(kPassCount) * kLoopInstrCount * 2;

// loop_start:
//   add eax, ecx                  01 C8
//   rol edx, 3                    C1 C2 03
//   add eax, [rbx+rsi*4+0x10]     03 44 B3 10
//   dec r15                       49 FF CF
//   jne loop_start                75 F2   (disp8 = -14, back to the add at offset 0)
// hlt                             F4      (marks a clean, deterministic stop once r15 hits 0)
const std::vector<std::uint8_t> kCode = {
    0x01, 0xC8,
    0xC1, 0xC2, 0x03,
    0x03, 0x44, 0xB3, 0x10,
    0x49, 0xFF, 0xCF,
    0x75, 0xF2,
    0xF4,
};

seven::CpuState seed_state() {
  seven::CpuState state{};
  state.mode = seven::ExecutionMode::long64;
  state.rip = kBase;
  state.gpr[1] = 0x0000'0000'0000'1357ull;  // rcx
  state.gpr[2] = 0x0000'0000'9E37'79B9ull;  // rdx
  state.gpr[3] = kDataBase;                 // rbx
  state.gpr[6] = 1;                         // rsi: index
  state.gpr[15] = kPassCount;               // r15: loop counter
  return state;
}

void setup_memory(seven::Memory& memory) {
  memory.map(kBase, 0x1000);
  (void)memory.write(kBase, kCode.data(), kCode.size());

  memory.map(kDataBase, 0x1000, seven::kMemoryPermissionReadWrite);
  std::array<std::uint8_t, 32> data_seed{};
  for (std::size_t i = 0; i < data_seed.size(); ++i) {
    data_seed[i] = static_cast<std::uint8_t>(0x11 * (i + 1));
  }
  // rbx + rsi*4 + 0x10 == kDataBase + 0x14 -- the actual dword the loop reads every pass.
  const std::uint32_t mem_operand_value = 0x0BADC0DEu;
  std::memcpy(data_seed.data() + 0x14, &mem_operand_value, sizeof(mem_operand_value));
  (void)memory.write(kDataBase, data_seed.data(), data_seed.size());
}

}  // namespace

Result run_mixed_representative_workload() {
  Result result;
  result.name = "mixed_representative_workload";
  result.description =
      "Runs a composite loop body -- register ALU add, a 32-bit rotate, a SIB-addressed memory "
      "add, a 64-bit decrement, and a conditional branch back to the top -- for 20 million passes "
      "on both the JIT and the interpreter. All five instructions compile into one resident block "
      "(the decrement isn't natively codegen'd, but it's callout-eligible, so it still runs inline "
      "rather than dropping to the interpreter); this is meant to be closer to a real function "
      "body than the other nine, narrower benchmarks.";

  seven::Memory jit_memory{};
  setup_memory(jit_memory);
  seven::CpuState jit_state = seed_state();
  seven_jit::JitExecutor jit_executor;

  Timer jit_timer;
  jit_timer.start();
  const auto jit_result = jit_executor.run(jit_state, jit_memory, kMaxInstructions);
  result.jit_ns = jit_timer.stop_ns();

  seven::Memory interp_memory{};
  setup_memory(interp_memory);
  seven::CpuState interp_state = seed_state();
  seven::Executor interpreter;

  Timer interp_timer;
  interp_timer.start();
  const auto interp_result = interpreter.run(interp_state, interp_memory, kMaxInstructions);
  result.interp_ns = interp_timer.stop_ns();

  result.instructions = jit_result.retired;

  constexpr std::uint64_t kAluMask = seven::kAluStatusFlagsMask;
  result.matched_interpreter =
      jit_result.reason == interp_result.reason && jit_result.retired == interp_result.retired &&
      jit_state.rip == interp_state.rip && jit_state.gpr[0] == interp_state.gpr[0] &&
      jit_state.gpr[2] == interp_state.gpr[2] && jit_state.gpr[15] == interp_state.gpr[15] &&
      (jit_state.rflags & kAluMask) == (interp_state.rflags & kAluMask);

  return result;
}

}  // namespace bench
