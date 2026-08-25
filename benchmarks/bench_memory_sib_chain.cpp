#include "benchmarks.hpp"

#include <array>
#include <cstdint>
#include <vector>

#include "seven/executor.hpp"
#include "seven/memory.hpp"
#include "seven/types.hpp"

#include "seven_jit/jit_executor.hpp"

namespace bench {

namespace {

constexpr std::uint64_t kBase = 0x1000;
constexpr std::uint64_t kDataBase = 0x2000;
constexpr std::size_t kDataSize = 0x100;

// add eax,[rbx+rcx*4+N] / add [rbx+rcx*4+N],eax chain -- SIB addressing (base+index*scale+disp),
// known-good bytes reused as-is per task spec.
const std::vector<std::uint8_t> kBytes = {
    0x03, 0x44, 0x8B, 0x00,  // add eax, [rbx+rcx*4+0]
    0x03, 0x44, 0x8B, 0x04,  // add eax, [rbx+rcx*4+4]
    0x03, 0x44, 0x8B, 0x08,  // add eax, [rbx+rcx*4+8]
    0x03, 0x44, 0x8B, 0x0C,  // add eax, [rbx+rcx*4+12]
    0x01, 0x44, 0x8B, 0x10,  // add [rbx+rcx*4+16], eax
    0x03, 0x44, 0x8B, 0x14,  // add eax, [rbx+rcx*4+20]
    0x03, 0x44, 0x8B, 0x18,  // add eax, [rbx+rcx*4+24]
    0x03, 0x44, 0x8B, 0x1C,  // add eax, [rbx+rcx*4+28]
    0x03, 0x44, 0x8B, 0x20,  // add eax, [rbx+rcx*4+32]
    0x01, 0x44, 0x8B, 0x24,  // add [rbx+rcx*4+36], eax
};
constexpr std::size_t kInstrsPerPass = 10;
constexpr std::uint64_t kIterations = 3'000'000;

seven::CpuState seed_state() {
  seven::CpuState state{};
  state.mode = seven::ExecutionMode::long64;
  state.rip = kBase;
  state.gpr[3] = kDataBase;  // rbx: SIB base
  state.gpr[1] = 2;          // rcx: SIB index -- offsets walk rbx + 2*4 + {0..36}
  return state;
}

void setup_memory(seven::Memory& memory) {
  memory.map(kBase, 0x1000);
  memory.map(kDataBase, 0x1000, seven::kMemoryPermissionReadWrite);
  const std::vector<std::uint8_t> zero_seed(kDataSize, 0);
  (void)memory.write(kBase, kBytes.data(), kBytes.size());
  (void)memory.write(kDataBase, zero_seed.data(), zero_seed.size());
}

}  // namespace

Result run_memory_sib_chain() {
  Result result;
  result.name = "memory_sib_chain";
  result.description =
      "Repeats a 10-instruction chain of 32-bit ALU ops addressing memory via SIB "
      "(base+index*scale+displacement) through rbx+rcx*4, comparing the JIT's cached compiled "
      "block against the plain interpreter stepping the same bytes.";

  seven::Memory jit_memory{};
  setup_memory(jit_memory);
  seven::CpuState jit_state = seed_state();
  seven_jit::JitExecutor jit_executor;

  std::uint64_t jit_retired = 0;
  bool jit_clean = true;
  Timer jit_timer;
  jit_timer.start();
  for (std::uint64_t i = 0; i < kIterations; ++i) {
    jit_state.rip = kBase;
    const auto pass = jit_executor.run(jit_state, jit_memory, kInstrsPerPass);
    jit_retired += pass.retired;
    if (pass.reason != seven::StopReason::execution_limit) jit_clean = false;
  }
  result.jit_ns = jit_timer.stop_ns();

  seven::Memory interp_memory{};
  setup_memory(interp_memory);
  seven::CpuState interp_state = seed_state();
  seven::Executor interpreter{};

  std::uint64_t interp_retired = 0;
  bool interp_clean = true;
  Timer interp_timer;
  interp_timer.start();
  for (std::uint64_t i = 0; i < kIterations; ++i) {
    interp_state.rip = kBase;
    const auto pass = interpreter.run(interp_state, interp_memory, kInstrsPerPass);
    interp_retired += pass.retired;
    if (pass.reason != seven::StopReason::execution_limit) interp_clean = false;
  }
  result.interp_ns = interp_timer.stop_ns();

  result.instructions = jit_retired;

  bool matched = jit_clean && interp_clean && jit_retired == interp_retired &&
                 jit_state.gpr[0] == interp_state.gpr[0] &&
                 (jit_state.rflags & seven::kAluStatusFlagsMask) ==
                     (interp_state.rflags & seven::kAluStatusFlagsMask);

  std::array<std::uint8_t, kDataSize> jit_data{};
  std::array<std::uint8_t, kDataSize> interp_data{};
  matched = matched && jit_memory.read(kDataBase, jit_data.data(), jit_data.size()) &&
            interp_memory.read(kDataBase, interp_data.data(), interp_data.size()) &&
            jit_data == interp_data;

  result.matched_interpreter = matched;
  return result;
}

}  // namespace bench
