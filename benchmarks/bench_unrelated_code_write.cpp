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
constexpr std::uint64_t kScratch = 0x3000;  // a second executable page the hot loop never runs from
constexpr std::size_t kPasses = 200'000;

const std::vector<std::uint8_t> kBytes = {
    0x01, 0xC8,        // add eax, ecx
    0x29, 0xD3,        // sub ebx, edx
    0x21, 0xFE,        // and esi, edi
    0x09, 0xD8,        // or eax, ebx
    0x31, 0xD1,        // xor ecx, edx
    0x48, 0x01, 0xD8,  // add rax, rbx
    0x48, 0x29, 0xD1,  // sub rcx, rdx
    0x39, 0xD8,        // cmp eax, ebx
};
constexpr std::size_t kInstrsPerPass = 8;

seven::CpuState seed_state() {
  seven::CpuState state{};
  state.mode = seven::ExecutionMode::long64;
  state.rip = kBase;
  state.gpr[0] = 0x0000'0000'FFFF'FFF0ull;  // rax
  state.gpr[1] = 0x0000'0000'0000'0011ull;  // rcx
  state.gpr[2] = 0x0000'0000'8000'0001ull;  // rdx
  state.gpr[3] = 0x0000'0000'0000'0007ull;  // rbx
  state.gpr[6] = 0x0F0F'0F0F'0F0F'0F0Full;  // rsi
  state.gpr[7] = 0x1234'5678'9ABC'DEF0ull;  // rdi
  return state;
}

bool setup(seven::Memory& memory) {
  memory.map(kBase, 0x1000, seven::kMemoryPermissionAll);
  memory.map(kScratch, 0x1000, seven::kMemoryPermissionAll);
  return memory.write(kBase, kBytes.data(), kBytes.size());
}

}  // namespace

Result run_unrelated_code_write() {
  Result result;
  result.name = "unrelated_code_write";
  result.description =
      "The same ALU chain as alu_register_chain, but with one byte written to a DIFFERENT "
      "executable page between passes -- the shape a guest uses to make every decode miss. Both "
      "engines key their caches per page, so neither should notice the write at all.";

  seven::Memory jit_memory{};
  bool ok = setup(jit_memory);

  seven::CpuState jit_state = seed_state();
  seven_jit::JitExecutor jit_executor;

  std::uint64_t jit_retired = 0;
  Timer jit_timer;
  jit_timer.start();
  for (std::size_t pass = 0; pass < kPasses; ++pass) {
    const auto stamp = static_cast<std::uint8_t>(pass);
    ok = ok && jit_memory.write(kScratch, &stamp, sizeof(stamp));
    jit_state.rip = kBase;
    const auto run_result = jit_executor.run(jit_state, jit_memory, kInstrsPerPass);
    jit_retired += run_result.retired;
    ok = ok && run_result.reason == seven::StopReason::execution_limit;
  }
  result.jit_ns = jit_timer.stop_ns();

  seven::Memory interp_memory{};
  ok = ok && setup(interp_memory);

  seven::CpuState interp_state = seed_state();
  seven::Executor executor{};

  std::uint64_t interp_retired = 0;
  Timer interp_timer;
  interp_timer.start();
  for (std::size_t pass = 0; pass < kPasses; ++pass) {
    const auto stamp = static_cast<std::uint8_t>(pass);
    ok = ok && interp_memory.write(kScratch, &stamp, sizeof(stamp));
    interp_state.rip = kBase;
    const auto run_result = executor.run(interp_state, interp_memory, kInstrsPerPass);
    interp_retired += run_result.retired;
    ok = ok && run_result.reason == seven::StopReason::execution_limit;
  }
  result.interp_ns = interp_timer.stop_ns();

  result.instructions = jit_retired;

  bool matched = ok && jit_retired == interp_retired;
  for (std::size_t i = 0; i < 8 && matched; ++i) {
    matched = matched && jit_state.gpr[i] == interp_state.gpr[i];
  }
  matched = matched && (jit_state.rflags & seven::kAluStatusFlagsMask) ==
                           (interp_state.rflags & seven::kAluStatusFlagsMask);
  result.matched_interpreter = matched;

  return result;
}

}  // namespace bench
