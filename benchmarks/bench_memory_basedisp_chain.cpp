#include "benchmarks.hpp"

#include <array>
#include <cstdint>
#include <vector>

#include "seven/executor.hpp"
#include "seven/memory.hpp"
#include "seven/types.hpp"
#include "seven_jit/jit_executor.hpp"

// Byte sequence and data seed copied verbatim from KuberaJit.MemoryOperandsMatchInterpreter
// (tests/kubera_jit_tests.cpp) -- base+disp8 addressing only, no SIB, no RIP-relative.

namespace bench {

namespace {

constexpr std::uint64_t kBase = 0x1000;
constexpr std::uint64_t kDataBase = 0x2000;
constexpr std::uint64_t kStackTop = 0x5000;
constexpr std::size_t kInstrPerPass = 6;
constexpr std::size_t kIterations = 6'000'000;

const std::vector<std::uint8_t> kCodeBytes = {
    0x03, 0x43, 0x08,        // add eax, [rbx+8]
    0x01, 0x43, 0x08,        // add [rbx+8], eax
    0x3B, 0x43, 0x08,        // cmp eax, [rbx+8]
    0x83, 0x43, 0x08, 0x05,  // add dword [rbx+8], 5
    0x48, 0x03, 0x43, 0x08,  // add rax, [rbx+8]
    0x48, 0x01, 0x43, 0x08,  // add [rbx+8], rax
};

const std::vector<std::uint8_t> kDataSeed = {
    0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
    0x64, 0x00, 0x00, 0x00, 0xAA, 0xBB, 0xCC, 0xDD,
};

seven::CpuState seed_state() {
  seven::CpuState state{};
  state.mode = seven::ExecutionMode::long64;
  state.rip = kBase;
  state.gpr[4] = kStackTop;                 // rsp
  state.gpr[0] = 0x0000'0000'FFFF'FFF0ull;  // rax
  state.gpr[1] = 0x0000'0000'0000'0011ull;  // rcx
  state.gpr[2] = 0x0000'0000'8000'0001ull;  // rdx
  state.gpr[3] = kDataBase;                 // rbx -- base for every [rbx+8] access below
  state.gpr[6] = 0x0F0F'0F0F'0F0F'0F0Full;  // rsi
  state.gpr[7] = 0x1234'5678'9ABC'DEF0ull;  // rdi
  return state;
}

// map()'s default permission mask includes execute, and Memory::write()'s fast path bumps the
// global code_epoch_ on any write to an executable-flagged page -- mapping the data page
// read|write only keeps repeated writes to it from thrashing the JIT's cache/interpreter's decode
// cache on every pass.
bool seed_memory(seven::Memory& memory) {
  memory.map(kBase, 0x1000);
  if (!memory.write(kBase, kCodeBytes.data(), kCodeBytes.size())) return false;
  memory.map(kDataBase, 0x1000, seven::kMemoryPermissionReadWrite);
  return memory.write(kDataBase, kDataSeed.data(), kDataSeed.size());
}

}  // namespace

Result run_memory_basedisp_chain() {
  Result out;
  out.name = "memory_basedisp_chain";
  out.description =
      "Times a 6-instruction chain of ALU ops against a base+disp8 memory operand ([rbx+8], no "
      "SIB or RIP-relative) against the plain interpreter, checking eax/rax, the ALU status "
      "flags, and the written-back data page bytes all match afterward.";

  seven_jit::JitExecutor jit_executor;
  seven::CpuState jit_state = seed_state();
  seven::Memory jit_memory{};
  if (!seed_memory(jit_memory)) return out;

  std::uint64_t jit_retired = 0;
  Timer jit_timer;
  jit_timer.start();
  for (std::size_t i = 0; i < kIterations; ++i) {
    jit_state.rip = kBase;
    const auto result = jit_executor.run(jit_state, jit_memory, kInstrPerPass);
    jit_retired += result.retired;
  }
  out.jit_ns = jit_timer.stop_ns();

  seven::Executor interpreter;
  seven::CpuState interp_state = seed_state();
  seven::Memory interp_memory{};
  if (!seed_memory(interp_memory)) return out;

  std::uint64_t interp_retired = 0;
  Timer interp_timer;
  interp_timer.start();
  for (std::size_t i = 0; i < kIterations; ++i) {
    interp_state.rip = kBase;
    const auto result = interpreter.run(interp_state, interp_memory, kInstrPerPass);
    interp_retired += result.retired;
  }
  out.interp_ns = interp_timer.stop_ns();

  out.instructions = jit_retired;

  bool matched = jit_retired == interp_retired;
  matched = matched && jit_state.gpr[0] == interp_state.gpr[0];
  matched = matched && (jit_state.rflags & seven::kAluStatusFlagsMask) ==
                            (interp_state.rflags & seven::kAluStatusFlagsMask);

  std::array<std::uint8_t, 16> jit_data{};
  std::array<std::uint8_t, 16> interp_data{};
  matched = matched && jit_memory.read(kDataBase, jit_data.data(), jit_data.size());
  matched = matched && interp_memory.read(kDataBase, interp_data.data(), interp_data.size());
  matched = matched && jit_data == interp_data;

  out.matched_interpreter = matched;
  return out;
}

}  // namespace bench
