#include "benchmarks.hpp"

#include <cstdint>
#include <span>
#include <vector>

#include <iced_x86/decoder.hpp>

#include "seven/executor.hpp"
#include "seven/memory.hpp"
#include "seven_jit/jit_executor.hpp"

namespace bench {

namespace {

constexpr std::uint64_t kBase = 0x1000;
constexpr std::size_t kIterations = 5'000'000;

std::vector<iced_x86::Instruction> decode_all(const std::vector<std::uint8_t>& bytes) {
  std::vector<iced_x86::Instruction> instrs;
  iced_x86::Decoder decoder(64, std::span<const std::uint8_t>(bytes.data(), bytes.size()), kBase,
                             iced_x86::DecoderOptions::NO_INVALID_CHECK);
  for (;;) {
    const auto decoded = decoder.decode();
    if (!decoded.has_value()) break;
    instrs.push_back(*decoded);
  }
  return instrs;
}

seven::CpuState seed_state() {
  seven::CpuState state{};
  state.mode = seven::ExecutionMode::long64;
  state.rip = kBase;
  return state;
}

}  // namespace

Result run_memory_rip_relative_chain() {
  // Six "add eax, [rip+disp]" reads (same opcode/ModRM as
  // KuberaJit.RipRelativeAddressingMatchesInterpreter's source instruction, just different disp32
  // literals) feeding one accumulator, then that test's write-back instruction verbatim. Straight
  // line, no branches -- timed with method (a): reset rip, run the whole chain, repeat.
  const std::vector<std::uint8_t> bytes = {
      0x03, 0x05, 0x00, 0x10, 0x00, 0x00,  // add eax, [rip+0x1000]
      0x03, 0x05, 0x10, 0x10, 0x00, 0x00,  // add eax, [rip+0x1010]
      0x03, 0x05, 0x20, 0x10, 0x00, 0x00,  // add eax, [rip+0x1020]
      0x03, 0x05, 0x30, 0x10, 0x00, 0x00,  // add eax, [rip+0x1030]
      0x03, 0x05, 0x40, 0x10, 0x00, 0x00,  // add eax, [rip+0x1040]
      0x03, 0x05, 0x50, 0x10, 0x00, 0x00,  // add eax, [rip+0x1050]
      0x01, 0x05, 0x00, 0x20, 0x00, 0x00,  // add [rip+0x2000], eax
  };
  const auto instrs = decode_all(bytes);
  const std::size_t instr_count = instrs.size();

  // Resolved from iced's decode, not hand-computed -- same reasoning as the differential test this
  // is derived from.
  std::vector<std::uint64_t> read_addrs;
  read_addrs.reserve(instr_count - 1);
  for (std::size_t i = 0; i + 1 < instr_count; ++i) {
    read_addrs.push_back(instrs[i].ip_rel_memory_address());
  }
  const std::uint64_t write_addr = instrs.back().ip_rel_memory_address();

  auto setup_memory = [&](seven::Memory& memory) {
    memory.map(kBase, 0x1000);
    static_cast<void>(memory.write(kBase, bytes.data(), bytes.size()));
    for (const auto addr : read_addrs) {
      memory.map(addr & ~0xFFFull, 0x1000, seven::kMemoryPermissionReadWrite);
    }
    memory.map(write_addr & ~0xFFFull, 0x1000, seven::kMemoryPermissionReadWrite);
    std::uint32_t value = 1;
    for (const auto addr : read_addrs) {
      static_cast<void>(memory.write(addr, &value, sizeof(value)));
      ++value;
    }
  };

  seven::CpuState jit_state = seed_state();
  seven::Memory jit_memory{};
  setup_memory(jit_memory);
  seven_jit::JitExecutor jit_executor;

  Timer jit_timer;
  jit_timer.start();
  std::uint64_t jit_retired = 0;
  for (std::size_t iter = 0; iter < kIterations; ++iter) {
    jit_state.rip = kBase;
    const auto step_result = jit_executor.run(jit_state, jit_memory, instr_count);
    jit_retired += step_result.retired;
  }
  const double jit_ns = jit_timer.stop_ns();

  seven::CpuState interp_state = seed_state();
  seven::Memory interp_memory{};
  setup_memory(interp_memory);
  seven::Executor executor{};

  Timer interp_timer;
  interp_timer.start();
  std::uint64_t interp_retired = 0;
  for (std::size_t iter = 0; iter < kIterations; ++iter) {
    interp_state.rip = kBase;
    const auto step_result = executor.run(interp_state, interp_memory, instr_count);
    interp_retired += step_result.retired;
  }
  const double interp_ns = interp_timer.stop_ns();

  std::uint32_t jit_written = 0;
  std::uint32_t interp_written = 0;
  const bool read_ok = jit_memory.read(write_addr, &jit_written, sizeof(jit_written)) &&
                        interp_memory.read(write_addr, &interp_written, sizeof(interp_written));

  Result result;
  result.name = "memory_rip_relative_chain";
  result.description =
      "Six accumulating RIP-relative memory reads (add eax, [rip+disp]) into eax followed by one "
      "RIP-relative write-back, run through the JIT's compiled block versus the plain interpreter "
      "on the same bytes.";
  result.instructions = jit_retired;
  result.jit_ns = jit_ns;
  result.interp_ns = interp_ns;
  result.matched_interpreter = read_ok && jit_retired == interp_retired &&
                                jit_state.gpr[0] == interp_state.gpr[0] && jit_written == interp_written;

  return result;
}

}  // namespace bench
