#include "benchmarks.hpp"

#include <cstdint>
#include <span>
#include <vector>

#include <iced_x86/decoder.hpp>

#include "seven/executor.hpp"
#include "seven/flag_liveness.hpp"
#include "seven/memory.hpp"
#include "seven/types.hpp"
#include "seven_jit/block_compiler.hpp"

// Proves the callout bridge's payoff: an 11-instruction chain that is mostly native ALU codegen
// with one IMUL in the middle that BlockCompiler can't generate code for directly, so it routes
// through Executor::dispatch_handler() instead, and compilation continues natively on both sides
// of it -- the whole span still ends up as ONE compiled block rather than splitting at the IMUL.

namespace bench {

namespace {

constexpr std::uint64_t kBase = 0x1000;
constexpr std::size_t kPasses = 3'000'000;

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
  state.gpr[4] = 0x0000'0000'0000'5000ull;  // rsp, unused by this register-only chain
  state.gpr[0] = 0x0000'0000'FFFF'FFF0ull;  // rax
  state.gpr[1] = 0x0000'0000'0000'0011ull;  // rcx
  state.gpr[2] = 0x0000'0000'8000'0001ull;  // rdx
  state.gpr[3] = 0x0000'0000'0000'0007ull;  // rbx
  state.gpr[6] = 0x0F0F'0F0F'0F0F'0F0Full;  // rsi
  state.gpr[7] = 0x1234'5678'9ABC'DEF0ull;  // rdi
  return state;
}

}  // namespace

Result run_callout_bridge_mix() {
  // 5 native ALU ops, then IMUL (callout), then 5 more native ALU ops -- every one of these
  // byte sequences is copied verbatim from already-differentially-tested spans in
  // kubera_jit_tests.cpp / kubera_jit_executor_tests.cpp, just reordered into this shape.
  const std::vector<std::uint8_t> bytes = {
      0x01, 0xC8,        // add eax, ecx
      0x29, 0xD3,        // sub ebx, edx
      0x21, 0xFE,        // and esi, edi
      0x09, 0xD8,        // or eax, ebx
      0x31, 0xD1,        // xor ecx, edx
      0x0F, 0xAF, 0xC1,  // imul eax, ecx  -- callout, not natively codegen'd
      0x48, 0x01, 0xD8,  // add rax, rbx
      0x48, 0x29, 0xD1,  // sub rcx, rdx
      0x29, 0xD8,        // sub eax, ebx
      0x01, 0xD8,        // add eax, ebx
      0x29, 0xC8,        // sub eax, ecx
  };

  const auto instrs = decode_all(bytes);

  std::vector<seven::FlagLivenessInstr> liveness_instrs;
  liveness_instrs.reserve(instrs.size());
  for (const auto& instr : instrs) liveness_instrs.push_back({&instr, 0});
  seven::compute_flag_liveness(liveness_instrs);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  instr_ptrs.reserve(instrs.size());
  dead_masks.reserve(instrs.size());
  for (const auto& li : liveness_instrs) {
    instr_ptrs.push_back(li.instr);
    dead_masks.push_back(li.dead_flags_mask);
  }

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);

  Result result;
  result.name = "callout_bridge_mix";
  result.description =
      "11-instruction ALU chain compiled as a single resident block with one IMUL routed through "
      "the callout bridge in the middle, timed against the interpreter running the same bytes.";

  if (!compiled.has_value() || compiled->instructions_compiled() != instrs.size()) {
    // classify_callout should always let this whole span compile as one block -- if it doesn't,
    // there is nothing meaningful left to time.
    result.matched_interpreter = false;
    return result;
  }

  seven::CpuState jit_state = seed_state();
  seven::Memory jit_memory{};

  Timer jit_timer;
  jit_timer.start();
  std::uint64_t jit_retired = 0;
  for (std::size_t pass = 0; pass < kPasses; ++pass) {
    jit_state.rip = kBase;
    const auto run_result = compiled->run(jit_state, jit_memory);
    jit_retired += run_result.instructions_completed;
  }
  const double jit_ns = jit_timer.stop_ns();

  seven::CpuState interp_state = seed_state();
  seven::Memory interp_memory{};
  interp_memory.map(kBase, 0x1000);
  if (!interp_memory.write(kBase, bytes.data(), bytes.size())) {
    result.matched_interpreter = false;
    return result;
  }
  seven::Executor interpreter;

  Timer interp_timer;
  interp_timer.start();
  std::uint64_t interp_retired = 0;
  for (std::size_t pass = 0; pass < kPasses; ++pass) {
    interp_state.rip = kBase;
    const auto run_result = interpreter.run(interp_state, interp_memory, instrs.size());
    interp_retired += run_result.retired;
  }
  const double interp_ns = interp_timer.stop_ns();

  result.instructions = jit_retired;
  result.jit_ns = jit_ns;
  result.interp_ns = interp_ns;
  result.matched_interpreter =
      jit_retired == interp_retired && jit_state.gpr[0] == interp_state.gpr[0] &&
      (jit_state.rflags & seven::kAluStatusFlagsMask) == (interp_state.rflags & seven::kAluStatusFlagsMask);
  return result;
}

}  // namespace bench
