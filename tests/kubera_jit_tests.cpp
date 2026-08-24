#include <cstdint>
#include <span>
#include <vector>

#include <gtest/gtest.h>
#include <iced_x86/decoder.hpp>

#include "seven/flag_liveness.hpp"
#include "seven/handler_helpers.hpp"
#include "seven_jit/block_compiler.hpp"

// Differential tests for Phase 2's BlockCompiler: the compiled native path and the interpreter
// must land on bit-identical CpuState for the same instructions and starting register values.
// Correctness here rests on seven's ALU status flag bits matching real x86-64 EFLAGS bit
// positions -- the compiler runs the actual native instruction and copies live flag bits straight
// out of hardware, so this is really checking that assumption plus the operand/width decoding,
// not re-deriving flag semantics independently.

namespace {

constexpr std::uint64_t kBase = 0x1000;
constexpr std::uint64_t kStackTop = 0x5000;

constexpr std::uint64_t kAluStatusFlagsMask =
    seven::kFlagCF | seven::kFlagPF | seven::kFlagAF | seven::kFlagZF | seven::kFlagSF | seven::kFlagOF;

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

// Runs compute_flag_liveness over `instrs` and returns parallel (pointer, dead_flags_mask) spans
// ready to hand to BlockCompiler::compile.
void liveness_for(const std::vector<iced_x86::Instruction>& instrs,
                   std::vector<const iced_x86::Instruction*>& instr_ptrs,
                   std::vector<std::uint64_t>& dead_masks) {
  std::vector<seven::FlagLivenessInstr> liveness_instrs;
  liveness_instrs.reserve(instrs.size());
  for (const auto& instr : instrs) liveness_instrs.push_back({&instr, 0});
  seven::compute_flag_liveness(liveness_instrs);

  instr_ptrs.clear();
  dead_masks.clear();
  for (const auto& li : liveness_instrs) {
    instr_ptrs.push_back(li.instr);
    dead_masks.push_back(li.dead_flags_mask);
  }
}

seven::CpuState seed_state() {
  seven::CpuState state{};
  state.mode = seven::ExecutionMode::long64;
  state.rip = kBase;
  state.gpr[4] = kStackTop;                    // rsp
  state.gpr[0] = 0x0000'0000'FFFF'FFF0ull;      // rax
  state.gpr[1] = 0x0000'0000'0000'0011ull;      // rcx
  state.gpr[2] = 0x0000'0000'8000'0001ull;      // rdx
  state.gpr[3] = 0x0000'0000'0000'0007ull;      // rbx
  state.gpr[6] = 0x0F0F'0F0F'0F0F'0F0Full;      // rsi
  state.gpr[7] = 0x1234'5678'9ABC'DEF0ull;      // rdi
  return state;
}

}  // namespace

TEST(KuberaJit, AluChainMatchesInterpreter) {
  const std::vector<std::uint8_t> bytes = {
      0x01, 0xC8,        // add eax, ecx
      0x29, 0xD3,        // sub ebx, edx
      0x21, 0xFE,        // and esi, edi
      0x09, 0xD8,        // or eax, ebx
      0x31, 0xD1,        // xor ecx, edx
      0x48, 0x01, 0xD8,  // add rax, rbx
      0x48, 0x29, 0xD1,  // sub rcx, rdx
      0x39, 0xD8,        // cmp eax, ebx
  };
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 8u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), instrs.size());

  seven::CpuState jit_state = seed_state();
  compiled->run(jit_state);

  seven::CpuState interp_state = seed_state();
  seven::Memory memory{};
  seven::Executor executor{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
  const auto result = executor.run(interp_state, memory, instrs.size());
  ASSERT_EQ(result.reason, seven::StopReason::execution_limit);

  for (std::size_t i = 0; i < 8; ++i) {
    EXPECT_EQ(jit_state.gpr[i], interp_state.gpr[i]) << "gpr[" << i << "]";
  }
  EXPECT_EQ(jit_state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask);
}

TEST(KuberaJit, ImmediateFormsMatchInterpreter) {
  // Covers every immediate-operand shape BlockCompiler classifies: RM32,imm8 (sign-extended);
  // RM32,imm32; RM64,imm8 (sign-extended -- and rcx,-1 exercises the negative case); RM64,imm32
  // (sign-extended to 64); and the no-ModRM accumulator forms (EAX,imm32 / RAX,imm32).
  const std::vector<std::uint8_t> bytes = {
      0x83, 0xC0, 0x05,                          // add eax, 5            (RM32_IMM8)
      0x81, 0xEB, 0x00, 0x00, 0x10, 0x00,        // sub ebx, 0x00100000   (RM32_IMM32)
      0x48, 0x83, 0xE1, 0xFF,                    // and rcx, -1           (RM64_IMM8)
      0x48, 0x81, 0xCA, 0x78, 0x56, 0x34, 0x12,  // or rdx, 0x12345678    (RM64_IMM32)
      0x81, 0xF0, 0xFF, 0x00, 0x00, 0x00,        // xor eax, 0xFF         (RM32_IMM32)
      0x48, 0x05, 0x44, 0x33, 0x22, 0x11,        // add rax, 0x11223344   (RAX_IMM32)
      0x3D, 0x64, 0x00, 0x00, 0x00,              // cmp eax, 0x64         (EAX_IMM32)
  };
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 7u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), instrs.size());

  // rcx has high bits set specifically so "and rcx, -1" can distinguish correct sign-extension
  // (a true no-op, all ones) from an accidental zero-extension of the 8-bit immediate (which
  // would mask rcx down to 0xFF and silently clear everything above it).
  seven::CpuState jit_state = seed_state();
  jit_state.gpr[1] = 0x1234'5678'9ABC'DE11ull;
  compiled->run(jit_state);

  seven::CpuState interp_state = seed_state();
  interp_state.gpr[1] = 0x1234'5678'9ABC'DE11ull;
  seven::Memory memory{};
  seven::Executor executor{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
  const auto result = executor.run(interp_state, memory, instrs.size());
  ASSERT_EQ(result.reason, seven::StopReason::execution_limit);

  for (std::size_t i = 0; i < 8; ++i) {
    EXPECT_EQ(jit_state.gpr[i], interp_state.gpr[i]) << "gpr[" << i << "]";
  }
  EXPECT_EQ(jit_state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask);
  EXPECT_EQ(jit_state.gpr[1], 0x1234'5678'9ABC'DE11ull);
}

TEST(KuberaJit, AdcSbbUseCarryInFromPriorInstruction) {
  // The whole point of ADC/SBB support: they read the carry flag as an input, not just write one.
  // native EFLAGS.CF is whatever the host last left it as, so BlockCompiler has to seed it from
  // the guest's CF before each ADC/SBB. "adc ecx, 0" / "sbb edx, 0" isolate that completely -- with
  // a zero operand, the ONLY thing that can change ecx/edx at all is the carry-in, so a missing or
  // wrong seed shows up as "value didn't change" rather than a subtly-off number.
  const std::vector<std::uint8_t> bytes = {
      0x83, 0xC0, 0x01,                    // add eax, 1     (0xFFFFFFFF + 1 -> eax=0, CF=1)
      0x83, 0xD1, 0x00,                    // adc ecx, 0     (ecx += 0 + CF(1) -- isolates ADC's carry-in)
      0x83, 0xEB, 0x01,                    // sub ebx, 1     (0 - 1 -> ebx=0xFFFFFFFF, CF=1)
      0x83, 0xDA, 0x00,                    // sbb edx, 0     (edx -= 0 + CF(1) -- isolates SBB's carry-in)
      0x48, 0x15, 0x64, 0x00, 0x00, 0x00,  // adc rax, 0x64  (64-bit width, accumulator imm32 form)
      0x48, 0x83, 0xD8, 0x05,              // sbb rax, 5     (64-bit width, group-1 imm8 form)
  };
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 6u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), instrs.size());

  auto seed = []() {
    seven::CpuState state{};
    state.mode = seven::ExecutionMode::long64;
    state.rip = kBase;
    state.gpr[0] = 0xFFFFFFFFull;  // eax/rax
    state.gpr[1] = 5ull;           // ecx
    state.gpr[2] = 10ull;          // edx
    state.gpr[3] = 0ull;           // ebx
    return state;
  };

  seven::CpuState jit_state = seed();
  compiled->run(jit_state);

  seven::CpuState interp_state = seed();
  seven::Memory memory{};
  seven::Executor executor{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
  const auto result = executor.run(interp_state, memory, instrs.size());
  ASSERT_EQ(result.reason, seven::StopReason::execution_limit);

  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(jit_state.gpr[i], interp_state.gpr[i]) << "gpr[" << i << "]";
  }
  EXPECT_EQ(jit_state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask);

  // Hand-verified, not just interpreter-relative: eax->0 after step 1 makes every later value
  // computable directly. ecx=5+0+1=6 (carry-in from step 1). ebx=0-1=0xFFFFFFFF (borrow).
  // edx=10-0-1=9 (carry-in from step 3). rax=0+0x64+0=100, then 100-5-0=95 (both 64-bit steps see
  // CF=0 carried in, since neither of the two isolating ops overflowed/borrowed at 32 bits).
  EXPECT_EQ(static_cast<std::uint32_t>(jit_state.gpr[1]), 6u);   // ecx
  EXPECT_EQ(static_cast<std::uint32_t>(jit_state.gpr[3]), 0xFFFFFFFFu);  // ebx
  EXPECT_EQ(static_cast<std::uint32_t>(jit_state.gpr[2]), 9u);   // edx
  EXPECT_EQ(jit_state.gpr[0], 95ull);                            // rax
}

TEST(KuberaJit, PartialPrefixStopsAtUnsupportedInstruction) {
  // add eax, ecx ; imul eax, ecx -- IMUL is unsupported in v1; the compiler must still compile
  // the supported prefix rather than fail outright.
  const std::vector<std::uint8_t> bytes = {0x01, 0xC8, 0x0F, 0xAF, 0xC1};
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 2u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), 1u);
}

TEST(KuberaJit, RejectsWhenFirstInstructionUnsupported) {
  // imul eax, ecx alone -- compile() must return nullopt when nothing at all is compilable.
  const std::vector<std::uint8_t> bytes = {0x0F, 0xAF, 0xC1};
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 1u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  EXPECT_FALSE(compiled.has_value());
}

TEST(KuberaJit, DeadFlagWriteIsElidedButLiveOneIsNotObservablyWrong) {
  // add eax, ecx ; add eax, ebx -- the first ADD's flag write is fully covered by the second
  // (both unconditional, all-flags writers), so compute_flag_liveness should mark it dead and
  // BlockCompiler should skip emitting its flag merge. Final rflags must still match the
  // interpreter's, proving the elision didn't change the observable result.
  const std::vector<std::uint8_t> bytes = {
      0x01, 0xC8,  // add eax, ecx
      0x01, 0xD8,  // add eax, ebx
  };
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 2u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);
  EXPECT_EQ(dead_masks[0] & kAluStatusFlagsMask, kAluStatusFlagsMask);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), 2u);

  seven::CpuState jit_state = seed_state();
  compiled->run(jit_state);

  seven::CpuState interp_state = seed_state();
  seven::Memory memory{};
  seven::Executor executor{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
  const auto result = executor.run(interp_state, memory, instrs.size());
  ASSERT_EQ(result.reason, seven::StopReason::execution_limit);

  EXPECT_EQ(jit_state.gpr[0], interp_state.gpr[0]);
  EXPECT_EQ(jit_state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask);
}
