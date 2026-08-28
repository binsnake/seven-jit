#include <array>
#include <cstdint>
#include <random>
#include <string>
#include <span>
#include <vector>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <gtest/gtest.h>
#include <iced_x86/decoder.hpp>

#include "seven/flag_liveness.hpp"
#include "seven/float80.hpp"
#include "seven/handler_helpers.hpp"
#include "seven_jit/block_compiler.hpp"
#include "seven_jit/jit_executor.hpp"

// After the project headers, and with the macro guards: windows.h defines min/max as macros, which
// collides with std::numeric_limits<seven::Float80>::min() in float80.hpp.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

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
  seven::Memory jit_memory{};
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, compiled->instructions_compiled());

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
  seven::Memory jit_memory{};
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, compiled->instructions_compiled());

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
  seven::Memory jit_memory{};
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, compiled->instructions_compiled());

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

TEST(KuberaJit, ShiftRotateChainMatchesInterpreter) {
  // SHL/SHR/SAR/ROL/ROR, both widths, both count-1 and count-imm8 forms. The imm8 forms are chosen
  // so ROL/ROR's masked count comes out to 3/4/9/2 -- specifically to exercise the "OF preserved,
  // not written" path documented on DescribedShift, since masked count == 1 (the register-by-1
  // forms above) is the only case where rotates write OF at all.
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
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 20u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), instrs.size());

  seven::CpuState jit_state = seed_state();
  seven::Memory jit_memory{};
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, compiled->instructions_compiled());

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

TEST(KuberaJit, ShiftMaskedCountZeroFallsBackToCalloutAndMatchesInterpreter) {
  // shl eax, 32 masks to a count of 0 for a 32-bit destination (mask is 0x1F, not width-1) --
  // architecturally the value and flags are unaffected, but the write-back still has to happen for
  // 32-bit zero-extension (see shift_rm's comment in shift.cpp). BlockCompiler's own shift codegen
  // doesn't special-case that no-op path and declines it, same as any other instruction it doesn't
  // know how to compile -- but it's register-only and can't fault, so the callout bridge picks it
  // up and routes it through the interpreter's own (already-correct) handler instead of dropping
  // it to the interpreter and stopping native compilation there.
  const std::vector<std::uint8_t> bytes = {
      0x01, 0xC8,        // add eax, ecx
      0xC1, 0xE0, 0x20,  // shl eax, 32  (32 & 31 == 0)
  };
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 2u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), instrs.size());

  seven::CpuState jit_state = seed_state();
  seven::Memory jit_memory{};
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, compiled->instructions_compiled());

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

TEST(KuberaJit, CalloutInstructionCompilesInlineBetweenNativeOnesAndMatchesInterpreter) {
  // add eax, ecx (native) ; imul eax, ecx (callout -- IMUL isn't natively compiled, but it's
  // register-only and can't fault) ; sub eax, ebx (native) -- the whole three-instruction span
  // compiles as ONE block, not a native prefix that stops at IMUL.
  const std::vector<std::uint8_t> bytes = {
      0x01, 0xC8,        // add eax, ecx
      0x0F, 0xAF, 0xC1,  // imul eax, ecx
      0x29, 0xD8,        // sub eax, ebx
  };
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 3u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), instrs.size());

  seven::CpuState jit_state = seed_state();
  seven::Memory jit_memory{};
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, compiled->instructions_compiled());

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

TEST(KuberaJit, RotateByMoreThanOnePreservesOtherFlags) {
  // rol edx, 3 -- masked count is 3, so per DescribedShift only CF is written; ZF/SF/PF/AF/OF must
  // pass through completely untouched, not zeroed and not recomputed. Seeding every ALU status flag
  // to 1 before the rotate and checking they're all still 1 afterward (aside from CF, which the
  // rotate does define) exercises writable_flags_mask directly, rather than relying on some other
  // instruction in a longer chain happening to leave the right value behind.
  const std::vector<std::uint8_t> bytes = {0xC1, 0xC2, 0x03};  // rol edx, 3
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 1u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), 1u);

  seven::CpuState jit_state = seed_state();
  jit_state.rflags |= kAluStatusFlagsMask;
  seven::Memory jit_memory{};
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, compiled->instructions_compiled());

  seven::CpuState interp_state = seed_state();
  interp_state.rflags |= kAluStatusFlagsMask;
  seven::Memory memory{};
  seven::Executor executor{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
  const auto result = executor.run(interp_state, memory, instrs.size());
  ASSERT_EQ(result.reason, seven::StopReason::execution_limit);

  EXPECT_EQ(jit_state.gpr[2], interp_state.gpr[2]) << "edx";
  EXPECT_EQ(jit_state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask);

  constexpr std::uint64_t kUntouched =
      seven::kFlagPF | seven::kFlagAF | seven::kFlagZF | seven::kFlagSF | seven::kFlagOF;
  EXPECT_EQ(jit_state.rflags & kUntouched, kUntouched)
      << "ROL by masked count > 1 must leave ZF/SF/PF/AF/OF untouched";
}

namespace {

// RCL/RCR count-1 and count-imm8 forms, both widths -- chained back to back so each instruction's
// CF input is whatever the previous one just produced, exercising the carry-seeded-from-guest-CF
// codegen path (see ShiftRotateOp::kRcl/kRcr in block_compiler.cpp) across a range of carry values,
// not just whatever the seed happens to start at.
const std::vector<std::uint8_t>& rcl_rcr_chain_bytes() {
  static const std::vector<std::uint8_t> bytes = {
      0xD1, 0xD0,              // rcl eax, 1
      0xD1, 0xDB,              // rcr ebx, 1
      0xC1, 0xD1, 0x05,        // rcl ecx, 5
      0xC1, 0xDA, 0x03,        // rcr edx, 3
      0x48, 0xD1, 0xD6,        // rcl rsi, 1
      0x48, 0xD1, 0xDF,        // rcr rdi, 1
      0x48, 0xC1, 0xD0, 0x07,  // rcl rax, 7
      0x48, 0xC1, 0xDB, 0x09,  // rcr rbx, 9
  };
  return bytes;
}

void run_rcl_rcr_chain_and_compare(bool seed_carry) {
  const auto& bytes = rcl_rcr_chain_bytes();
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
  if (seed_carry) jit_state.rflags |= seven::kFlagCF;
  seven::Memory jit_memory{};
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, compiled->instructions_compiled());

  seven::CpuState interp_state = seed_state();
  if (seed_carry) interp_state.rflags |= seven::kFlagCF;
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

}  // namespace

TEST(KuberaJit, RclRcrChainMatchesInterpreterWithCarryClear) {
  run_rcl_rcr_chain_and_compare(false);
}

TEST(KuberaJit, RclRcrChainMatchesInterpreterWithCarrySet) {
  run_rcl_rcr_chain_and_compare(true);
}

TEST(KuberaJit, RclPreservesOtherFlagsAndAlwaysWritesOf) {
  // rcl edx, 1 -- unlike ROL/ROR (OF only written when masked count == 1), RCL/RCR write OF
  // unconditionally whenever they reach codegen at all (see describe_shift's kRcl/kRcr case).
  // Seeding every ALU status flag to 1 first and checking ZF/SF/PF/AF are still 1 afterward
  // (rotates never touch them) isolates that CF and OF are the only two flags this instruction
  // actually redefines.
  const std::vector<std::uint8_t> bytes = {0xD1, 0xD2};  // rcl edx, 1
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 1u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), 1u);

  seven::CpuState jit_state = seed_state();
  jit_state.rflags |= kAluStatusFlagsMask;
  seven::Memory jit_memory{};
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, compiled->instructions_compiled());

  seven::CpuState interp_state = seed_state();
  interp_state.rflags |= kAluStatusFlagsMask;
  seven::Memory memory{};
  seven::Executor executor{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
  const auto result = executor.run(interp_state, memory, instrs.size());
  ASSERT_EQ(result.reason, seven::StopReason::execution_limit);

  EXPECT_EQ(jit_state.gpr[2], interp_state.gpr[2]) << "edx";
  EXPECT_EQ(jit_state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask);

  constexpr std::uint64_t kUntouched = seven::kFlagPF | seven::kFlagAF | seven::kFlagZF | seven::kFlagSF;
  EXPECT_EQ(jit_state.rflags & kUntouched, kUntouched) << "RCL must leave ZF/SF/PF/AF untouched";
}

TEST(KuberaJit, MemoryOperandsMatchInterpreter) {
  // Covers all four memory-operand shapes BlockCompiler now describes: memory source (add
  // eax,[rbx+8]), memory destination with a register source (add [rbx+8],eax), memory source with
  // no write-back (cmp eax,[rbx+8]), and memory destination with an immediate source
  // (add dword [rbx+8],5) -- then the same register-vs-memory pair again at 64-bit width. rbx holds
  // the base address throughout; base+disp8 addressing only (no SIB, no RIP-relative -- out of
  // scope).
  constexpr std::uint64_t kDataBase = 0x2000;
  const std::vector<std::uint8_t> bytes = {
      0x03, 0x43, 0x08,        // add eax, [rbx+8]
      0x01, 0x43, 0x08,        // add [rbx+8], eax
      0x3B, 0x43, 0x08,        // cmp eax, [rbx+8]
      0x83, 0x43, 0x08, 0x05,  // add dword [rbx+8], 5
      0x48, 0x03, 0x43, 0x08,  // add rax, [rbx+8]
      0x48, 0x01, 0x43, 0x08,  // add [rbx+8], rax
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

  const std::vector<std::uint8_t> data_seed = {
      0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,  // bytes 0-7, adjacent to the +8 accesses below
      0x64, 0x00, 0x00, 0x00, 0xAA, 0xBB, 0xCC, 0xDD,  // bytes 8-15: dword@+8 == 100, rest a filler pattern
  };

  seven::CpuState jit_state = seed_state();
  jit_state.gpr[3] = kDataBase;  // rbx
  seven::Memory jit_memory{};
  // read|write, not map()'s default (which includes execute) -- this is a data page, and
  // Memory::write()'s fast path bumps the global code_epoch_ on any write to an
  // executable-flagged page, which would needlessly thrash the interpreter's decode cache below.
  jit_memory.map(kDataBase, 0x1000, seven::kMemoryPermissionReadWrite);
  ASSERT_TRUE(jit_memory.write(kDataBase, data_seed.data(), data_seed.size()));
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, compiled->instructions_compiled());

  seven::CpuState interp_state = seed_state();
  interp_state.gpr[3] = kDataBase;  // rbx
  seven::Memory memory{};
  seven::Executor executor{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
  memory.map(kDataBase, 0x1000, seven::kMemoryPermissionReadWrite);
  ASSERT_TRUE(memory.write(kDataBase, data_seed.data(), data_seed.size()));
  const auto result = executor.run(interp_state, memory, instrs.size());
  ASSERT_EQ(result.reason, seven::StopReason::execution_limit);

  EXPECT_EQ(jit_state.gpr[0], interp_state.gpr[0]) << "eax/rax";
  EXPECT_EQ(jit_state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask);

  std::array<std::uint8_t, 16> jit_data{};
  std::array<std::uint8_t, 16> interp_data{};
  ASSERT_TRUE(jit_memory.read(kDataBase, jit_data.data(), jit_data.size()));
  ASSERT_TRUE(memory.read(kDataBase, interp_data.data(), interp_data.size()));
  EXPECT_EQ(jit_data, interp_data) << "memory write-back must match the interpreter byte for byte";
}

TEST(KuberaJit, MemoryFastPathTlbEngagesOnRepeatedAccessToSameAddress) {
  // add eax, [rbx+8], run the SAME compiled block against the SAME Memory instance repeatedly --
  // the first run is necessarily a miss (nothing cached yet), but every run after that should hit
  // Memory::jit_tlb directly instead of calling seven_jit_mem_read at all. jit_fast_path_hits is
  // the only way to tell "hit the fast path" apart from "took the slow path and got the same
  // answer anyway" -- see emit_mem_call's doc comment in block_compiler.cpp.
  const std::vector<std::uint8_t> bytes = {0x03, 0x43, 0x08};  // add eax, [rbx+8]
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 1u);
  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());

  constexpr std::uint64_t kDataBase = 0x2000;
  seven::Memory memory{};
  memory.map(kDataBase, 0x1000, seven::kMemoryPermissionReadWrite);
  ASSERT_TRUE(memory.write(kDataBase + 8, std::uint32_t{100}));

  seven::CpuState state = seed_state();
  state.gpr[3] = kDataBase;  // rbx
  state.gpr[0] = 0;          // eax -- accumulate from a known baseline

  constexpr int kRuns = 20;
  for (int i = 0; i < kRuns; ++i) {
    ASSERT_EQ(compiled->run(state, memory).instructions_completed, 1u);
  }

  EXPECT_EQ(static_cast<std::uint32_t>(state.gpr[0]), 100u * kRuns);
  EXPECT_EQ(memory.jit_fast_path_hits, static_cast<std::uint64_t>(kRuns - 1))
      << "the first run populates the slot (a miss); every run after that should hit it directly";
}

TEST(KuberaJit, MemoryFastPathTlbDeclinesPageStraddlingAccessAndStaysCorrect) {
  // add rax, [rbx+0xFFC] with rbx pointing 4 bytes from the end of a page -- an 8-byte access here
  // covers offsets 0xFFC..0x1003, genuinely spanning into the NEXT page (0xFFC + 8 == 0x1004 >
  // 0x1000; note 0xFF8 would NOT straddle -- 0xFF8 + 8 == 0x1000 exactly, still fully the last 8
  // bytes of THIS page, which is why this test deliberately doesn't use that boundary value). The
  // fast path's single-page check must decline this on every run (never populate or hit a slot for
  // it), always falling through to the ordinary trampoline/Memory::read path, which already knows
  // how to walk a multi-page access.
  const std::vector<std::uint8_t> bytes = {0x48, 0x03, 0x83, 0xFC, 0x0F, 0x00, 0x00};  // add rax, [rbx+0xFFC]
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 1u);
  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());

  constexpr std::uint64_t kDataBase = 0x2000;
  seven::Memory memory{};
  memory.map(kDataBase, 0x2000, seven::kMemoryPermissionReadWrite);  // two adjacent pages
  const std::uint64_t straddling_addr = kDataBase + 0xFFC;
  const std::uint64_t seed_value = 0x1122334455667788ull;
  ASSERT_TRUE(memory.write(straddling_addr, seed_value));

  seven::CpuState state = seed_state();
  state.gpr[3] = kDataBase;  // rbx
  state.gpr[0] = 0;          // rax

  constexpr int kRuns = 10;
  for (int i = 0; i < kRuns; ++i) {
    ASSERT_EQ(compiled->run(state, memory).instructions_completed, 1u);
  }

  EXPECT_EQ(state.gpr[0], seed_value * kRuns);
  EXPECT_EQ(memory.jit_fast_path_hits, 0u) << "a page-straddling access must never hit the fast path";
}

TEST(KuberaJit, MemoryFastPathTlbStaysBlockedWhileAccessHookRegisteredThenResumes) {
  // The fast path is a BlockCompiler-level shortcut, entirely below JitExecutor's own
  // jit_bypass_eligible() gate (which never even reaches compiled code at all once any access hook
  // is registered) -- CompiledBlock::run() can be, and in this file routinely is, called directly
  // without going through JitExecutor. So emit_mem_call's own jit_fast_path_blocked check is the
  // ONLY thing standing between a compiled memory access and silently bypassing a hook Memory
  // itself has no other way to know matters here -- the load-bearing safety property for this
  // feature, the same role HintedSuccessorStillDetectsSelfModifyingWriteBeforeReuse plays for
  // block chaining.
  const std::vector<std::uint8_t> bytes = {0x03, 0x43, 0x08};  // add eax, [rbx+8]
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 1u);
  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());

  constexpr std::uint64_t kDataBase = 0x2000;
  seven::Memory memory{};
  memory.map(kDataBase, 0x1000, seven::kMemoryPermissionReadWrite);
  ASSERT_TRUE(memory.write(kDataBase + 8, std::uint32_t{100}));

  seven::CpuState state = seed_state();
  state.gpr[3] = kDataBase;  // rbx

  // Warm up hook-free first -- establishes the fast path DOES engage under ordinary conditions,
  // so the assertions below actually mean something.
  for (int i = 0; i < 5; ++i) {
    ASSERT_EQ(compiled->run(state, memory).instructions_completed, 1u);
  }
  const auto hits_before_hook = memory.jit_fast_path_hits;
  EXPECT_GT(hits_before_hook, 0u);

  int hook_calls = 0;
  const auto hook_id = memory.add_access_hook([&](const seven::MemoryAccessEvent&) {
    ++hook_calls;
    return true;
  });

  constexpr int kHookedRuns = 5;
  for (int i = 0; i < kHookedRuns; ++i) {
    ASSERT_EQ(compiled->run(state, memory).instructions_completed, 1u);
  }
  EXPECT_EQ(hook_calls, kHookedRuns) << "the hook must fire on every access while it's registered";
  EXPECT_EQ(memory.jit_fast_path_hits, hits_before_hook)
      << "jit_fast_path_blocked must have gated the fast path off entirely while the hook was active";

  ASSERT_TRUE(memory.remove_access_hook(hook_id));
  for (int i = 0; i < 5; ++i) {
    ASSERT_EQ(compiled->run(state, memory).instructions_completed, 1u);
  }
  EXPECT_GT(memory.jit_fast_path_hits, hits_before_hook) << "removing the hook should let the fast path resume";
}

TEST(KuberaJit, MidBlockMemoryFaultPreservesEarlierEffectsAndReportsFaultingAddress) {
  // add eax, ecx ; add eax, [rbx+0x7F] -- rbx points at an address that's never mapped, so the
  // second instruction faults. The point: the FIRST instruction's flag write must already be
  // committed when the block stops (compute_flag_liveness's can_fault() classifier is what keeps
  // it live instead of eliding it as "covered" by the second instruction -- see the dead_masks
  // assertion below), and run() must report exactly 1 instruction completed plus the faulting
  // guest address, not silently succeed or corrupt state.
  const std::vector<std::uint8_t> bytes = {
      0x01, 0xC8,        // add eax, ecx
      0x03, 0x43, 0x7F,  // add eax, [rbx+0x7F]
  };
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 2u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);
  // The fault-capable second instruction must keep the first instruction's flag write live --
  // compute_flag_liveness's can_fault() classifier is what BlockCompiler relies on for soundness
  // here (see block_compiler.hpp's doc comment), not anything BlockCompiler itself does.
  EXPECT_NE(dead_masks[0] & kAluStatusFlagsMask, kAluStatusFlagsMask)
      << "a fault-capable instruction must not let an earlier flag write be elided";

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), 2u);

  constexpr std::uint64_t kUnmappedRbx = 0x9000;
  constexpr std::uint64_t kFaultAddress = kUnmappedRbx + 0x7F;

  seven::CpuState jit_state = seed_state();
  jit_state.gpr[3] = kUnmappedRbx;  // rbx
  seven::Memory jit_memory{};
  const auto jit_result = compiled->run(jit_state, jit_memory);
  ASSERT_EQ(jit_result.instructions_completed, 1u);
  ASSERT_TRUE(jit_result.fault_address.has_value());
  EXPECT_EQ(*jit_result.fault_address, kFaultAddress);

  // Run just the first instruction through the interpreter for a direct comparison -- the second
  // never gets far enough to affect state either way (it's checked separately below).
  seven::CpuState interp_state = seed_state();
  interp_state.gpr[3] = kUnmappedRbx;
  seven::Memory memory{};
  seven::Executor executor{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
  const auto step_result = executor.step(interp_state, memory);
  ASSERT_EQ(step_result.reason, seven::StopReason::none);

  EXPECT_EQ(jit_state.gpr[0], interp_state.gpr[0]) << "eax";
  EXPECT_EQ(jit_state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask);
}

TEST(KuberaJit, PartialPrefixStopsAtUnsupportedInstruction) {
  // add eax, ecx ; movq mm0, mm1 -- legacy MMX registers are out of scope for both native codegen
  // and the callout bridge (see touches_mmx_register -- unlike XMM/YMM/ZMM, simd_profile_allows()
  // doesn't gate MMX at all, so it stays excluded unconditionally regardless of SIMD profile), so
  // the compiler must still compile the supported prefix rather than fail outright.
  const std::vector<std::uint8_t> bytes = {0x01, 0xC8, 0x0F, 0x6F, 0xC1};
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
  // movq mm0, mm1 alone -- compile() must return nullopt when nothing at all is compilable.
  const std::vector<std::uint8_t> bytes = {0x0F, 0x6F, 0xC1};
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
  seven::Memory jit_memory{};
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, compiled->instructions_compiled());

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

TEST(KuberaJit, AllSixteenJccConditionsMatchInterpreter) {
  // Every Jcc rel8 form encodes as 0x70+cc, disp8 (a well-known, regular x86 encoding) -- looping
  // over the opcode byte directly, rather than hand-assembling all 16 mnemonics, gets full
  // coverage without needing 16 separately-verified byte sequences. For each condition, tries a
  // handful of rflags patterns chosen to exercise both taken and not-taken outcomes, including
  // SF!=OF and SF==OF for the signed conditions (L/GE/LE/G) specifically -- the pure "any flag
  // present" patterns alone would never distinguish those two states. Every case is checked
  // against the interpreter's own handle_code_Jxx_* behavior, not a hand-derived truth table --
  // this is really testing the popfq-then-native-Jcc mapping in classify_branch, not the x86
  // condition semantics themselves.
  const std::vector<std::uint64_t> flag_patterns = {
      0,
      kAluStatusFlagsMask,
      seven::kFlagZF,
      seven::kFlagCF,
      seven::kFlagSF,
      seven::kFlagOF,
      seven::kFlagSF | seven::kFlagOF,
      seven::kFlagPF,
  };

  for (unsigned opcode = 0x70; opcode <= 0x7F; ++opcode) {
    for (const auto flags : flag_patterns) {
      const std::vector<std::uint8_t> bytes = {static_cast<std::uint8_t>(opcode), 0x10};
      const auto instrs = decode_all(bytes);
      ASSERT_EQ(instrs.size(), 1u) << "opcode 0x" << std::hex << opcode;

      std::vector<const iced_x86::Instruction*> instr_ptrs;
      std::vector<std::uint64_t> dead_masks;
      liveness_for(instrs, instr_ptrs, dead_masks);

      seven_jit::BlockCompiler compiler;
      const auto compiled = compiler.compile(instr_ptrs, dead_masks);
      ASSERT_TRUE(compiled.has_value()) << "opcode 0x" << std::hex << opcode;
      EXPECT_TRUE(compiled->ends_in_branch());

      seven::CpuState jit_state = seed_state();
      jit_state.rflags = (jit_state.rflags & ~kAluStatusFlagsMask) | flags;
      seven::Memory jit_memory{};
      const auto jit_result = compiled->run(jit_state, jit_memory);
      EXPECT_EQ(jit_result.instructions_completed, 1u);

      seven::CpuState interp_state = seed_state();
      interp_state.rflags = (interp_state.rflags & ~kAluStatusFlagsMask) | flags;
      seven::Memory memory{};
      seven::Executor executor{};
      memory.map(kBase, 0x1000);
      ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
      const auto step_result = executor.step(interp_state, memory);
      ASSERT_EQ(step_result.reason, seven::StopReason::none);

      EXPECT_EQ(jit_state.rip, interp_state.rip) << "opcode 0x" << std::hex << opcode << " flags 0x" << flags;
      EXPECT_EQ(jit_state.rflags, interp_state.rflags) << "Jcc must never write flags";
    }
  }
}

TEST(KuberaJit, LoopFamilyDecrementsAndBranchesMatchInterpreter) {
  // LOOP/LOOPE/LOOPNE (opcodes 0xE2/0xE1/0xE0), ECX (0x67 address-size-override prefix) and RCX
  // (default in 64-bit mode) forms, across several starting counter values and rflags ZF states --
  // every case checked against the interpreter's own handle_code_LOOP*_* behavior (loop.cpp), not a
  // hand-derived truth table. LOOPE/LOOPNE's ZF check reads whatever an earlier instruction set,
  // completely unrelated to the decrement's own result -- the flag_patterns loop exercises both.
  struct Variant {
    std::uint8_t opcode;
    const char* name;
  };
  const std::vector<Variant> variants = {
      {0xE2, "LOOP"},
      {0xE1, "LOOPE"},
      {0xE0, "LOOPNE"},
  };
  const std::vector<std::uint64_t> counters = {0, 1, 2, 5};
  const std::vector<std::uint64_t> flag_patterns = {0, seven::kFlagZF};

  for (const auto& variant : variants) {
    for (const bool use_ecx : {false, true}) {
      std::vector<std::uint8_t> bytes;
      if (use_ecx) bytes.push_back(0x67);
      bytes.push_back(variant.opcode);
      bytes.push_back(0x10);

      const auto instrs = decode_all(bytes);
      ASSERT_EQ(instrs.size(), 1u) << variant.name << (use_ecx ? " ecx" : " rcx");

      std::vector<const iced_x86::Instruction*> instr_ptrs;
      std::vector<std::uint64_t> dead_masks;
      liveness_for(instrs, instr_ptrs, dead_masks);

      seven_jit::BlockCompiler compiler;
      const auto compiled = compiler.compile(instr_ptrs, dead_masks);
      ASSERT_TRUE(compiled.has_value()) << variant.name << (use_ecx ? " ecx" : " rcx");
      EXPECT_TRUE(compiled->ends_in_branch());

      for (const auto counter : counters) {
        for (const auto flags : flag_patterns) {
          seven::CpuState jit_state = seed_state();
          jit_state.gpr[1] = counter;  // ecx/rcx
          jit_state.rflags = (jit_state.rflags & ~kAluStatusFlagsMask) | flags;
          seven::Memory jit_memory{};
          const auto jit_result = compiled->run(jit_state, jit_memory);
          EXPECT_EQ(jit_result.instructions_completed, 1u);

          seven::CpuState interp_state = seed_state();
          interp_state.gpr[1] = counter;
          interp_state.rflags = (interp_state.rflags & ~kAluStatusFlagsMask) | flags;
          seven::Memory memory{};
          seven::Executor executor{};
          memory.map(kBase, 0x1000);
          ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
          const auto step_result = executor.step(interp_state, memory);
          ASSERT_EQ(step_result.reason, seven::StopReason::none);

          EXPECT_EQ(jit_state.gpr[1], interp_state.gpr[1])
              << variant.name << (use_ecx ? " ecx" : " rcx") << " counter=" << counter << " flags=" << flags;
          EXPECT_EQ(jit_state.rip, interp_state.rip)
              << variant.name << (use_ecx ? " ecx" : " rcx") << " counter=" << counter << " flags=" << flags;
          EXPECT_EQ(jit_state.rflags, interp_state.rflags) << "LOOP family must never write flags";
        }
      }
    }
  }
}

TEST(KuberaJit, JecxzJrcxzBranchesWhenCounterIsZeroMatchesInterpreter) {
  // JECXZ/JRCXZ (opcode 0xE3, ECX via 0x67 prefix, RCX default) -- no decrement, branches iff the
  // counter is ALREADY zero, the opposite polarity from LOOP. 0x100000000 specifically checks that
  // the ECX form only looks at the low 32 bits (ECX==0 even though RCX != 0, so jecxz must still
  // take the branch there, while jrcxz on the same value must not).
  const std::vector<std::uint64_t> counters = {0, 1, 2, 0xFFFFFFFFull, 0x100000000ull};

  for (const bool use_ecx : {false, true}) {
    std::vector<std::uint8_t> bytes;
    if (use_ecx) bytes.push_back(0x67);
    bytes.push_back(0xE3);
    bytes.push_back(0x10);

    const auto instrs = decode_all(bytes);
    ASSERT_EQ(instrs.size(), 1u) << (use_ecx ? "jecxz" : "jrcxz");

    std::vector<const iced_x86::Instruction*> instr_ptrs;
    std::vector<std::uint64_t> dead_masks;
    liveness_for(instrs, instr_ptrs, dead_masks);

    seven_jit::BlockCompiler compiler;
    const auto compiled = compiler.compile(instr_ptrs, dead_masks);
    ASSERT_TRUE(compiled.has_value()) << (use_ecx ? "jecxz" : "jrcxz");
    EXPECT_TRUE(compiled->ends_in_branch());

    for (const auto counter : counters) {
      seven::CpuState jit_state = seed_state();
      jit_state.gpr[1] = counter;
      seven::Memory jit_memory{};
      const auto jit_result = compiled->run(jit_state, jit_memory);
      EXPECT_EQ(jit_result.instructions_completed, 1u);

      seven::CpuState interp_state = seed_state();
      interp_state.gpr[1] = counter;
      seven::Memory memory{};
      seven::Executor executor{};
      memory.map(kBase, 0x1000);
      ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
      const auto step_result = executor.step(interp_state, memory);
      ASSERT_EQ(step_result.reason, seven::StopReason::none);

      EXPECT_EQ(jit_state.gpr[1], interp_state.gpr[1]) << (use_ecx ? "jecxz" : "jrcxz") << " counter=" << counter;
      EXPECT_EQ(jit_state.rip, interp_state.rip) << (use_ecx ? "jecxz" : "jrcxz") << " counter=" << counter;
      EXPECT_EQ(jit_state.rflags, interp_state.rflags) << "JECXZ/JRCXZ must never write flags";
    }
  }
}

TEST(KuberaJit, JmpForwardSetsRipDirectlyAndMatchesInterpreter) {
  const std::vector<std::uint8_t> bytes = {
      0x01, 0xC8,  // add eax, ecx
      0xEB, 0x05,  // jmp +5
  };
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 2u);
  const std::uint64_t expected_target = instrs[1].near_branch64();

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), 2u);
  EXPECT_TRUE(compiled->ends_in_branch());

  seven::CpuState jit_state = seed_state();
  seven::Memory jit_memory{};
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, 2u);
  EXPECT_EQ(jit_state.rip, expected_target);

  seven::CpuState interp_state = seed_state();
  seven::Memory memory{};
  seven::Executor executor{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
  const auto result = executor.run(interp_state, memory, instrs.size());
  ASSERT_EQ(result.reason, seven::StopReason::execution_limit);

  EXPECT_EQ(jit_state.gpr[0], interp_state.gpr[0]);
  EXPECT_EQ(jit_state.rip, interp_state.rip);
}

TEST(KuberaJit, CallPushesReturnAddressAndSetsRip) {
  // call rel32=0 -- targets the very next byte after itself, so the pushed return address and the
  // jump target are the same value. Sidesteps hand-computing rel32 displacement arithmetic; the
  // test still asserts near_branch64()/next_ip() actually agree rather than assuming it.
  const std::vector<std::uint8_t> bytes = {0xE8, 0x00, 0x00, 0x00, 0x00};
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 1u);
  const std::uint64_t expected_target = instrs[0].near_branch64();
  const std::uint64_t expected_return = instrs[0].next_ip();
  ASSERT_EQ(expected_target, expected_return);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), 1u);
  EXPECT_TRUE(compiled->ends_in_branch());

  constexpr std::uint64_t kStack = 0x4000;
  seven::CpuState jit_state = seed_state();
  jit_state.gpr[4] = kStack;  // rsp
  seven::Memory jit_memory{};
  jit_memory.map(kStack - 0x1000, 0x2000);
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, 1u);
  EXPECT_EQ(jit_state.rip, expected_target);
  EXPECT_EQ(jit_state.gpr[4], kStack - 8);

  std::uint64_t jit_pushed = 0;
  ASSERT_TRUE(jit_memory.read(kStack - 8, &jit_pushed, sizeof(jit_pushed)));
  EXPECT_EQ(jit_pushed, expected_return);

  seven::CpuState interp_state = seed_state();
  interp_state.gpr[4] = kStack;
  seven::Memory memory{};
  seven::Executor executor{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
  memory.map(kStack - 0x1000, 0x2000);
  const auto step_result = executor.step(interp_state, memory);
  ASSERT_EQ(step_result.reason, seven::StopReason::none);

  EXPECT_EQ(jit_state.rip, interp_state.rip);
  EXPECT_EQ(jit_state.gpr[4], interp_state.gpr[4]);
  std::uint64_t interp_pushed = 0;
  ASSERT_TRUE(memory.read(kStack - 8, &interp_pushed, sizeof(interp_pushed)));
  EXPECT_EQ(jit_pushed, interp_pushed);
}

TEST(KuberaJit, RetPopsReturnAddressAndSetsRip) {
  const std::vector<std::uint8_t> bytes = {0xC3};  // ret
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 1u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), 1u);
  EXPECT_TRUE(compiled->ends_in_branch());

  constexpr std::uint64_t kStack = 0x4000;
  constexpr std::uint64_t kReturnAddress = 0x7FF6'1234'5678ull;
  seven::CpuState jit_state = seed_state();
  jit_state.gpr[4] = kStack;
  seven::Memory jit_memory{};
  jit_memory.map(kStack - 0x1000, 0x2000);
  ASSERT_TRUE(jit_memory.write(kStack, &kReturnAddress, sizeof(kReturnAddress)));
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, 1u);
  EXPECT_EQ(jit_state.rip, kReturnAddress);
  EXPECT_EQ(jit_state.gpr[4], kStack + 8);

  seven::CpuState interp_state = seed_state();
  interp_state.gpr[4] = kStack;
  seven::Memory memory{};
  seven::Executor executor{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
  memory.map(kStack - 0x1000, 0x2000);
  ASSERT_TRUE(memory.write(kStack, &kReturnAddress, sizeof(kReturnAddress)));
  const auto step_result = executor.step(interp_state, memory);
  ASSERT_EQ(step_result.reason, seven::StopReason::none);

  EXPECT_EQ(jit_state.rip, interp_state.rip);
  EXPECT_EQ(jit_state.gpr[4], interp_state.gpr[4]);
}

TEST(KuberaJit, CallFaultsOnUnmappedStackAndReportsAddress) {
  // push_width decrements rsp BEFORE attempting the write, so the faulting address is rsp-8, not
  // rsp itself -- matches the interpreter's own push_width ordering exactly.
  const std::vector<std::uint8_t> bytes = {0xE8, 0x00, 0x00, 0x00, 0x00};
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 1u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());

  constexpr std::uint64_t kUnmappedStack = 0x9000;
  seven::CpuState jit_state = seed_state();
  jit_state.gpr[4] = kUnmappedStack;
  seven::Memory jit_memory{};  // nothing mapped
  const auto jit_result = compiled->run(jit_state, jit_memory);
  ASSERT_EQ(jit_result.instructions_completed, 0u);
  ASSERT_TRUE(jit_result.fault_address.has_value());
  EXPECT_EQ(*jit_result.fault_address, kUnmappedStack - 8);
}

TEST(KuberaJit, RetFaultsOnUnmappedStackAndReportsAddress) {
  const std::vector<std::uint8_t> bytes = {0xC3};  // ret
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 1u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());

  constexpr std::uint64_t kUnmappedStack = 0x9000;
  seven::CpuState jit_state = seed_state();
  jit_state.gpr[4] = kUnmappedStack;
  seven::Memory jit_memory{};  // nothing mapped
  const auto jit_result = compiled->run(jit_state, jit_memory);
  ASSERT_EQ(jit_result.instructions_completed, 0u);
  ASSERT_TRUE(jit_result.fault_address.has_value());
  EXPECT_EQ(*jit_result.fault_address, kUnmappedStack);
}

TEST(KuberaJit, SibAddressingMatchesInterpreter) {
  // add eax, [rbx+rcx*4+0x10] (memory source) then add [rbx+rcx*4+0x10], eax (memory destination)
  // -- the two DescribedInstr shapes that route through load_address's kBaseIndexDisp case.
  constexpr std::uint64_t kDataBase = 0x2000;
  const std::vector<std::uint8_t> bytes = {
      0x03, 0x44, 0x8B, 0x10,  // add eax, [rbx+rcx*4+0x10]
      0x01, 0x44, 0x8B, 0x10,  // add [rbx+rcx*4+0x10], eax
  };
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 2u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), instrs.size());

  const std::vector<std::uint8_t> data_seed = {
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x64, 0x00, 0x00, 0x00, 0xAA, 0xBB, 0xCC, 0xDD,  // dword@0x18 == 100
  };

  seven::CpuState jit_state = seed_state();
  jit_state.gpr[3] = kDataBase;  // rbx: base
  jit_state.gpr[1] = 2;          // rcx: index -- rbx + 2*4 + 0x10 == kDataBase + 0x18
  seven::Memory jit_memory{};
  jit_memory.map(kDataBase, 0x1000, seven::kMemoryPermissionReadWrite);
  ASSERT_TRUE(jit_memory.write(kDataBase, data_seed.data(), data_seed.size()));
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, compiled->instructions_compiled());

  seven::CpuState interp_state = seed_state();
  interp_state.gpr[3] = kDataBase;
  interp_state.gpr[1] = 2;
  seven::Memory memory{};
  seven::Executor executor{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
  memory.map(kDataBase, 0x1000, seven::kMemoryPermissionReadWrite);
  ASSERT_TRUE(memory.write(kDataBase, data_seed.data(), data_seed.size()));
  const auto result = executor.run(interp_state, memory, instrs.size());
  ASSERT_EQ(result.reason, seven::StopReason::execution_limit);

  EXPECT_EQ(jit_state.gpr[0], interp_state.gpr[0]) << "eax";
  EXPECT_EQ(jit_state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask);

  std::array<std::uint8_t, 16> jit_data{};
  std::array<std::uint8_t, 16> interp_data{};
  ASSERT_TRUE(jit_memory.read(kDataBase, jit_data.data(), jit_data.size()));
  ASSERT_TRUE(memory.read(kDataBase, interp_data.data(), interp_data.size()));
  EXPECT_EQ(jit_data, interp_data);
}

TEST(KuberaJit, RipRelativeAddressingMatchesInterpreter) {
  // add eax, [rip+0x1000] (memory source) then add [rip+0x2000], eax (memory destination), each
  // resolved to whatever absolute address iced's decoder actually computes (next_ip + disp) --
  // read back via ip_rel_memory_address() rather than hand-computed, same reasoning as the
  // near_branch64()-based branch tests above sidestepping displacement arithmetic by hand.
  const std::vector<std::uint8_t> bytes = {
      0x03, 0x05, 0x00, 0x10, 0x00, 0x00,  // add eax, [rip+0x1000]
      0x01, 0x05, 0x00, 0x20, 0x00, 0x00,  // add [rip+0x2000], eax
  };
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 2u);
  ASSERT_TRUE(instrs[0].is_ip_rel_memory_operand());
  ASSERT_TRUE(instrs[1].is_ip_rel_memory_operand());
  const std::uint64_t src_addr = instrs[0].ip_rel_memory_address();
  const std::uint64_t dst_addr = instrs[1].ip_rel_memory_address();
  ASSERT_NE(src_addr, dst_addr) << "test setup: the two data addresses must not overlap";

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), instrs.size());

  constexpr std::uint32_t kSrcValue = 0x64;  // 100

  seven::CpuState jit_state = seed_state();
  seven::Memory jit_memory{};
  jit_memory.map(src_addr & ~0xFFFull, 0x2000, seven::kMemoryPermissionReadWrite);
  jit_memory.map(dst_addr & ~0xFFFull, 0x2000, seven::kMemoryPermissionReadWrite);
  ASSERT_TRUE(jit_memory.write(src_addr, &kSrcValue, sizeof(kSrcValue)));
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, compiled->instructions_compiled());

  seven::CpuState interp_state = seed_state();
  seven::Memory memory{};
  seven::Executor executor{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
  memory.map(src_addr & ~0xFFFull, 0x2000, seven::kMemoryPermissionReadWrite);
  memory.map(dst_addr & ~0xFFFull, 0x2000, seven::kMemoryPermissionReadWrite);
  ASSERT_TRUE(memory.write(src_addr, &kSrcValue, sizeof(kSrcValue)));
  const auto result = executor.run(interp_state, memory, instrs.size());
  ASSERT_EQ(result.reason, seven::StopReason::execution_limit);

  EXPECT_EQ(jit_state.gpr[0], interp_state.gpr[0]) << "eax";

  std::uint32_t jit_dst = 0;
  std::uint32_t interp_dst = 0;
  ASSERT_TRUE(jit_memory.read(dst_addr, &jit_dst, sizeof(jit_dst)));
  ASSERT_TRUE(memory.read(dst_addr, &interp_dst, sizeof(interp_dst)));
  EXPECT_EQ(jit_dst, interp_dst);
}

TEST(KuberaJit, FsSegmentPrefixDeclinesCompilation) {
  // add eax, ecx (compilable) ; fs: add eax, [rbx+8] -- this compiler doesn't apply a segment
  // base, so an FS/GS-prefixed memory operand must stop compilation rather than silently compute
  // the wrong address. Only checking the stop point, not runtime behavior -- same style as
  // PartialPrefixStopsAtUnsupportedInstruction for a different kind of unsupported instruction.
  const std::vector<std::uint8_t> bytes = {
      0x01, 0xC8,              // add eax, ecx
      0x64, 0x03, 0x43, 0x08,  // fs: add eax, [rbx+8]
  };
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 2u);
  ASSERT_EQ(instrs[1].segment_prefix(), iced_x86::Register::FS);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), 1u);
}

TEST(KuberaJit, JmpIndirectRegisterTargetMatchesInterpreter) {
  const std::vector<std::uint8_t> bytes = {0xFF, 0xE0};  // jmp rax
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 1u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), 1u);
  EXPECT_TRUE(compiled->ends_in_branch());

  seven::CpuState jit_state = seed_state();
  seven::Memory jit_memory{};
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, 1u);

  seven::CpuState interp_state = seed_state();
  seven::Memory memory{};
  seven::Executor executor{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
  const auto step_result = executor.step(interp_state, memory);
  ASSERT_EQ(step_result.reason, seven::StopReason::none);

  EXPECT_EQ(jit_state.rip, interp_state.rip);
  EXPECT_EQ(jit_state.rip, jit_state.gpr[0]) << "target must be whatever rax held";
}

TEST(KuberaJit, JmpIndirectMemoryTargetWithSibMatchesInterpreter) {
  const std::vector<std::uint8_t> bytes = {0xFF, 0x64, 0x8B, 0x10};  // jmp qword ptr [rbx+rcx*4+0x10]
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 1u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), 1u);

  constexpr std::uint64_t kDataBase = 0x2000;
  constexpr std::uint64_t kTargetValue = 0x0000'2000'3000'4000ull;  // canonical, so the branch takes it

  seven::CpuState jit_state = seed_state();
  jit_state.gpr[3] = kDataBase;  // rbx
  jit_state.gpr[1] = 2;          // rcx -- rbx + 2*4 + 0x10 == kDataBase + 0x18
  seven::Memory jit_memory{};
  jit_memory.map(kDataBase, 0x1000, seven::kMemoryPermissionReadWrite);
  ASSERT_TRUE(jit_memory.write(kDataBase + 0x18, &kTargetValue, sizeof(kTargetValue)));
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, 1u);

  seven::CpuState interp_state = seed_state();
  interp_state.gpr[3] = kDataBase;
  interp_state.gpr[1] = 2;
  seven::Memory memory{};
  seven::Executor executor{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
  memory.map(kDataBase, 0x1000, seven::kMemoryPermissionReadWrite);
  ASSERT_TRUE(memory.write(kDataBase + 0x18, &kTargetValue, sizeof(kTargetValue)));
  const auto step_result = executor.step(interp_state, memory);
  ASSERT_EQ(step_result.reason, seven::StopReason::none);

  EXPECT_EQ(jit_state.rip, interp_state.rip);
  EXPECT_EQ(jit_state.rip, kTargetValue);
}

TEST(KuberaJit, JmpIndirectMemoryTargetRipRelativeMatchesInterpreter) {
  const std::vector<std::uint8_t> bytes = {0xFF, 0x25, 0x00, 0x10, 0x00, 0x00};  // jmp qword ptr [rip+0x1000]
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 1u);
  ASSERT_TRUE(instrs[0].is_ip_rel_memory_operand());
  const std::uint64_t addr = instrs[0].ip_rel_memory_address();
  constexpr std::uint64_t kTargetValue = 0x0000'2000'3000'4000ull;  // canonical, so the branch takes it

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), 1u);

  seven::CpuState jit_state = seed_state();
  seven::Memory jit_memory{};
  jit_memory.map(addr & ~0xFFFull, 0x2000, seven::kMemoryPermissionReadWrite);
  ASSERT_TRUE(jit_memory.write(addr, &kTargetValue, sizeof(kTargetValue)));
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, 1u);

  seven::CpuState interp_state = seed_state();
  seven::Memory memory{};
  seven::Executor executor{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
  memory.map(addr & ~0xFFFull, 0x2000, seven::kMemoryPermissionReadWrite);
  ASSERT_TRUE(memory.write(addr, &kTargetValue, sizeof(kTargetValue)));
  const auto step_result = executor.step(interp_state, memory);
  ASSERT_EQ(step_result.reason, seven::StopReason::none);

  EXPECT_EQ(jit_state.rip, interp_state.rip);
  EXPECT_EQ(jit_state.rip, kTargetValue);
}

TEST(KuberaJit, CallIndirectRegisterAndMemoryTargetsPushReturnAddressAndMatchInterpreter) {
  // call rax, and separately call qword ptr [rbx+rcx*4+0x10] -- each its own single-instruction
  // block (a branch always ends a compile() call), checked against the interpreter for rip, rsp,
  // and the pushed return address, same shape as CallPushesReturnAddressAndSetsRip above.
  struct Case {
    std::vector<std::uint8_t> bytes;
    bool target_is_memory;
  };
  const std::vector<Case> cases = {
      {{0xFF, 0xD0}, false},                  // call rax
      {{0xFF, 0x54, 0x8B, 0x10}, true},        // call qword ptr [rbx+rcx*4+0x10]
  };

  constexpr std::uint64_t kDataBase = 0x2000;
  constexpr std::uint64_t kMemTargetValue = 0x0000'6000'7000'8000ull;
  constexpr std::uint64_t kStack = 0x4000;

  for (const auto& c : cases) {
    const auto instrs = decode_all(c.bytes);
    ASSERT_EQ(instrs.size(), 1u);
    const std::uint64_t expected_return = instrs[0].next_ip();

    std::vector<const iced_x86::Instruction*> instr_ptrs;
    std::vector<std::uint64_t> dead_masks;
    liveness_for(instrs, instr_ptrs, dead_masks);

    seven_jit::BlockCompiler compiler;
    const auto compiled = compiler.compile(instr_ptrs, dead_masks);
    ASSERT_TRUE(compiled.has_value());
    EXPECT_EQ(compiled->instructions_compiled(), 1u);
    EXPECT_TRUE(compiled->ends_in_branch());

    seven::CpuState jit_state = seed_state();
    jit_state.gpr[4] = kStack;
    seven::Memory jit_memory{};
    jit_memory.map(kStack - 0x1000, 0x2000);
    if (c.target_is_memory) {
      jit_state.gpr[3] = kDataBase;  // rbx
      jit_state.gpr[1] = 2;          // rcx
      jit_memory.map(kDataBase, 0x1000, seven::kMemoryPermissionReadWrite);
      ASSERT_TRUE(jit_memory.write(kDataBase + 0x18, &kMemTargetValue, sizeof(kMemTargetValue)));
    }
    const auto jit_result = compiled->run(jit_state, jit_memory);
    EXPECT_EQ(jit_result.instructions_completed, 1u);
    EXPECT_EQ(jit_state.gpr[4], kStack - 8);

    seven::CpuState interp_state = seed_state();
    interp_state.gpr[4] = kStack;
    seven::Memory memory{};
    seven::Executor executor{};
    memory.map(kBase, 0x1000);
    ASSERT_TRUE(memory.write(kBase, c.bytes.data(), c.bytes.size()));
    memory.map(kStack - 0x1000, 0x2000);
    if (c.target_is_memory) {
      interp_state.gpr[3] = kDataBase;
      interp_state.gpr[1] = 2;
      memory.map(kDataBase, 0x1000, seven::kMemoryPermissionReadWrite);
      ASSERT_TRUE(memory.write(kDataBase + 0x18, &kMemTargetValue, sizeof(kMemTargetValue)));
    }
    const auto step_result = executor.step(interp_state, memory);
    ASSERT_EQ(step_result.reason, seven::StopReason::none);

    EXPECT_EQ(jit_state.rip, interp_state.rip);
    EXPECT_EQ(jit_state.gpr[4], interp_state.gpr[4]);

    std::uint64_t jit_pushed = 0;
    std::uint64_t interp_pushed = 0;
    ASSERT_TRUE(jit_memory.read(kStack - 8, &jit_pushed, sizeof(jit_pushed)));
    ASSERT_TRUE(memory.read(kStack - 8, &interp_pushed, sizeof(interp_pushed)));
    EXPECT_EQ(jit_pushed, expected_return);
    EXPECT_EQ(jit_pushed, interp_pushed);
  }
}

TEST(KuberaJit, CallIndirectTargetReadThroughRspSurvivesThePushDecrementingRsp) {
  // call qword ptr [rsp] -- the target operand reads through rsp itself. The target MUST be
  // resolved from the ORIGINAL top-of-stack value before the push decrements rsp and writes the
  // return address there; naively reloading the target from its source register/memory after the
  // push would read back the just-pushed return address instead (see kTargetSlotOffset's comment
  // in block_compiler.cpp). Checked against the interpreter, not a hand-predicted value.
  const std::vector<std::uint8_t> bytes = {0xFF, 0x14, 0x24};  // call qword ptr [rsp]
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 1u);
  const std::uint64_t expected_return = instrs[0].next_ip();

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), 1u);

  constexpr std::uint64_t kStack = 0x4000;
  constexpr std::uint64_t kOriginalTopOfStack = 0x0000'3344'5566'7788ull;

  seven::CpuState jit_state = seed_state();
  jit_state.gpr[4] = kStack;
  seven::Memory jit_memory{};
  jit_memory.map(kStack - 0x1000, 0x2000);
  ASSERT_TRUE(jit_memory.write(kStack, &kOriginalTopOfStack, sizeof(kOriginalTopOfStack)));
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, 1u);
  EXPECT_EQ(jit_state.gpr[4], kStack - 8);
  EXPECT_EQ(jit_state.rip, kOriginalTopOfStack) << "must read the ORIGINAL value, not the post-push one";

  seven::CpuState interp_state = seed_state();
  interp_state.gpr[4] = kStack;
  seven::Memory memory{};
  seven::Executor executor{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
  memory.map(kStack - 0x1000, 0x2000);
  ASSERT_TRUE(memory.write(kStack, &kOriginalTopOfStack, sizeof(kOriginalTopOfStack)));
  const auto step_result = executor.step(interp_state, memory);
  ASSERT_EQ(step_result.reason, seven::StopReason::none);

  EXPECT_EQ(jit_state.rip, interp_state.rip);
  EXPECT_EQ(jit_state.gpr[4], interp_state.gpr[4]);

  std::uint64_t jit_pushed = 0;
  ASSERT_TRUE(jit_memory.read(kStack - 8, &jit_pushed, sizeof(jit_pushed)));
  EXPECT_EQ(jit_pushed, expected_return);
}

TEST(KuberaJit, CallIndirectFaultsOnUnreadableTargetBeforeTouchingStack) {
  // call qword ptr [rbx], rbx pointing at unmapped memory, rsp mapped fine -- must fault reading
  // the TARGET (reporting rbx as the address, not rsp-8) and leave the stack untouched, matching
  // call_rm_width's ordering: read_near_target_width fails first, push_width never runs.
  const std::vector<std::uint8_t> bytes = {0xFF, 0x13};  // call qword ptr [rbx]
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 1u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());

  constexpr std::uint64_t kUnmappedRbx = 0x9000;
  constexpr std::uint64_t kStack = 0x4000;

  seven::CpuState jit_state = seed_state();
  jit_state.gpr[3] = kUnmappedRbx;  // rbx
  jit_state.gpr[4] = kStack;
  seven::Memory jit_memory{};
  jit_memory.map(kStack - 0x1000, 0x2000);  // stack mapped, rbx's page is not
  const auto jit_result = compiled->run(jit_state, jit_memory);
  ASSERT_EQ(jit_result.instructions_completed, 0u);
  ASSERT_TRUE(jit_result.fault_address.has_value());
  EXPECT_EQ(*jit_result.fault_address, kUnmappedRbx);
  EXPECT_EQ(jit_state.gpr[4], kStack) << "the stack must be untouched -- the push never ran";
}

TEST(KuberaJit, PushRegisterChainMatchesInterpreter) {
  // push rax ; push rcx ; push rbx ; push rsi ; push rdi -- short-form (50+rd) encoding, the shape
  // a real prologue actually emits. Checks every pushed slot's content and the final rsp against
  // the interpreter, not just the last one.
  const std::vector<std::uint8_t> bytes = {0x50, 0x51, 0x53, 0x56, 0x57};
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 5u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), 5u);

  constexpr std::uint64_t kStack = 0x4000;
  seven::CpuState jit_state = seed_state();
  jit_state.gpr[4] = kStack;
  const auto jit_rflags_before = jit_state.rflags;
  seven::Memory jit_memory{};
  jit_memory.map(kStack - 0x1000, 0x2000);
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, 5u);
  EXPECT_EQ(jit_state.gpr[4], kStack - 40);
  EXPECT_EQ(jit_state.rflags, jit_rflags_before) << "PUSH must never touch flags";

  seven::CpuState interp_state = seed_state();
  interp_state.gpr[4] = kStack;
  seven::Memory memory{};
  seven::Executor executor{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
  memory.map(kStack - 0x1000, 0x2000);
  for (int i = 0; i < 5; ++i) {
    const auto step_result = executor.step(interp_state, memory);
    ASSERT_EQ(step_result.reason, seven::StopReason::none);
  }

  EXPECT_EQ(jit_state.gpr[4], interp_state.gpr[4]);
  for (std::uint64_t addr = kStack - 40; addr < kStack; addr += 8) {
    std::uint64_t jit_v = 0, interp_v = 0;
    ASSERT_TRUE(jit_memory.read(addr, &jit_v, sizeof(jit_v)));
    ASSERT_TRUE(memory.read(addr, &interp_v, sizeof(interp_v)));
    EXPECT_EQ(jit_v, interp_v) << "stack slot at 0x" << std::hex << addr;
  }
}

TEST(KuberaJit, PushImmediateFormsMatchInterpreter) {
  // push -5 (imm8, sign-extended) ; push 0x12345678 (imm32, sign-extended -- top bit clear here so
  // sign extension is a no-op, exercised on its own by the imm8 case above).
  const std::vector<std::uint8_t> bytes = {0x6A, 0xFB, 0x68, 0x78, 0x56, 0x34, 0x12};
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 2u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), 2u);

  constexpr std::uint64_t kStack = 0x4000;
  seven::CpuState jit_state = seed_state();
  jit_state.gpr[4] = kStack;
  seven::Memory jit_memory{};
  jit_memory.map(kStack - 0x1000, 0x2000);
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, 2u);
  EXPECT_EQ(jit_state.gpr[4], kStack - 16);

  // Stack grows down: the FIRST push (imm8, at rsp-8) ends up at the higher address, the SECOND
  // push (imm32, at rsp-16) ends up at the lower one.
  std::uint64_t jit_first = 0, jit_second = 0;
  ASSERT_TRUE(jit_memory.read(kStack - 8, &jit_first, sizeof(jit_first)));
  ASSERT_TRUE(jit_memory.read(kStack - 16, &jit_second, sizeof(jit_second)));
  EXPECT_EQ(jit_first, 0xFFFF'FFFF'FFFF'FFFBull) << "imm8 -5 sign-extended to 64 bits";
  EXPECT_EQ(jit_second, 0x0000'0000'1234'5678ull);

  seven::CpuState interp_state = seed_state();
  interp_state.gpr[4] = kStack;
  seven::Memory memory{};
  seven::Executor executor{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
  memory.map(kStack - 0x1000, 0x2000);
  for (int i = 0; i < 2; ++i) {
    const auto step_result = executor.step(interp_state, memory);
    ASSERT_EQ(step_result.reason, seven::StopReason::none);
  }

  EXPECT_EQ(jit_state.gpr[4], interp_state.gpr[4]);
  std::uint64_t interp_first = 0, interp_second = 0;
  ASSERT_TRUE(memory.read(kStack - 8, &interp_first, sizeof(interp_first)));
  ASSERT_TRUE(memory.read(kStack - 16, &interp_second, sizeof(interp_second)));
  EXPECT_EQ(jit_first, interp_first);
  EXPECT_EQ(jit_second, interp_second);
}

TEST(KuberaJit, PopRegisterChainMatchesInterpreter) {
  // pop rax ; pop rcx ; pop rbx -- three known values pre-seeded on the stack, popped into three
  // different destination registers.
  const std::vector<std::uint8_t> bytes = {0x58, 0x59, 0x5B};
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 3u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), 3u);

  constexpr std::uint64_t kStack = 0x4000;
  const std::array<std::uint64_t, 3> seeded = {0x1111'1111'1111'1111ull, 0x2222'2222'2222'2222ull,
                                                0x3333'3333'3333'3333ull};

  seven::CpuState jit_state = seed_state();
  jit_state.gpr[4] = kStack;
  seven::Memory jit_memory{};
  jit_memory.map(kStack - 0x1000, 0x2000);
  ASSERT_TRUE(jit_memory.write(kStack, seeded.data(), sizeof(seeded)));
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, 3u);
  EXPECT_EQ(jit_state.gpr[4], kStack + 24);
  EXPECT_EQ(jit_state.gpr[0], seeded[0]);  // rax
  EXPECT_EQ(jit_state.gpr[1], seeded[1]);  // rcx
  EXPECT_EQ(jit_state.gpr[3], seeded[2]);  // rbx

  seven::CpuState interp_state = seed_state();
  interp_state.gpr[4] = kStack;
  seven::Memory memory{};
  seven::Executor executor{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
  memory.map(kStack - 0x1000, 0x2000);
  ASSERT_TRUE(memory.write(kStack, seeded.data(), sizeof(seeded)));
  for (int i = 0; i < 3; ++i) {
    const auto step_result = executor.step(interp_state, memory);
    ASSERT_EQ(step_result.reason, seven::StopReason::none);
  }

  EXPECT_EQ(jit_state.gpr[4], interp_state.gpr[4]);
  EXPECT_EQ(jit_state.gpr[0], interp_state.gpr[0]);
  EXPECT_EQ(jit_state.gpr[1], interp_state.gpr[1]);
  EXPECT_EQ(jit_state.gpr[3], interp_state.gpr[3]);
}

TEST(KuberaJit, PushRspPushesPreDecrementValueMatchingInterpreter) {
  // push rsp -- the interpreter reads gpr[4] BEFORE push_width decrements it, so the value that
  // lands on the stack is the OLD rsp, not rsp-8. Confirms the compiler's operand-load-before-rsp-
  // touch ordering reproduces this rather than assuming which order is "obviously" correct.
  const std::vector<std::uint8_t> bytes = {0x54};  // push rsp
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 1u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());

  constexpr std::uint64_t kStack = 0x4000;
  seven::CpuState jit_state = seed_state();
  jit_state.gpr[4] = kStack;
  seven::Memory jit_memory{};
  jit_memory.map(kStack - 0x1000, 0x2000);
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, 1u);
  EXPECT_EQ(jit_state.gpr[4], kStack - 8);
  std::uint64_t jit_pushed = 0;
  ASSERT_TRUE(jit_memory.read(kStack - 8, &jit_pushed, sizeof(jit_pushed)));
  EXPECT_EQ(jit_pushed, kStack) << "must push the OLD rsp, not the post-decrement value";

  seven::CpuState interp_state = seed_state();
  interp_state.gpr[4] = kStack;
  seven::Memory memory{};
  seven::Executor executor{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
  memory.map(kStack - 0x1000, 0x2000);
  const auto step_result = executor.step(interp_state, memory);
  ASSERT_EQ(step_result.reason, seven::StopReason::none);

  EXPECT_EQ(jit_state.gpr[4], interp_state.gpr[4]);
  std::uint64_t interp_pushed = 0;
  ASSERT_TRUE(memory.read(kStack - 8, &interp_pushed, sizeof(interp_pushed)));
  EXPECT_EQ(jit_pushed, interp_pushed);
}

TEST(KuberaJit, PopRspOverwritesRspWithPoppedValueMatchingInterpreter) {
  // pop rsp -- the interpreter advances rsp by 8 first, then unconditionally overwrites gpr[4]
  // with the popped VALUE as its destination write, so the final rsp is the popped value, not
  // old_rsp+8. The compiler's dst-write-after-rsp-advance ordering has to alias the same way.
  const std::vector<std::uint8_t> bytes = {0x5C};  // pop rsp
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 1u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());

  constexpr std::uint64_t kStack = 0x4000;
  constexpr std::uint64_t kPoppedValue = 0x7FF6'0000'1000ull;
  seven::CpuState jit_state = seed_state();
  jit_state.gpr[4] = kStack;
  seven::Memory jit_memory{};
  jit_memory.map(kStack - 0x1000, 0x2000);
  ASSERT_TRUE(jit_memory.write(kStack, &kPoppedValue, sizeof(kPoppedValue)));
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, 1u);
  EXPECT_EQ(jit_state.gpr[4], kPoppedValue) << "not kStack + 8 -- the destination write wins";

  seven::CpuState interp_state = seed_state();
  interp_state.gpr[4] = kStack;
  seven::Memory memory{};
  seven::Executor executor{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
  memory.map(kStack - 0x1000, 0x2000);
  ASSERT_TRUE(memory.write(kStack, &kPoppedValue, sizeof(kPoppedValue)));
  const auto step_result = executor.step(interp_state, memory);
  ASSERT_EQ(step_result.reason, seven::StopReason::none);

  EXPECT_EQ(jit_state.gpr[4], interp_state.gpr[4]);
}

TEST(KuberaJit, PushFaultsOnUnmappedStackAndLeavesRspUntouched) {
  // The faulting address is the slot, rsp-8, not rsp itself. rsp only moves once that slot is
  // actually written, so an aborted push leaves it exactly where it was -- which is what lets a
  // fault hook map the page and have the same push run again.
  const std::vector<std::uint8_t> bytes = {0x50};  // push rax
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 1u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());

  constexpr std::uint64_t kUnmappedStack = 0x9000;
  seven::CpuState jit_state = seed_state();
  jit_state.gpr[4] = kUnmappedStack;
  seven::Memory jit_memory{};  // nothing mapped
  const auto jit_result = compiled->run(jit_state, jit_memory);
  ASSERT_EQ(jit_result.instructions_completed, 0u);
  ASSERT_TRUE(jit_result.fault_address.has_value());
  EXPECT_EQ(*jit_result.fault_address, kUnmappedStack - 8);
  EXPECT_EQ(jit_state.gpr[4], kUnmappedStack) << "an aborted push must not move rsp";
}

TEST(KuberaJit, PopFaultsOnUnmappedStackLeavesRspUntouched) {
  const std::vector<std::uint8_t> bytes = {0x58};  // pop rax
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 1u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());

  constexpr std::uint64_t kUnmappedStack = 0x9000;
  seven::CpuState jit_state = seed_state();
  jit_state.gpr[4] = kUnmappedStack;
  seven::Memory jit_memory{};  // nothing mapped
  const auto jit_result = compiled->run(jit_state, jit_memory);
  ASSERT_EQ(jit_result.instructions_completed, 0u);
  ASSERT_TRUE(jit_result.fault_address.has_value());
  EXPECT_EQ(*jit_result.fault_address, kUnmappedStack);
  EXPECT_EQ(jit_state.gpr[4], kUnmappedStack) << "a failed pop must leave rsp untouched";
}

TEST(KuberaJit, PushRm64LongFormRegisterOperandMatchesInterpreter) {
  // FF /6 with a register ModRM operand (push rax via the long-form encoding real assemblers
  // don't normally emit for a register, but iced still decodes it as PUSH_RM64) -- confirms
  // classify treats it identically to the 50+rd short form rather than only handling PUSH_R64.
  const std::vector<std::uint8_t> bytes = {0xFF, 0xF0};  // push rax (FF /6, ModRM = 11 110 000)
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 1u);
  ASSERT_EQ(instrs[0].code(), iced_x86::Code::PUSH_RM64);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), 1u);

  constexpr std::uint64_t kStack = 0x4000;
  seven::CpuState jit_state = seed_state();
  jit_state.gpr[4] = kStack;
  seven::Memory jit_memory{};
  jit_memory.map(kStack - 0x1000, 0x2000);
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, 1u);
  std::uint64_t jit_pushed = 0;
  ASSERT_TRUE(jit_memory.read(kStack - 8, &jit_pushed, sizeof(jit_pushed)));
  EXPECT_EQ(jit_pushed, jit_state.gpr[0]);
}

TEST(KuberaJit, PushMemoryOperandMatchesInterpreter) {
  // push qword ptr [rbx+8] (FF /6, ModRM = 01 110 011, disp8) -- the source is memory, not a
  // register, so this exercises the read-source-then-push_width path rather than the
  // read-register-then-push_width one PushRspPushesPreDecrementValueMatchingInterpreter covers.
  constexpr std::uint64_t kDataBase = 0x2000;
  constexpr std::uint64_t kStack = 0x4000;
  constexpr std::uint64_t kSourceValue = 0x1122'3344'5566'7788ull;
  const std::vector<std::uint8_t> bytes = {0xFF, 0x73, 0x08};  // push qword ptr [rbx+8]
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 1u);
  ASSERT_EQ(instrs[0].code(), iced_x86::Code::PUSH_RM64);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), 1u);

  seven::CpuState jit_state = seed_state();
  jit_state.gpr[3] = kDataBase;  // rbx
  jit_state.gpr[4] = kStack;     // rsp
  seven::Memory jit_memory{};
  jit_memory.map(kDataBase, 0x1000);
  jit_memory.map(kStack - 0x1000, 0x2000);
  ASSERT_TRUE(jit_memory.write(kDataBase + 8, &kSourceValue, sizeof(kSourceValue)));
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, 1u);
  EXPECT_EQ(jit_state.gpr[4], kStack - 8);
  std::uint64_t jit_pushed = 0;
  ASSERT_TRUE(jit_memory.read(kStack - 8, &jit_pushed, sizeof(jit_pushed)));
  EXPECT_EQ(jit_pushed, kSourceValue);

  seven::CpuState interp_state = seed_state();
  interp_state.gpr[3] = kDataBase;
  interp_state.gpr[4] = kStack;
  seven::Memory memory{};
  seven::Executor executor{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
  memory.map(kDataBase, 0x1000);
  ASSERT_TRUE(memory.write(kDataBase + 8, &kSourceValue, sizeof(kSourceValue)));
  memory.map(kStack - 0x1000, 0x2000);
  const auto step_result = executor.step(interp_state, memory);
  ASSERT_EQ(step_result.reason, seven::StopReason::none);

  EXPECT_EQ(jit_state.gpr[4], interp_state.gpr[4]);
  std::uint64_t interp_pushed = 0;
  ASSERT_TRUE(memory.read(kStack - 8, &interp_pushed, sizeof(interp_pushed)));
  EXPECT_EQ(jit_pushed, interp_pushed);
}

TEST(KuberaJit, PopMemoryOperandMatchesInterpreter) {
  // pop qword ptr [rbx+8] (8F /0, ModRM = 01 000 011, disp8) -- the destination is memory, not a
  // register, exercising pop_operand_width's read-then-advance-then-write_operand sequence with a
  // memory write_operand rather than a register one.
  constexpr std::uint64_t kDataBase = 0x2000;
  constexpr std::uint64_t kStack = 0x4000;
  constexpr std::uint64_t kPoppedValue = 0x1122'3344'5566'7788ull;
  const std::vector<std::uint8_t> bytes = {0x8F, 0x43, 0x08};  // pop qword ptr [rbx+8]
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 1u);
  ASSERT_EQ(instrs[0].code(), iced_x86::Code::POP_RM64);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), 1u);

  seven::CpuState jit_state = seed_state();
  jit_state.gpr[3] = kDataBase;  // rbx
  jit_state.gpr[4] = kStack;     // rsp
  seven::Memory jit_memory{};
  jit_memory.map(kDataBase, 0x1000);
  jit_memory.map(kStack - 0x1000, 0x2000);
  ASSERT_TRUE(jit_memory.write(kStack, &kPoppedValue, sizeof(kPoppedValue)));
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, 1u);
  EXPECT_EQ(jit_state.gpr[4], kStack + 8);
  std::uint64_t jit_written = 0;
  ASSERT_TRUE(jit_memory.read(kDataBase + 8, &jit_written, sizeof(jit_written)));
  EXPECT_EQ(jit_written, kPoppedValue);

  seven::CpuState interp_state = seed_state();
  interp_state.gpr[3] = kDataBase;
  interp_state.gpr[4] = kStack;
  seven::Memory memory{};
  seven::Executor executor{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
  memory.map(kDataBase, 0x1000);
  memory.map(kStack - 0x1000, 0x2000);
  ASSERT_TRUE(memory.write(kStack, &kPoppedValue, sizeof(kPoppedValue)));
  const auto step_result = executor.step(interp_state, memory);
  ASSERT_EQ(step_result.reason, seven::StopReason::none);

  EXPECT_EQ(jit_state.gpr[4], interp_state.gpr[4]);
  std::uint64_t interp_written = 0;
  ASSERT_TRUE(memory.read(kDataBase + 8, &interp_written, sizeof(interp_written)));
  EXPECT_EQ(jit_written, interp_written);
}

TEST(KuberaJit, PushMemoryOperandThroughRspResolvesAgainstOldRsp) {
  // push qword ptr [rsp+8] -- the source operand addresses through rsp itself. Interpreter order:
  // read the source FIRST (against the OLD rsp), THEN decrement rsp. Getting this backwards (e.g.
  // decrementing rsp before computing the source address) would silently read from the wrong slot.
  constexpr std::uint64_t kStack = 0x4000;
  constexpr std::uint64_t kValueAboveRsp = 0xAABB'CCDD'EEFF'0011ull;
  const std::vector<std::uint8_t> bytes = {0xFF, 0x74, 0x24, 0x08};  // push qword ptr [rsp+8]
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 1u);
  ASSERT_EQ(instrs[0].code(), iced_x86::Code::PUSH_RM64);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());

  seven::CpuState jit_state = seed_state();
  jit_state.gpr[4] = kStack;
  seven::Memory jit_memory{};
  jit_memory.map(kStack - 0x1000, 0x2000);
  ASSERT_TRUE(jit_memory.write(kStack + 8, &kValueAboveRsp, sizeof(kValueAboveRsp)));
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, 1u);
  EXPECT_EQ(jit_state.gpr[4], kStack - 8);
  std::uint64_t jit_pushed = 0;
  ASSERT_TRUE(jit_memory.read(kStack - 8, &jit_pushed, sizeof(jit_pushed)));
  EXPECT_EQ(jit_pushed, kValueAboveRsp) << "[rsp+8] must resolve against the OLD rsp";

  seven::CpuState interp_state = seed_state();
  interp_state.gpr[4] = kStack;
  seven::Memory memory{};
  seven::Executor executor{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
  memory.map(kStack - 0x1000, 0x2000);
  ASSERT_TRUE(memory.write(kStack + 8, &kValueAboveRsp, sizeof(kValueAboveRsp)));
  const auto step_result = executor.step(interp_state, memory);
  ASSERT_EQ(step_result.reason, seven::StopReason::none);

  EXPECT_EQ(jit_state.gpr[4], interp_state.gpr[4]);
  std::uint64_t interp_pushed = 0;
  ASSERT_TRUE(memory.read(kStack - 8, &interp_pushed, sizeof(interp_pushed)));
  EXPECT_EQ(jit_pushed, interp_pushed);
}

TEST(KuberaJit, PopMemoryOperandThroughRspResolvesAgainstAdvancedRsp) {
  // pop qword ptr [rsp+8] -- the destination operand addresses through rsp itself. Interpreter
  // order: pop_width already advanced rsp before write_operand_checked computes the destination
  // address, so [rsp+8] means 8 bytes above the ALREADY-ADVANCED rsp, not the pre-pop one.
  constexpr std::uint64_t kStack = 0x4000;
  constexpr std::uint64_t kPoppedValue = 0xAABB'CCDD'EEFF'0011ull;
  const std::vector<std::uint8_t> bytes = {0x8F, 0x44, 0x24, 0x08};  // pop qword ptr [rsp+8]
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 1u);
  ASSERT_EQ(instrs[0].code(), iced_x86::Code::POP_RM64);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());

  seven::CpuState jit_state = seed_state();
  jit_state.gpr[4] = kStack;
  seven::Memory jit_memory{};
  jit_memory.map(kStack - 0x1000, 0x2000);
  ASSERT_TRUE(jit_memory.write(kStack, &kPoppedValue, sizeof(kPoppedValue)));
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, 1u);
  EXPECT_EQ(jit_state.gpr[4], kStack + 8);
  std::uint64_t jit_written = 0;
  // Destination is [new_rsp + 8] == kStack + 16, not [old_rsp + 8] == kStack + 8.
  ASSERT_TRUE(jit_memory.read(kStack + 16, &jit_written, sizeof(jit_written)));
  EXPECT_EQ(jit_written, kPoppedValue) << "[rsp+8] must resolve against the ADVANCED rsp";

  seven::CpuState interp_state = seed_state();
  interp_state.gpr[4] = kStack;
  seven::Memory memory{};
  seven::Executor executor{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
  memory.map(kStack - 0x1000, 0x2000);
  ASSERT_TRUE(memory.write(kStack, &kPoppedValue, sizeof(kPoppedValue)));
  const auto step_result = executor.step(interp_state, memory);
  ASSERT_EQ(step_result.reason, seven::StopReason::none);

  EXPECT_EQ(jit_state.gpr[4], interp_state.gpr[4]);
  std::uint64_t interp_written = 0;
  ASSERT_TRUE(memory.read(kStack + 16, &interp_written, sizeof(interp_written)));
  EXPECT_EQ(jit_written, interp_written);
}

TEST(KuberaJit, PushMemoryOperandFaultsOnUnmappedSourceLeavesRspUntouched) {
  // push qword ptr [rbx+8] where the SOURCE is unmapped but the stack is fine -- matches
  // push_operand_width's ordering: the source read happens BEFORE push_width ever touches rsp, so
  // a source fault must leave rsp completely untouched, unlike the destination-write fault
  // PushFaultsOnUnmappedStackAndLeavesRspUntouched covers.
  constexpr std::uint64_t kUnmappedData = 0x2000;
  constexpr std::uint64_t kStack = 0x4000;
  const std::vector<std::uint8_t> bytes = {0xFF, 0x73, 0x08};  // push qword ptr [rbx+8]
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 1u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());

  seven::CpuState jit_state = seed_state();
  jit_state.gpr[3] = kUnmappedData;
  jit_state.gpr[4] = kStack;
  seven::Memory jit_memory{};
  jit_memory.map(kStack - 0x1000, 0x2000);  // stack mapped, [rbx+8] is not
  const auto jit_result = compiled->run(jit_state, jit_memory);
  ASSERT_EQ(jit_result.instructions_completed, 0u);
  ASSERT_TRUE(jit_result.fault_address.has_value());
  EXPECT_EQ(*jit_result.fault_address, kUnmappedData + 8);
  EXPECT_EQ(jit_state.gpr[4], kStack) << "a source-read fault must leave rsp untouched";
}

TEST(KuberaJit, PopMemoryOperandFaultsOnUnmappedDestinationLeavesRspUntouched) {
  // pop qword ptr [rbx+8] where the stack read succeeds but the DESTINATION is unmapped. The
  // destination address is still computed from the advanced rsp, but the instruction is aborted,
  // so pop_operand_width puts rsp back before returning the fault.
  constexpr std::uint64_t kUnmappedData = 0x2000;
  constexpr std::uint64_t kStack = 0x4000;
  constexpr std::uint64_t kPoppedValue = 0x1122'3344'5566'7788ull;
  const std::vector<std::uint8_t> bytes = {0x8F, 0x43, 0x08};  // pop qword ptr [rbx+8]
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 1u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());

  seven::CpuState jit_state = seed_state();
  jit_state.gpr[3] = kUnmappedData;  // [rbx+8] not mapped
  jit_state.gpr[4] = kStack;
  seven::Memory jit_memory{};
  jit_memory.map(kStack - 0x1000, 0x2000);
  ASSERT_TRUE(jit_memory.write(kStack, &kPoppedValue, sizeof(kPoppedValue)));
  const auto jit_result = compiled->run(jit_state, jit_memory);
  ASSERT_EQ(jit_result.instructions_completed, 0u);
  ASSERT_TRUE(jit_result.fault_address.has_value());
  EXPECT_EQ(*jit_result.fault_address, kUnmappedData + 8);
  EXPECT_EQ(jit_state.gpr[4], kStack) << "an aborted pop puts rsp back";
}

TEST(KuberaJit, PushRm64MemoryOperandRipRelativeMatchesInterpreter) {
  // push qword ptr [rip+disp] -- confirms the RIP-relative (kAbsolute) MemOperand kind, not just
  // base+disp32, works through the same push-memory codegen path.
  constexpr std::uint64_t kStack = 0x4000;
  constexpr std::uint64_t kSourceValue = 0xDEAD'BEEF'CAFE'BABEull;
  // push qword ptr [rip+0] -- FF /6 with a RIP-relative ModRM (mod=00, rm=101), disp32=0.
  const std::vector<std::uint8_t> bytes = {0xFF, 0x35, 0x00, 0x00, 0x00, 0x00};
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 1u);
  ASSERT_EQ(instrs[0].code(), iced_x86::Code::PUSH_RM64);
  ASSERT_EQ(instrs[0].memory_base(), iced_x86::Register::RIP);
  const auto target = instrs[0].ip_rel_memory_address();

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());

  seven::CpuState jit_state = seed_state();
  jit_state.gpr[4] = kStack;
  seven::Memory jit_memory{};
  jit_memory.map(kBase, 0x1000);
  jit_memory.map(kStack - 0x1000, 0x2000);
  ASSERT_TRUE(jit_memory.write(target, &kSourceValue, sizeof(kSourceValue)));
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, 1u);
  std::uint64_t jit_pushed = 0;
  ASSERT_TRUE(jit_memory.read(kStack - 8, &jit_pushed, sizeof(jit_pushed)));
  EXPECT_EQ(jit_pushed, kSourceValue);
}

TEST(KuberaJit, RclRcrByOneAndImm8ChainMatchesInterpreter) {
  // RCL/RCR's by-1 and by-imm8 forms, both widths, with STC/CLC (compiled via the callout bridge)
  // alternating the carry-in between rotates -- exercises the ADC/SBB-style native-CF-seed idiom
  // this codegen reuses, plus RCR's OF formula (old_msb ^ INPUT carry, unlike every other rotate's
  // operand-bits-only formula).
  const std::vector<std::uint8_t> bytes = {
      0xF9,                    // stc
      0xD1, 0xD0,              // rcl eax, 1
      0xF8,                    // clc
      0xD1, 0xD3,              // rcl ebx, 1
      0xC1, 0xDA, 0x05,        // rcr edx, 5
      0xF9,                    // stc
      0xC1, 0xDE, 0x03,        // rcr esi, 3
      0x48, 0xD1, 0xD7,        // rcl rdi, 1
      0xF8,                    // clc
      0x48, 0xC1, 0xD0, 0x09,  // rcl rax, 9
      0x48, 0xC1, 0xDB, 0x02,  // rcr rbx, 2
  };
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 11u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), instrs.size());

  seven::CpuState jit_state = seed_state();
  seven::Memory jit_memory{};
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, compiled->instructions_compiled());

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

TEST(KuberaJit, RclMaskedCountZeroFallsBackToCalloutAndMatchesInterpreter) {
  // rcl eax, 32 masks to a count of 0 for a 32-bit destination (mask is 0x1F, not width-1) --
  // same "value/flags unaffected, but the write-back still architecturally happens" shape as
  // shift_rm's identical fix, reused verbatim by rotate_carry_left. describe_shift declines this
  // one at compile time (masked_count == 0), same as the ordinary shift/ROL/ROR case, so it falls
  // to the callout bridge instead.
  const std::vector<std::uint8_t> bytes = {
      0x01, 0xC8,        // add eax, ecx
      0xC1, 0xD0, 0x20,  // rcl eax, 32  (32 & 31 == 0)
  };
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 2u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), instrs.size());

  seven::CpuState jit_state = seed_state();
  seven::Memory jit_memory{};
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, compiled->instructions_compiled());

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

TEST(KuberaJit, ClFormShiftRotateChainMatchesInterpreter) {
  // All seven CL-form ops (SHL/SHR/SAR/ROL/ROR/RCL/RCR), both widths -- `mov cl, imm8` sets a
  // fresh count before each op so they don't entangle. Two of the counts (0x43, 0x49, 0x23, 0xC8)
  // are deliberately > the operand's own mask, to exercise trusting native hardware's own CL
  // masking rather than pre-masking it in codegen. ROL/ROR specifically use masked counts > 1
  // (3, 3, 8) -- CL-form writes OF unconditionally whenever masked != 0, unlike the imm8/by-1
  // path's masked-count-== 1-only gate, so this is the one place that difference would surface as
  // a mismatch against the interpreter if codegen ever reused the wrong rule.
  const std::vector<std::uint8_t> bytes = {
      0xB1, 0x03,              // mov cl, 3
      0xD3, 0xE0,              // shl eax, cl
      0xB1, 0x03,              // mov cl, 3
      0xD3, 0xEB,              // shr ebx, cl
      0xB1, 0x03,              // mov cl, 3
      0xD3, 0xFA,              // sar edx, cl
      0xB1, 0x03,              // mov cl, 3
      0xD3, 0xC6,              // rol esi, cl
      0xB1, 0x03,              // mov cl, 3
      0xD3, 0xCF,              // ror edi, cl
      0xF9,                    // stc
      0xB1, 0x03,              // mov cl, 3
      0xD3, 0xD0,              // rcl eax, cl
      0xF8,                    // clc
      0xB1, 0x03,              // mov cl, 3
      0xD3, 0xDB,              // rcr ebx, cl
      0xB1, 0x43,              // mov cl, 0x43   (masked for 64-bit: 67 & 0x3F == 3)
      0x48, 0xD3, 0xC2,        // rol rdx, cl
      0xB1, 0x23,              // mov cl, 0x23   (masked for 32-bit: 35 & 0x1F == 3)
      0xD3, 0xCE,              // ror esi, cl
      0xF9,                    // stc
      0xB1, 0x49,              // mov cl, 0x49   (masked for 64-bit: 73 & 0x3F == 9)
      0x48, 0xD3, 0xD7,        // rcl rdi, cl
      0xF8,                    // clc
      0xB1, 0xC8,              // mov cl, 0xC8   (masked for 32-bit: 200 & 0x1F == 8)
      0xD3, 0xDA,              // rcr edx, cl
  };
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 26u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), instrs.size());

  seven::CpuState jit_state = seed_state();
  seven::Memory jit_memory{};
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, compiled->instructions_compiled());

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

TEST(KuberaJit, ClFormMaskedCountZeroStillCompilesAndMatchesInterpreter) {
  // Unlike the imm8/by-1 path (which decides masked-to-zero at compile time and simply declines,
  // see ShiftMaskedCountZeroFallsBackToCalloutAndMatchesInterpreter/
  // RclMaskedCountZeroFallsBackToCalloutAndMatchesInterpreter above), CL-form can't know the count
  // until runtime -- so a masked-to-zero count here has to be a real compiled branch, not a
  // decline. All three ops below hit that branch; the block must still compile every instruction
  // natively (instructions_compiled() == instrs.size(), no callout fallback) while producing the
  // same unaffected-value/unaffected-flags result as the interpreter, including the
  // architecturally-required write-back (32-bit zero-extension for the first two).
  const std::vector<std::uint8_t> bytes = {
      0x01, 0xC8,        // add eax, ecx
      0xB1, 0x20,        // mov cl, 32        (masked for 32-bit: 32 & 0x1F == 0)
      0xD3, 0xE0,        // shl eax, cl
      0xB1, 0x40,        // mov cl, 64        (masked for 64-bit: 64 & 0x3F == 0)
      0x48, 0xD3, 0xEB,  // shr rbx, cl
      0xF9,              // stc               (CF must survive the skipped rotate below untouched)
      0xB1, 0x20,        // mov cl, 32
      0xD3, 0xD2,        // rcl edx, cl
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
  seven::Memory jit_memory{};
  const auto jit_result = compiled->run(jit_state, jit_memory);
  EXPECT_EQ(jit_result.instructions_completed, compiled->instructions_compiled());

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

TEST(KuberaJit, ControlFlowRedirectingInstructionsAreNotInlinedAsCallouts) {
  // classify_callout gates control flow on InstructionExtensions::flow_control(), a hand-rolled
  // stub that only knows Jcc/JMP/CALL/RET/INT3. LOOP and JCXZ/JECXZ/JRCXZ also report NEXT through
  // it, but classify_branch claims those first, so they end a block correctly. IRET and the
  // fast-syscall returns have no branch codegen at all, so they fell through to the callout bridge:
  // not trap-kind (only SYSCALL is), no OpKind::MEMORY operand so can_fault said false, and not in
  // terminates_outside_memory_fault either. Their handlers set ctx.control_flow_taken and rewrite
  // rip, and seven_jit_callout honours that and still reports success -- so the compiled block went
  // on executing the instructions after them with rip already pointing somewhere else, at a target
  // the guest controls (IRET pops it off the stack).
  struct Case { const char* name; std::vector<std::uint8_t> tail; };
  const Case cases[] = {
      {"iretq", {0x48, 0xCF}},
      {"iretd", {0xCF}},
      {"sysenter", {0x0F, 0x34}},
      {"sysexitd", {0x0F, 0x35}},
      {"sysretd", {0x0F, 0x07}},
  };

  for (const auto& c : cases) {
    std::vector<std::uint8_t> bytes = {0x01, 0xC8};  // add eax, ecx -- compiles natively
    bytes.insert(bytes.end(), c.tail.begin(), c.tail.end());
    bytes.push_back(0x01);  // add eax, ecx again, so "kept going" is observable
    bytes.push_back(0xC8);

    const auto instrs = decode_all(bytes);
    ASSERT_EQ(instrs.size(), 3u) << c.name;

    std::vector<const iced_x86::Instruction*> instr_ptrs;
    std::vector<std::uint64_t> dead_masks;
    liveness_for(instrs, instr_ptrs, dead_masks);

    seven_jit::BlockCompiler compiler;
    const auto compiled = compiler.compile(instr_ptrs, dead_masks);
    ASSERT_TRUE(compiled.has_value()) << c.name;
    EXPECT_EQ(compiled->instructions_compiled(), 1u)
        << c.name << " must stop the block, not be inlined with the instruction after it";
  }
}

// POPFQ writes guest rflags wholesale, and TF is not among the bits its handler forces. It also has
// no explicit memory operand and op_count() == 0, so it slipped past can_fault and was therefore
// eligible for the callout bridge -- inlined into a compiled block. The Jcc codegen right after it
// pops guest rflags into the REAL host EFLAGS to evaluate the branch, so three guest instructions
// (push imm; popfq; jcc) set the host's own trap flag and raised #DB inside generated code that has
// no unwind information registered. Keeping POPFQ out of a compiled block is the root fix; the mask
// on the Jcc's popfq is the independent one.
TEST(KuberaJit, PopfqIsNeverInlinedIntoACompiledBlock) {
  const std::vector<std::uint8_t> bytes = {
      0x48, 0xFF, 0xC0,  // inc rax        -- compiles natively
      0x9D,              // popfq          -- must stop the block here
      0x74, 0x02,        // je  +2
  };
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 3u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), 1u)
      << "the block has to end at popfq, leaving it and the following Jcc to the interpreter";
}

TEST(KuberaJit, PushfqIsAlsoNeverInlined) {
  const std::vector<std::uint8_t> bytes = {
      0x48, 0xFF, 0xC0,  // inc rax
      0x9C,              // pushfq -- writes 8 bytes at rsp and can fault
      0x48, 0xFF, 0xC0,  // inc rax
  };
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 3u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  EXPECT_EQ(compiled->instructions_compiled(), 1u);
}

// asmjit maps its JIT pool RWX by default on Windows, which leaves one permanently writable and
// executable region holding code the guest asked for. The compiler asks for a dual mapping instead,
// so the writable alias sits at a different address and the page that actually runs is not
// writable. Ask the OS rather than trusting the request went through.
TEST(KuberaJit, CompiledCodeIsNotWritableThroughTheMappingItRunsFrom) {
  const std::vector<std::uint8_t> bytes = {
      0x01, 0xC8,  // add eax, ecx
      0x29, 0xD8,  // sub eax, ebx
  };
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 2u);

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  ASSERT_NE(compiled->entry_address(), nullptr);

  MEMORY_BASIC_INFORMATION info{};
  ASSERT_NE(VirtualQuery(compiled->entry_address(), &info, sizeof(info)), 0u);

  constexpr DWORD kWritable = PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
  if ((info.Protect & kWritable) != 0) {
    GTEST_SKIP() << "dual mapping was refused in this environment (protect=0x" << std::hex << info.Protect
                 << "), so the compiler fell back to asmjit's single RWX pool";
  }
  EXPECT_NE(info.Protect & (PAGE_EXECUTE | PAGE_EXECUTE_READ), 0u)
      << "the block still has to be executable, protect=0x" << std::hex << info.Protect;
}

// Compiled code reads Memory::jit_tlb directly, through offsetof-computed addressing, and then
// stores straight through the host pointer it finds there. No sanitizer instruments that store:
// AddressSanitizer does not see JIT-generated code at all. So the only thing standing between a
// stale slot and a write through a dangling or wrong-page host pointer is that every mutator of
// the mapping state clears the cache.
//
// That has been checked by reading the mutators. This checks the state itself: after each one, a
// populated slot must still name the live page it claims to, with the permissions that page
// actually has now. A mutator that forgets to invalidate fails here rather than in the field.
namespace {

void expect_jit_tlb_coherent(const seven::Memory& memory, const char* after) {
  for (std::size_t i = 0; i < memory.jit_tlb.size(); ++i) {
    const auto& slot = memory.jit_tlb[i];
    if (slot.guest_page == ~0ull) continue;
    EXPECT_EQ(slot.host_data, memory.page_data(slot.guest_page))
        << "slot " << i << " host pointer is stale after " << after;
    EXPECT_EQ(slot.permissions, memory.page_permissions(slot.guest_page))
        << "slot " << i << " permissions are stale after " << after;
  }
}

}  // namespace

TEST(KuberaJit, EveryMappingMutatorLeavesTheJitTlbCoherent) {
  // add rax, [rbx]; a store as well, so both directions populate slots.
  const std::vector<std::uint8_t> bytes = {0x48, 0x03, 0x03, 0x48, 0x89, 0x43, 0x10};
  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 2u);
  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());

  constexpr std::uint64_t kDataBase = 0x2000;
  constexpr std::uint64_t kOtherBase = 0x9000;

  const auto warm = [&](seven::Memory& memory, seven::CpuState& state) {
    state = seed_state();
    state.gpr[3] = kDataBase;
    (void)compiled->run(state, memory);
  };

  // Each case warms the cache by running the compiled block, then performs one mutation and
  // checks what the cache is left holding.
  {
    seven::Memory memory{};
    memory.map(kDataBase, 0x1000, seven::kMemoryPermissionAll);
    seven::CpuState state{};
    warm(memory, state);
    memory.reprotect(kDataBase, 0x1000, seven::kMemoryPermissionReadWrite);
    expect_jit_tlb_coherent(memory, "reprotect");
  }
  {
    seven::Memory memory{};
    memory.map(kDataBase, 0x1000, seven::kMemoryPermissionAll);
    seven::CpuState state{};
    warm(memory, state);
    memory.unmap(kDataBase, 0x1000);
    expect_jit_tlb_coherent(memory, "unmap");
  }
  {
    seven::Memory memory{};
    memory.map(kDataBase, 0x1000, seven::kMemoryPermissionAll);
    seven::CpuState state{};
    warm(memory, state);
    // Remapping an already-mapped page keeps the entry but can change its permissions.
    memory.map(kDataBase, 0x1000, seven::kMemoryPermissionReadWrite);
    expect_jit_tlb_coherent(memory, "map over an existing page");
  }
  {
    seven::Memory memory{};
    memory.map(kDataBase, 0x1000, seven::kMemoryPermissionAll);
    seven::CpuState state{};
    warm(memory, state);
    // restore_pages rebuilds pages_ from scratch, so every cached host pointer is freed.
    const auto snapshot = memory.snapshot_pages();
    memory.restore_pages(snapshot);
    expect_jit_tlb_coherent(memory, "restore_pages");
  }
  {
    seven::Memory memory{};
    memory.map(kDataBase, 0x1000, seven::kMemoryPermissionAll);
    seven::CpuState state{};
    warm(memory, state);
    // Mapping an unrelated page still rehashes pages_, and grows it.
    for (std::uint64_t page = 0; page < 64; ++page) {
      memory.map(kOtherBase + page * 0x1000, 0x1000, seven::kMemoryPermissionAll);
    }
    expect_jit_tlb_coherent(memory, "mapping many other pages");
  }
  {
    seven::Memory memory{};
    memory.map(kDataBase, 0x1000, seven::kMemoryPermissionAll);
    seven::CpuState state{};
    warm(memory, state);
    const auto id = memory.add_access_hook([](const seven::MemoryAccessEvent&) { return true; });
    ASSERT_NE(id, 0u);
    expect_jit_tlb_coherent(memory, "installing an access hook");
    EXPECT_TRUE(memory.jit_fast_path_blocked) << "a hook must take the fast path out of service";
    EXPECT_TRUE(memory.remove_access_hook(id));
    expect_jit_tlb_coherent(memory, "removing an access hook");
  }
  {
    seven::Memory memory{};
    memory.map(kDataBase, 0x1000, seven::kMemoryPermissionAll);
    seven::CpuState state{};
    warm(memory, state);
    const auto id = memory.map_mmio(kOtherBase, 0x1000,
                                    [](std::uint64_t, void*, std::size_t) { return true; },
                                    [](std::uint64_t, const void*, std::size_t) { return true; });
    ASSERT_NE(id, 0u);
    expect_jit_tlb_coherent(memory, "registering an mmio region");
    EXPECT_TRUE(memory.jit_fast_path_blocked) << "an mmio region must take the fast path out of service";
    EXPECT_TRUE(memory.unmap_mmio(id));
    expect_jit_tlb_coherent(memory, "unregistering an mmio region");
  }
  {
    seven::Memory memory{};
    memory.map(kDataBase, 0x1000, seven::kMemoryPermissionAll);
    seven::CpuState state{};
    warm(memory, state);
    memory.set_passthrough([](std::uint64_t, void*, std::size_t) { return true; }, nullptr);
    expect_jit_tlb_coherent(memory, "installing a passthrough");
    EXPECT_TRUE(memory.jit_fast_path_blocked) << "a passthrough must take the fast path out of service";
    memory.clear_passthrough();
    expect_jit_tlb_coherent(memory, "clearing a passthrough");
  }
}

// Coherence of the cache is not the property an embedder actually depends on. What it depends on
// is that its policy still holds once a block is compiled and its fast path is warm: a write hook
// that vetoes a store has to veto it whether the store came from the interpreter or from emitted
// code that already holds a host pointer to the page. The warm case is the interesting one,
// because that is where the emitted code has everything it needs to write without asking anyone.
namespace {

// add [rbx+0x10], rax. A read-modify-write rather than a plain mov, because that is a form the
// block compiler emits inline; the point is to exercise the emitted store, not a callout.
const std::vector<std::uint8_t> kStoreBlock = {0x48, 0x01, 0x43, 0x10};

constexpr std::uint64_t kStoreDataBase = 0x2000;
constexpr std::uint64_t kStoreTarget = kStoreDataBase + 0x10;

std::optional<seven_jit::CompiledBlock> compile_store_block(seven_jit::BlockCompiler& compiler,
                                                            std::vector<iced_x86::Instruction>& instrs,
                                                            std::vector<const iced_x86::Instruction*>& ptrs,
                                                            std::vector<std::uint64_t>& masks) {
  instrs = decode_all(kStoreBlock);
  liveness_for(instrs, ptrs, masks);
  return compiler.compile(ptrs, masks);
}

}  // namespace

TEST(KuberaJit, AWarmFastPathStillHonoursAVetoingWriteHook) {
  seven_jit::BlockCompiler compiler;
  std::vector<iced_x86::Instruction> instrs;
  std::vector<const iced_x86::Instruction*> ptrs;
  std::vector<std::uint64_t> masks;
  const auto compiled = compile_store_block(compiler, instrs, ptrs, masks);
  ASSERT_TRUE(compiled.has_value());
  ASSERT_EQ(compiled->instructions_compiled(), 1u) << "the store must be inside the compiled block";

  seven::Memory memory{};
  memory.map(kStoreDataBase, 0x1000, seven::kMemoryPermissionReadWrite);

  // Read the page bytes directly rather than through Memory::read, so the check itself never
  // trips the very hook whose behaviour is under test.
  const auto stored = [&]() {
    std::uint64_t value = 0;
    std::memcpy(&value, memory.page_data(kStoreDataBase / seven::Memory::kPageSize) + 0x10,
                sizeof(value));
    return value;
  };
  const auto add_to_target = [&](std::uint64_t addend) {
    seven::CpuState state = seed_state();
    state.gpr[3] = kStoreDataBase;
    state.gpr[0] = addend;
    return compiled->run(state, memory);
  };

  // Two runs: the first is necessarily the miss that populates the slot, the second is the one
  // that goes through the warm fast path.
  add_to_target(0x0000'0000'1111'1111ull);
  add_to_target(0x0000'0000'1111'1111ull);
  ASSERT_EQ(stored(), 0x0000'0000'2222'2222ull) << "the warm-up stores did not reach the page";
  EXPECT_GT(memory.jit_fast_path_hits, 0u) << "the fast path never engaged, so nothing was proven";

  bool hook_ran = false;
  const auto id = memory.add_access_hook([&](const seven::MemoryAccessEvent& event) {
    if (event.kind == seven::MemoryAccessKind::data_write && event.address == kStoreTarget) {
      hook_ran = true;
      return false;
    }
    return true;
  });
  ASSERT_NE(id, 0u);

  const auto vetoed = add_to_target(0x0000'0000'1111'1111ull);
  EXPECT_TRUE(hook_ran) << "compiled code wrote without ever consulting the hook";
  EXPECT_EQ(stored(), 0x0000'0000'2222'2222ull) << "a vetoed write still reached the page";
  EXPECT_TRUE(vetoed.fault_address.has_value()) << "a refused write should surface as a fault";

  // And the policy lifts cleanly: once the hook is gone the store works again.
  EXPECT_TRUE(memory.remove_access_hook(id));
  add_to_target(0x0000'0000'1111'1111ull);
  EXPECT_EQ(stored(), 0x0000'0000'3333'3333ull);
}

// Same question asked of the permission bits. A page reprotected read-only after the fast path
// went warm must reject the store rather than write through the pointer the cache already holds.
TEST(KuberaJit, AWarmFastPathStillHonoursALaterReprotect) {
  seven_jit::BlockCompiler compiler;
  std::vector<iced_x86::Instruction> instrs;
  std::vector<const iced_x86::Instruction*> ptrs;
  std::vector<std::uint64_t> masks;
  const auto compiled = compile_store_block(compiler, instrs, ptrs, masks);
  ASSERT_TRUE(compiled.has_value());
  ASSERT_EQ(compiled->instructions_compiled(), 1u) << "the store must be inside the compiled block";

  seven::Memory memory{};
  memory.map(kStoreDataBase, 0x1000, seven::kMemoryPermissionReadWrite);

  const auto stored = [&]() {
    std::uint64_t value = 0;
    std::memcpy(&value, memory.page_data(kStoreDataBase / seven::Memory::kPageSize) + 0x10,
                sizeof(value));
    return value;
  };
  const auto add_to_target = [&](std::uint64_t addend) {
    seven::CpuState state = seed_state();
    state.gpr[3] = kStoreDataBase;
    state.gpr[0] = addend;
    return compiled->run(state, memory);
  };

  add_to_target(0x0000'0000'1111'1111ull);
  add_to_target(0x0000'0000'1111'1111ull);
  ASSERT_EQ(stored(), 0x0000'0000'2222'2222ull);
  EXPECT_GT(memory.jit_fast_path_hits, 0u) << "the fast path never engaged, so nothing was proven";

  memory.reprotect(kStoreDataBase, 0x1000,
                   static_cast<seven::MemoryPermissionMask>(seven::MemoryPermission::read));
  const auto result = add_to_target(0x0000'0000'1111'1111ull);
  EXPECT_EQ(stored(), 0x0000'0000'2222'2222ull) << "compiled code wrote to a read-only page";
  EXPECT_TRUE(result.fault_address.has_value())
      << "the store should have faulted rather than completed";
}

// The emitted fast path decides a load is permitted with `test permissions, 7`, i.e. any one of
// read/write/execute will do. That looks too permissive next to a plain reading of the permission
// bits, but it is exactly what Memory::has_permission grants a data_read, where write and execute
// each imply read. The two are equivalent today and have to stay that way: tightening the JIT
// alone would make it fault where the interpreter does not, and loosening the interpreter alone
// would hand the JIT a page it should have refused.
//
// Write-only is the case that separates the two rules, and PUSH is how a slot for such a page gets
// warmed in the first place, being a write with no accompanying read.
TEST(KuberaJit, AWarmWriteOnlyPageReadsTheSameWayItDoesInTheInterpreter) {
  constexpr std::uint64_t kDataBase = 0x2000;
  constexpr auto kWriteOnly = static_cast<seven::MemoryPermissionMask>(seven::MemoryPermission::write);
  constexpr std::uint64_t kSeeded = 0x0123'4567'89AB'CDEFull;
  const std::vector<std::uint8_t> read_bytes = {0x48, 0x03, 0x43, 0x08};  // add rax, [rbx+8]

  seven::CpuState interp_state = seed_state();
  {
    seven::Memory memory{};
    memory.map(kBase, 0x1000);
    ASSERT_TRUE(memory.write(kBase, read_bytes.data(), read_bytes.size()));
    memory.map(kDataBase, 0x1000, kWriteOnly);
    std::memcpy(memory.page_data(kDataBase / seven::Memory::kPageSize) + 8, &kSeeded, sizeof(kSeeded));
    interp_state.gpr[3] = kDataBase;
    interp_state.gpr[0] = 0;
    seven::Executor executor{};
    (void)executor.run(interp_state, memory, 1);
  }

  seven::Memory memory{};
  memory.map(kDataBase, 0x1000, kWriteOnly);
  std::memcpy(memory.page_data(kDataBase / seven::Memory::kPageSize) + 8, &kSeeded, sizeof(kSeeded));

  // push rax, to warm the slot for a page no read has ever touched.
  {
    const std::vector<std::uint8_t> push_bytes = {0x50};
    const auto instrs = decode_all(push_bytes);
    std::vector<const iced_x86::Instruction*> ptrs;
    std::vector<std::uint64_t> masks;
    liveness_for(instrs, ptrs, masks);
    seven_jit::BlockCompiler compiler;
    const auto compiled = compiler.compile(ptrs, masks);
    ASSERT_TRUE(compiled.has_value());
    seven::CpuState state = seed_state();
    state.gpr[4] = kDataBase + 0x100;  // rsp, so the push lands inside the write-only page
    ASSERT_FALSE(compiled->run(state, memory).fault_address.has_value())
        << "a push to a write-only page is allowed";
  }
  const auto& slot = memory.jit_tlb[(kDataBase / seven::Memory::kPageSize) & (seven::Memory::kJitTlbSize - 1)];
  ASSERT_EQ(slot.guest_page, kDataBase / seven::Memory::kPageSize) << "the push did not warm the slot";
  ASSERT_EQ(slot.permissions, kWriteOnly);

  const auto instrs = decode_all(read_bytes);
  std::vector<const iced_x86::Instruction*> ptrs;
  std::vector<std::uint64_t> masks;
  liveness_for(instrs, ptrs, masks);
  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(ptrs, masks);
  ASSERT_TRUE(compiled.has_value());
  seven::CpuState jit_state = seed_state();
  jit_state.gpr[3] = kDataBase;
  jit_state.gpr[0] = 0;
  const auto result = compiled->run(jit_state, memory);

  EXPECT_EQ(jit_state.gpr[0], interp_state.gpr[0])
      << "the warm fast path and the interpreter disagree about a write-only page";
  EXPECT_EQ(result.fault_address.has_value(), interp_state.gpr[0] == 0)
      << "one of them faulted and the other did not";
}

// The mirror image, and the one that actually bites. A read-only page gets its slot warmed by a
// load, which caches permissions that do not include write. Every later store to that page has to
// keep failing the fast path's write gate and fall through to the slow path that refuses it.
//
// Unlike the read gate, this one cannot be checked by tightening it: a fast path that declines an
// access simply defers to the slow path, which reaches the same answer. It is the loosening
// direction that matters, and a loosened write gate here is a direct write through a cached host
// pointer to a page the guest was told it may not write.
TEST(KuberaJit, AWarmReadOnlyPageStillRefusesAStore) {
  constexpr std::uint64_t kDataBase = 0x2000;
  constexpr auto kReadOnly = static_cast<seven::MemoryPermissionMask>(seven::MemoryPermission::read);
  constexpr std::uint64_t kOriginal = 0x1122'3344'5566'7788ull;

  // add [rbx+0x10], rax -- reads the target and then stores to it, so one block both warms the
  // slot and attempts the store the warm slot must not permit.
  const std::vector<std::uint8_t> bytes = {0x48, 0x01, 0x43, 0x10};
  const auto instrs = decode_all(bytes);
  std::vector<const iced_x86::Instruction*> ptrs;
  std::vector<std::uint64_t> masks;
  liveness_for(instrs, ptrs, masks);
  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(ptrs, masks);
  ASSERT_TRUE(compiled.has_value());
  ASSERT_EQ(compiled->instructions_compiled(), 1u);

  seven::Memory memory{};
  memory.map(kDataBase, 0x1000, kReadOnly);
  auto* page = memory.page_data(kDataBase / seven::Memory::kPageSize);
  std::memcpy(page + 0x10, &kOriginal, sizeof(kOriginal));

  const auto stored = [&]() {
    std::uint64_t value = 0;
    std::memcpy(&value, page + 0x10, sizeof(value));
    return value;
  };
  const auto attempt_store = [&]() {
    seven::CpuState state = seed_state();
    state.gpr[3] = kDataBase;
    state.gpr[0] = 0x1111'1111'1111'1111ull;
    return compiled->run(state, memory);
  };

  // First pass: the load misses, warms the slot, and the store is refused.
  EXPECT_TRUE(attempt_store().fault_address.has_value());
  const auto& slot = memory.jit_tlb[(kDataBase / seven::Memory::kPageSize) & (seven::Memory::kJitTlbSize - 1)];
  ASSERT_EQ(slot.guest_page, kDataBase / seven::Memory::kPageSize) << "the load did not warm the slot";
  ASSERT_EQ(slot.permissions, kReadOnly);
  EXPECT_EQ(stored(), kOriginal);

  // Second pass, now with the load taking the fast path: the store must still be refused.
  const auto hits_before = memory.jit_fast_path_hits;
  EXPECT_TRUE(attempt_store().fault_address.has_value());
  EXPECT_GT(memory.jit_fast_path_hits, hits_before) << "the fast path never engaged, nothing proven";
  EXPECT_EQ(stored(), kOriginal) << "compiled code stored into a read-only page";
}

// The emitted store is only eligible on a page that is not executable: a write to an executable
// page has to go down the slow path, because that is where Memory::write moves the code epoch and
// so where a self-modifying store gets a chance to invalidate a cached block.
//
// PUSH is the instruction that can tell this apart. It writes and reads nothing, so the change in
// jit_fast_path_hits across one is attributable to the store alone -- an ordinary read-modify-write
// would have its load counted too and prove nothing about which half engaged.
TEST(KuberaJit, TheEmittedStoreIsUsedOnDataPagesAndNeverOnExecutableOnes) {
  const std::vector<std::uint8_t> bytes = {0x50};  // push rax
  const auto instrs = decode_all(bytes);
  std::vector<const iced_x86::Instruction*> ptrs;
  std::vector<std::uint64_t> masks;
  liveness_for(instrs, ptrs, masks);
  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(ptrs, masks);
  ASSERT_TRUE(compiled.has_value());
  ASSERT_EQ(compiled->instructions_compiled(), 1u);

  constexpr std::uint64_t kStackBase = 0x2000;

  const auto hits_from_two_pushes = [&](seven::MemoryPermissionMask permissions) {
    seven::Memory memory{};
    memory.map(kStackBase, 0x1000, permissions);
    for (int i = 0; i < 2; ++i) {
      seven::CpuState state = seed_state();
      state.gpr[4] = kStackBase + 0x100;  // rsp
      EXPECT_FALSE(compiled->run(state, memory).fault_address.has_value());
    }
    return memory.jit_fast_path_hits;
  };

  EXPECT_GT(hits_from_two_pushes(seven::kMemoryPermissionReadWrite), 0u)
      << "the emitted store never engaged on a plain data page";
  EXPECT_EQ(hits_from_two_pushes(seven::kMemoryPermissionAll), 0u)
      << "a store to an executable page took the fast path, so it could not have moved the code epoch";
}

// seven_core's handlers commit flags before attempting a write-back, so an instruction that faults
// on its store still leaves its flags behind. The instruction that would have overwritten them
// never runs, which makes that write observable and therefore live -- but flag liveness used to
// decide it was dead, because the fault-capable case only protected writes made EARLIER in the
// block, not the faulting instruction's own.
//
// Found by the fault-agreement fuzz lane. xor writes the flags, sar would overwrite them, and the
// xor's store into a read-only page means it never gets there.
TEST(KuberaJit, AFaultingStoreStillLeavesItsFlagsBehind) {
  const std::vector<std::uint8_t> bytes = {0x31, 0x55, 0x26, 0x48, 0xD1, 0xFF};  // xor [rbp+0x26],edx; sar rdi,1
  constexpr std::uint64_t kReadOnlyBase = 0x2000;
  constexpr auto kReadOnly = static_cast<seven::MemoryPermissionMask>(seven::MemoryPermission::read);

  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 2u);
  std::vector<const iced_x86::Instruction*> ptrs;
  std::vector<std::uint64_t> masks;
  liveness_for(instrs, ptrs, masks);
  EXPECT_EQ(masks[0], 0u) << "a store that can fault must keep its own flag write";

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(ptrs, masks);
  ASSERT_TRUE(compiled.has_value());

  seven::Memory jit_memory{};
  jit_memory.map(kReadOnlyBase, 0x1000, kReadOnly);
  seven::CpuState jit_state = seed_state();
  jit_state.gpr[5] = kReadOnlyBase;  // rbp
  jit_state.rflags = 0x202;
  const auto jit_result = compiled->run(jit_state, jit_memory);
  ASSERT_TRUE(jit_result.fault_address.has_value());
  ASSERT_EQ(jit_result.instructions_completed, 0u);

  seven::Memory interp_memory{};
  interp_memory.map(kBase, 0x1000);
  ASSERT_TRUE(interp_memory.write(kBase, bytes.data(), bytes.size()));
  interp_memory.map(kReadOnlyBase, 0x1000, kReadOnly);
  seven::CpuState interp_state = seed_state();
  interp_state.gpr[5] = kReadOnlyBase;
  interp_state.rflags = 0x202;
  seven::Executor executor{};
  const auto interp_result = executor.run(interp_state, interp_memory, instrs.size());
  ASSERT_NE(interp_result.reason, seven::StopReason::execution_limit);

  EXPECT_EQ(jit_state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask)
      << "compiled code and the interpreter disagree about the flags a faulting store leaves";
}

// An invalid opcode is not an ordinary unsupported instruction. The interpreter routes it through
// the trap hooks first, with TrapKind::invalid_opcode, and a hook is allowed to answer "handled" --
// which is how an embedder emulates an instruction the core does not implement, and how it polices
// the ones it does not want run.
//
// Trap hooks deliberately do NOT disable the JIT. block_liveness_eligible says so outright, and
// justifies it by saying trap-kind instructions are always block-terminal. That holds for the
// instructions in trap_kind_for_code, which classify_callout declines through is_trap_instruction.
// It does not hold for Code::INVALID, whose trap is dispatched from its own branch in step_impl and
// which is not in that table -- so the callout bridge inlined it, called the handler directly, and
// the embedder's hook never ran.
TEST(KuberaJit, AnInvalidOpcodeStillReachesTheTrapHook) {
  // add eax, ecx ; (48 8F EF = pop with an invalid /5 extension) ; add eax, ecx
  const std::vector<std::uint8_t> bytes = {0x01, 0xC8, 0x48, 0x8F, 0xEF, 0x01, 0xC8};

  seven::Memory memory{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));

  seven::CpuState state = seed_state();
  seven_jit::JitExecutor jit_executor;

  int hook_calls = 0;
  const auto id = jit_executor.interpreter().add_trap_hook(
      seven::TrapKind::invalid_opcode, [&](seven::TrapHookContext&) {
        ++hook_calls;
        // "handled" means the embedder emulated it: skip the instruction and keep going.
        return seven::TrapHookResult{seven::TrapHookAction::handled, std::nullopt};
      });
  ASSERT_NE(id, 0u);

  const auto result = jit_executor.run(state, memory, 3);

  // The plain interpreter is the oracle for what "handled" then does. Where execution resumes
  // depends on the length iced reports for an invalid encoding, which is its business, not this
  // test's -- the only claim being made here is that the JIT does whatever the interpreter does.
  seven::Memory interp_memory{};
  interp_memory.map(kBase, 0x1000);
  ASSERT_TRUE(interp_memory.write(kBase, bytes.data(), bytes.size()));
  seven::CpuState interp_state = seed_state();
  seven::Executor interpreter{};
  int interp_hook_calls = 0;
  const auto interp_id = interpreter.add_trap_hook(
      seven::TrapKind::invalid_opcode, [&](seven::TrapHookContext&) {
        ++interp_hook_calls;
        return seven::TrapHookResult{seven::TrapHookAction::handled, std::nullopt};
      });
  ASSERT_NE(interp_id, 0u);
  const auto interp_result = interpreter.run(interp_state, interp_memory, 3);

  EXPECT_EQ(hook_calls, interp_hook_calls)
      << "the embedder's invalid-opcode hook did not run the same number of times under the JIT";
  EXPECT_GT(interp_hook_calls, 0) << "the interpreter did not reach the hook either, so nothing is proved";
  EXPECT_EQ(static_cast<int>(result.reason), static_cast<int>(interp_result.reason));
  EXPECT_EQ(result.retired, interp_result.retired);
  EXPECT_EQ(state.rip, interp_state.rip);
  EXPECT_EQ(state.gpr, interp_state.gpr);
}

// Everything the compiler accepts, checked against the interpreter one instruction at a time, under
// several different machine states.
//
// The random lanes generate from a fixed pool of forms, so they can only ever cover what that pool
// contains. This walks the encoding space instead: for each candidate it asks the compiler whether
// it takes the instruction, and if so requires a one-instruction compiled block to leave the same
// registers, flags, vector state and memory behind as a single interpreter step. That is the whole
// contract the callout bridge rests on, and it is where an instruction that should never have been
// bridged shows up. Code::INVALID reached the bridge for exactly that reason.
//
// The state is varied because one seeding is not a test of much. The first version of this ran
// everything with rflags at 0x202, which leaves CF clear, so every carry-consuming form (ADC, SBB,
// the rotates through carry, CMOVc, SETc) only ever saw one of its two inputs. The seeds below also
// vary DF and OF, the vector registers, the opmask registers, and MXCSR's flush-to-zero and
// rounding bits.
//
// All three counters are assertions rather than commentary. A version of this that quietly stopped
// accepting instructions, stopped reaching vector forms, or whose seeds all produced identical
// results would otherwise keep passing while covering nothing.
TEST(KuberaJit, EveryAcceptedInstructionMatchesOneInterpreterStep) {
  constexpr std::uint64_t kCode = 0x1000;
  constexpr std::uint64_t kData = 0x40000;
  const std::vector<std::vector<std::uint8_t>> prefixes = {
      {}, {0x0F}, {0x66}, {0x66, 0x0F}, {0xF2}, {0xF2, 0x0F}, {0xF3}, {0xF3, 0x0F},
      {0x48}, {0x48, 0x0F}, {0x4C}, {0x66, 0x48, 0x0F},
      {0x0F, 0x38}, {0x66, 0x0F, 0x38}, {0xF3, 0x0F, 0x38}, {0x0F, 0x3A}, {0x66, 0x0F, 0x3A},
      {0xC5, 0xF8}, {0xC5, 0xF9}, {0xC5, 0xFA}, {0xC5, 0xFB}, {0xC5, 0xFD},
      {0xC4, 0xE1, 0x79}, {0xC4, 0xE2, 0x7D}, {0xC4, 0xE3, 0x79},
      {0x62, 0xF1, 0x7C, 0x08}, {0x62, 0xF1, 0xFD, 0x48}, {0x62, 0xF2, 0x7D, 0x08},
      {0xF3, 0x48}, {0xF2, 0x48},
  };
  const std::uint8_t modrms[] = {0x00, 0x05, 0x45, 0x08, 0xC0, 0xC1, 0xD1, 0xEF};
  const std::uint64_t rflag_seeds[] = {0x202, 0x2C5, 0xAD7, 0x8D5};
  constexpr int kSeeds = 4;

  int accepted = 0;
  int accepted_vector = 0;
  int seed_sensitive = 0;
  for (const auto& prefix : prefixes) {
    for (unsigned opcode = 0; opcode < 256; ++opcode) {
      for (const auto modrm : modrms) {
        std::vector<std::uint8_t> bytes = prefix;
        bytes.push_back(static_cast<std::uint8_t>(opcode));
        bytes.push_back(modrm);
        for (int i = 0; i < 8; ++i) bytes.push_back(0x11);

        iced_x86::Decoder probe(64, std::span<const std::uint8_t>(bytes.data(), bytes.size()), kCode);
        const auto decoded = probe.decode();
        if (!decoded.has_value() || decoded.value().code() == iced_x86::Code::INVALID) continue;
        bytes.resize(decoded.value().length());

        const auto instrs = decode_all(bytes);
        if (instrs.size() != 1) continue;
        std::vector<const iced_x86::Instruction*> ptrs;
        std::vector<std::uint64_t> masks;
        liveness_for(instrs, ptrs, masks);
        seven_jit::BlockCompiler compiler;
        const auto compiled = compiler.compile(ptrs, masks);
        if (!compiled.has_value() || compiled->instructions_compiled() != 1) continue;
        ++accepted;
        for (std::uint32_t oi = 0; oi < instrs[0].op_count(); ++oi) {
          if (instrs[0].op_kind(oi) == iced_x86::OpKind::REGISTER) {
            const auto r = static_cast<int>(instrs[0].op_register(oi));
            if (r >= 77 && r <= 172) { ++accepted_vector; break; }  // XMM0 through ZMM31
          }
        }

        std::array<std::uint64_t, kSeeds> interp_fingerprint{};
        for (int seed = 0; seed < kSeeds; ++seed) {
          const auto prepare = [&](seven::Memory& memory, seven::CpuState& state) {
            memory.map(kCode, 0x1000, seven::kMemoryPermissionAll);
            memory.write(kCode, bytes.data(), bytes.size());
            memory.map(kData, 0x4000, seven::kMemoryPermissionReadWrite);
            state = seed_state();
            state.rip = kCode;
            // Every base register points somewhere mapped, so a memory operand reaches the
            // interesting part of a handler instead of bailing out on a fault.
            for (int i = 0; i < 16; ++i) state.gpr[i] = kData + 0x800;
            state.gpr[1] = (seed & 1) ? 3 : 0;  // rcx, small so any counted form terminates
            state.rflags = rflag_seeds[seed];
            state.mxcsr = (seed == 3) ? 0x9FC0 : 0x1F80;
            for (int v = 0; v < 32; ++v) {
              state.vectors[v].value = (seed == 2) ? seven::SimdUint(~std::uint64_t{0})
                                                   : seven::SimdUint(static_cast<std::uint64_t>(seed + 1));
            }
            for (int k = 0; k < 8; ++k) state.opmask[k] = (seed & 2) ? ~std::uint64_t{0} : 0;
          };
          seven::Memory jit_memory{};
          seven::CpuState jit_state{};
          prepare(jit_memory, jit_state);
          const auto jit_result = compiled->run(jit_state, jit_memory);

          seven::Memory interp_memory{};
          seven::CpuState interp_state{};
          prepare(interp_memory, interp_state);
          seven::Executor interpreter{};
          const auto interp_result = interpreter.step(interp_state, interp_memory);

          std::string label = "seed " + std::to_string(seed) + ", code " +
                              std::to_string(static_cast<int>(instrs[0].code())) + ", bytes";
          for (const auto b : bytes) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), " %02x", static_cast<unsigned>(b));
            label += buf;
          }

          ASSERT_EQ(jit_result.instructions_completed == 0,
                    interp_result.reason != seven::StopReason::none)
              << "one engine faulted and the other did not: " << label;
          ASSERT_EQ(jit_state.gpr, interp_state.gpr) << "registers differ: " << label;
          ASSERT_EQ(jit_state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask)
              << "flags differ: " << label;
          for (std::size_t v = 0; v < 32; ++v) {
            ASSERT_TRUE(jit_state.vectors[v].value == interp_state.vectors[v].value)
                << "vector " << v << " differs: " << label;
          }
          std::array<std::uint8_t, 0x1000> jit_data{};
          std::array<std::uint8_t, 0x1000> interp_data{};
          ASSERT_TRUE(jit_memory.read(kData + 0x400, jit_data.data(), jit_data.size()));
          ASSERT_TRUE(interp_memory.read(kData + 0x400, interp_data.data(), interp_data.size()));
          ASSERT_EQ(jit_data, interp_data) << "memory differs: " << label;

          std::uint64_t fingerprint = interp_state.rflags & kAluStatusFlagsMask;
          for (const auto g : interp_state.gpr) fingerprint = fingerprint * 1099511628211ull + g;
          for (std::size_t v = 0; v < 32; ++v) {
            fingerprint = fingerprint * 1099511628211ull +
                          static_cast<std::uint64_t>(interp_state.vectors[v].value);
          }
          interp_fingerprint[static_cast<std::size_t>(seed)] = fingerprint;
        }
        if (interp_fingerprint[0] != interp_fingerprint[1] ||
            interp_fingerprint[0] != interp_fingerprint[2] ||
            interp_fingerprint[0] != interp_fingerprint[3]) {
          ++seed_sensitive;
        }
      }
    }
  }

  EXPECT_GT(accepted, 10000) << "the sweep stopped accepting instructions, so it covers nothing";
  EXPECT_GT(accepted_vector, 1000)
      << "no vector instructions were accepted, so the bridge's SIMD path went unchecked";
  EXPECT_GT(seed_sensitive, 1000)
      << "the seeds all produced the same result, so varying the machine state tested nothing";
}

// The string instructions are declined outright rather than compiled or bridged, and that is
// load-bearing. A rep-prefixed form yields back to its caller every few thousand iterations with rip
// still pointing at itself, which a compiled block has no way to represent: it would carry on into
// the instructions after it with the string op unfinished. can_fault is what keeps them away from
// the bridge today. This fails if that ever stops being true.
TEST(KuberaJit, StringInstructionsAreNeverCompiled) {
  const struct Case { const char* name; std::vector<std::uint8_t> bytes; } cases[] = {
      {"movsb", {0xA4}}, {"rep movsb", {0xF3, 0xA4}}, {"movsq", {0x48, 0xA5}},
      {"rep movsq", {0xF3, 0x48, 0xA5}}, {"stosb", {0xAA}}, {"rep stosb", {0xF3, 0xAA}},
      {"lodsb", {0xAC}}, {"scasb", {0xAE}}, {"repe scasb", {0xF3, 0xAE}}, {"cmpsb", {0xA6}},
      {"maskmovdqu", {0x66, 0x0F, 0xF7, 0xC1}},
  };
  for (const auto& c : cases) {
    const auto instrs = decode_all(c.bytes);
    ASSERT_EQ(instrs.size(), 1u) << c.name;
    std::vector<const iced_x86::Instruction*> ptrs;
    std::vector<std::uint64_t> masks;
    liveness_for(instrs, ptrs, masks);
    seven_jit::BlockCompiler compiler;
    const auto compiled = compiler.compile(ptrs, masks);
    EXPECT_FALSE(compiled.has_value() && compiled->instructions_compiled() == 1)
        << c.name << " is being compiled, which the rep-prefixed forms cannot survive";
  }
}

// The sweep above compiles one instruction at a time, and a one-instruction block has every flag
// live on the way out -- so every dead-flags mask it ever handed the compiler was zero, and the
// elision path it exists to enable went completely unexercised.
//
// Elision needs a second instruction to do the covering. This pairs every distinct Code the
// compiler accepts with a few that overwrite all the ALU flags without reading one, which is the
// shape that lets liveness call the first instruction's flag write dead, and runs each pair against
// both a writable and a read-only data page. The read-only half is the interesting one: a covered
// write whose instruction faults is a write the guest still sees, because the covering instruction
// never runs. Reverting the fix for that in seven_core makes this fail across hundreds of forms.
TEST(KuberaJit, AcceptedInstructionPairsMatchTheInterpreterWithFlagsElided) {
  constexpr std::uint64_t kCode = 0x1000;
  constexpr std::uint64_t kData = 0x40000;
  const std::vector<std::vector<std::uint8_t>> prefixes = {
      {}, {0x0F}, {0x66}, {0x66, 0x0F}, {0xF2}, {0xF2, 0x0F}, {0xF3}, {0xF3, 0x0F},
      {0x48}, {0x48, 0x0F}, {0x4C}, {0x66, 0x48, 0x0F},
      {0x0F, 0x38}, {0x66, 0x0F, 0x38}, {0x0F, 0x3A}, {0x66, 0x0F, 0x3A},
      {0xC5, 0xF9}, {0xC5, 0xFD}, {0xC4, 0xE2, 0x7D}, {0x62, 0xF1, 0x7C, 0x08},
  };
  const std::uint8_t modrms[] = {0x00, 0x05, 0x45, 0x08, 0xC0, 0xC1, 0xD1, 0xEF};

  // One representative encoding per distinct Code the compiler accepts.
  std::vector<std::vector<std::uint8_t>> reps;
  std::vector<int> seen_codes;
  for (const auto& prefix : prefixes) {
    for (unsigned opcode = 0; opcode < 256; ++opcode) {
      for (const auto modrm : modrms) {
        std::vector<std::uint8_t> bytes = prefix;
        bytes.push_back(static_cast<std::uint8_t>(opcode));
        bytes.push_back(modrm);
        for (int i = 0; i < 8; ++i) bytes.push_back(0x11);
        iced_x86::Decoder probe(64, std::span<const std::uint8_t>(bytes.data(), bytes.size()), kCode);
        const auto decoded = probe.decode();
        if (!decoded.has_value() || decoded.value().code() == iced_x86::Code::INVALID) continue;
        bytes.resize(decoded.value().length());
        const int code = static_cast<int>(decoded.value().code());
        if (std::find(seen_codes.begin(), seen_codes.end(), code) != seen_codes.end()) continue;
        const auto one = decode_all(bytes);
        if (one.size() != 1) continue;
        std::vector<const iced_x86::Instruction*> single_ptrs;
        std::vector<std::uint64_t> single_masks;
        liveness_for(one, single_ptrs, single_masks);
        seven_jit::BlockCompiler single_compiler;
        const auto single = single_compiler.compile(single_ptrs, single_masks);
        if (!single.has_value() || single->instructions_compiled() != 1) continue;
        seen_codes.push_back(code);
        reps.push_back(bytes);
      }
    }
  }

  const std::vector<std::vector<std::uint8_t>> covers = {
      {0x48, 0x01, 0xC8},  // add rax, rcx
      {0x48, 0x39, 0xC8},  // cmp rax, rcx
      {0x48, 0xD1, 0xFF},  // sar rdi, 1
      {0x48, 0x85, 0xC0},  // test rax, rax
  };

  int pairs = 0;
  int elided = 0;
  for (const auto& rep : reps) {
    for (const auto& cover : covers) {
      for (int read_only = 0; read_only < 2; ++read_only) {
        std::vector<std::uint8_t> bytes = rep;
        bytes.insert(bytes.end(), cover.begin(), cover.end());
        const auto instrs = decode_all(bytes);
        if (instrs.size() != 2) continue;
        std::vector<const iced_x86::Instruction*> ptrs;
        std::vector<std::uint64_t> masks;
        liveness_for(instrs, ptrs, masks);
        seven_jit::BlockCompiler compiler;
        const auto compiled = compiler.compile(ptrs, masks);
        if (!compiled.has_value() || compiled->instructions_compiled() != 2) continue;
        ++pairs;
        if (masks[0] != 0) ++elided;

        const auto prepare = [&](seven::Memory& memory, seven::CpuState& state) {
          memory.map(kCode, 0x1000, seven::kMemoryPermissionAll);
          memory.write(kCode, bytes.data(), bytes.size());
          memory.map(kData, 0x4000,
                     read_only ? static_cast<seven::MemoryPermissionMask>(seven::MemoryPermission::read)
                               : seven::kMemoryPermissionReadWrite);
          state = seed_state();
          state.rip = kCode;
          for (int i = 0; i < 16; ++i) state.gpr[i] = kData + 0x800;
          state.gpr[1] = 3;
          state.rflags = 0x202;
          state.mxcsr = 0x1F80;
        };
        seven::Memory jit_memory{};
        seven::CpuState jit_state{};
        prepare(jit_memory, jit_state);
        const auto jit_result = compiled->run(jit_state, jit_memory);

        seven::Memory interp_memory{};
        seven::CpuState interp_state{};
        prepare(interp_memory, interp_state);
        seven::Executor interpreter{};
        const auto interp_result = interpreter.run(interp_state, interp_memory, 2);

        std::string label = "read_only=" + std::to_string(read_only) + ", bytes";
        for (const auto b : bytes) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), " %02x", static_cast<unsigned>(b));
          label += buf;
        }

        ASSERT_EQ(jit_result.instructions_completed, interp_result.retired)
            << "engines stopped at different instructions: " << label;
        ASSERT_EQ(jit_state.gpr, interp_state.gpr) << "registers differ: " << label;
        ASSERT_EQ(jit_state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask)
            << "flags differ: " << label;
        for (std::size_t v = 0; v < 32; ++v) {
          ASSERT_TRUE(jit_state.vectors[v].value == interp_state.vectors[v].value)
              << "vector " << v << " differs: " << label;
        }
      }
    }
  }

  EXPECT_GT(pairs, 5000) << "almost no pairs compiled, so this covers nothing";
  EXPECT_GT(elided, 500)
      << "no pair ever had a flag write elided, so the path this test exists for went unexercised";
}

// Memory operands placed hard against a page boundary.
//
// This is the one place in the compiler where guest-controlled arithmetic turns into a host
// pointer. The emitted fast path takes the low twelve bits of the address and requires them to
// leave room for the whole access before the page ends; anything else has to fall through to the
// trampoline, which knows how to split an access across two pages. If that reservation is ever
// wrong, the emitted store writes past the end of PageEntry::data and into whatever the allocator
// put next to it.
//
// Every accepted memory-operand form is run with its operand starting 1, 2, 3 ... 64 bytes before
// the end of a page, against a next page that is unmapped, writable, or read-only. Widening the
// check to stop reserving room for the width makes POP [rbp+disp8] complete in compiled code while
// the interpreter faults, which is that write past the end of the page happening and being reported
// as success.
TEST(KuberaJit, MemoryOperandsAtAPageBoundaryMatchTheInterpreter) {
  constexpr std::uint64_t kCode = 0x1000;
  constexpr std::uint64_t kData = 0x40000;
  constexpr std::uint64_t kNext = kData + 0x1000;
  const std::vector<std::vector<std::uint8_t>> prefixes = {
      {}, {0x0F}, {0x66}, {0x66, 0x0F}, {0xF2}, {0xF2, 0x0F}, {0xF3}, {0xF3, 0x0F},
      {0x48}, {0x48, 0x0F}, {0x66, 0x48, 0x0F}, {0x0F, 0x38}, {0x66, 0x0F, 0x38},
      {0x0F, 0x3A}, {0x66, 0x0F, 0x3A}, {0xC5, 0xF9}, {0xC5, 0xFD},
      {0xC4, 0xE2, 0x7D}, {0x62, 0xF1, 0x7C, 0x08}, {0x62, 0xF1, 0xFD, 0x48},
  };
  // mod=00 rm=000 addresses through rax with no displacement; 0x45 is [rbp+disp8], where the
  // displacement is the 0x11 filler byte below. Both are made to land on the same address.
  const std::uint8_t modrms[] = {0x00, 0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x38, 0x45};

  std::vector<std::vector<std::uint8_t>> reps;
  std::vector<int> seen;
  for (const auto& prefix : prefixes) {
    for (unsigned opcode = 0; opcode < 256; ++opcode) {
      for (const auto modrm : modrms) {
        std::vector<std::uint8_t> bytes = prefix;
        bytes.push_back(static_cast<std::uint8_t>(opcode));
        bytes.push_back(modrm);
        for (int i = 0; i < 8; ++i) bytes.push_back(0x11);
        iced_x86::Decoder probe(64, std::span<const std::uint8_t>(bytes.data(), bytes.size()), kCode);
        const auto decoded = probe.decode();
        if (!decoded.has_value() || decoded.value().code() == iced_x86::Code::INVALID) continue;
        bytes.resize(decoded.value().length());
        bool has_memory = false;
        for (std::uint32_t i = 0; i < decoded.value().op_count(); ++i) {
          if (decoded.value().op_kind(i) == iced_x86::OpKind::MEMORY) has_memory = true;
        }
        if (!has_memory) continue;
        const int code = static_cast<int>(decoded.value().code());
        if (std::find(seen.begin(), seen.end(), code) != seen.end()) continue;
        const auto one = decode_all(bytes);
        if (one.size() != 1) continue;
        std::vector<const iced_x86::Instruction*> single_ptrs;
        std::vector<std::uint64_t> single_masks;
        liveness_for(one, single_ptrs, single_masks);
        seven_jit::BlockCompiler single_compiler;
        const auto single = single_compiler.compile(single_ptrs, single_masks);
        if (!single.has_value() || single->instructions_compiled() != 1) continue;
        seen.push_back(code);
        reps.push_back(bytes);
      }
    }
  }

  const int tail_offsets[] = {1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 32, 64};
  int runs = 0;
  int faulted_at_edge = 0;
  for (const auto& rep : reps) {
    const auto instrs = decode_all(rep);
    if (instrs.size() != 1) continue;
    std::vector<const iced_x86::Instruction*> ptrs;
    std::vector<std::uint64_t> masks;
    liveness_for(instrs, ptrs, masks);
    seven_jit::BlockCompiler compiler;
    const auto compiled = compiler.compile(ptrs, masks);
    if (!compiled.has_value() || compiled->instructions_compiled() != 1) continue;

    for (const int tail : tail_offsets) {
      for (int next_state = 0; next_state < 3; ++next_state) {
        const std::uint64_t addr = kData + 0x1000 - static_cast<std::uint64_t>(tail);
        const auto prepare = [&](seven::Memory& memory, seven::CpuState& state) {
          memory.map(kCode, 0x1000, seven::kMemoryPermissionAll);
          memory.write(kCode, rep.data(), rep.size());
          memory.map(kData, 0x1000, seven::kMemoryPermissionReadWrite);
          if (next_state == 1) memory.map(kNext, 0x1000, seven::kMemoryPermissionReadWrite);
          if (next_state == 2) {
            memory.map(kNext, 0x1000,
                       static_cast<seven::MemoryPermissionMask>(seven::MemoryPermission::read));
          }
          state = seed_state();
          state.rip = kCode;
          for (int i = 0; i < 16; ++i) state.gpr[i] = addr;
          state.gpr[5] = addr - 0x11;  // rbp, so rbp+0x11 lands on the same address
          state.gpr[1] = 3;
          state.rflags = 0x202;
          state.mxcsr = 0x1F80;
          for (int v = 0; v < 32; ++v) state.vectors[v].value = seven::SimdUint(0x1122334455667788ull);
        };
        ++runs;

        seven::Memory jit_memory{};
        seven::CpuState jit_state{};
        prepare(jit_memory, jit_state);
        const auto jit_result = compiled->run(jit_state, jit_memory);

        seven::Memory interp_memory{};
        seven::CpuState interp_state{};
        prepare(interp_memory, interp_state);
        seven::Executor interpreter{};
        const auto interp_result = interpreter.step(interp_state, interp_memory);
        if (jit_result.instructions_completed == 0 && next_state == 0) ++faulted_at_edge;

        std::string label = "tail " + std::to_string(tail) + ", next_page " +
                            std::to_string(next_state) + ", code " +
                            std::to_string(static_cast<int>(instrs[0].code())) + ", bytes";
        for (const auto b : rep) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), " %02x", static_cast<unsigned>(b));
          label += buf;
        }

        ASSERT_EQ(jit_result.instructions_completed == 0,
                  interp_result.reason != seven::StopReason::none)
            << "one engine faulted at the boundary and the other did not: " << label;
        ASSERT_EQ(jit_state.gpr, interp_state.gpr) << "registers differ: " << label;
        ASSERT_EQ(jit_state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask)
            << "flags differ: " << label;
        for (std::size_t v = 0; v < 32; ++v) {
          ASSERT_TRUE(jit_state.vectors[v].value == interp_state.vectors[v].value)
              << "vector " << v << " differs: " << label;
        }
        std::array<std::uint8_t, 0x1000> jit_page{};
        std::array<std::uint8_t, 0x1000> interp_page{};
        ASSERT_TRUE(jit_memory.read(kData, jit_page.data(), jit_page.size()));
        ASSERT_TRUE(interp_memory.read(kData, interp_page.data(), interp_page.size()));
        ASSERT_EQ(jit_page, interp_page) << "the page differs: " << label;
        if (next_state != 0) {
          ASSERT_TRUE(jit_memory.read(kNext, jit_page.data(), jit_page.size()));
          ASSERT_TRUE(interp_memory.read(kNext, interp_page.data(), interp_page.size()));
          ASSERT_EQ(jit_page, interp_page) << "the spilled-into page differs: " << label;
        }
      }
    }
  }

  EXPECT_GT(runs, 1000) << "no boundary placements ran, so this covers nothing";
  EXPECT_GT(faulted_at_edge, 100)
      << "nothing ever ran off the end of the page, so the reservation went unexercised";
}

// A device must not be able to tell whether the JIT is switched on.
//
// compile_at fetches up to 256 bytes at rip so it has something to decode a whole block from, which
// is fine against ordinary memory and not fine against a device. The interpreter fetches what the
// next instruction needs, fifteen bytes at a time. With rip pointing into an mmio region the JIT
// issued a single 256-byte read where the interpreter issued fifteen, and asked for 813 bytes over
// the same three instructions where the interpreter asked for 45.
//
// Nothing about that is speculative from the device side. A status register that clears when read,
// or a FIFO that pops, sees a real read; the guest gets to perform it by pointing rip at the device
// and nothing else. block_liveness_eligible gates the JIT on access hooks but not on mmio regions,
// so an embedder with a device model could not opt out either.
TEST(KuberaJit, TheJitDoesNotReadADeviceTheInterpreterWouldNotHaveRead) {
  constexpr std::uint64_t kMmio = 0x50000;
  const std::vector<std::uint8_t> code = {0x48, 0x01, 0xC8, 0x48, 0x01, 0xC8, 0x48, 0x01, 0xC8};

  const auto install = [&](seven::Memory& memory, std::vector<std::size_t>& sizes) {
    const auto id = memory.map_mmio(
        kMmio, 0x1000,
        [&, code](std::uint64_t offset, void* dst, std::size_t size) {
          sizes.push_back(size);
          std::memset(dst, 0x90, size);
          for (std::size_t i = 0; i < size && offset + i < code.size(); ++i) {
            static_cast<std::uint8_t*>(dst)[i] = code[static_cast<std::size_t>(offset + i)];
          }
          return true;
        },
        [](std::uint64_t, const void*, std::size_t) { return true; });
    EXPECT_NE(id, 0u);
  };
  const auto seed = [](seven::CpuState& state) {
    state = seven::CpuState{};
    state.mode = seven::ExecutionMode::long64;
    state.rip = kMmio;
    state.gpr[4] = 0x30000;
  };

  std::vector<std::size_t> jit_reads;
  seven::Memory jit_memory{};
  install(jit_memory, jit_reads);
  seven::CpuState jit_state{};
  seed(jit_state);
  seven_jit::JitExecutor jit_executor;
  const auto jit_result = jit_executor.run(jit_state, jit_memory, 3);

  std::vector<std::size_t> interp_reads;
  seven::Memory interp_memory{};
  install(interp_memory, interp_reads);
  seven::CpuState interp_state{};
  seed(interp_state);
  seven::Executor interpreter{};
  const auto interp_result = interpreter.run(interp_state, interp_memory, 3);

  EXPECT_FALSE(interp_reads.empty()) << "the device was never read, so this proves nothing";
  EXPECT_EQ(jit_reads, interp_reads)
      << "the JIT asked the device for different reads than the interpreter did";
  EXPECT_EQ(static_cast<int>(jit_result.reason), static_cast<int>(interp_result.reason));
  EXPECT_EQ(jit_result.retired, interp_result.retired);
  EXPECT_EQ(jit_state.gpr, interp_state.gpr);
  EXPECT_EQ(jit_state.rip, interp_state.rip);
}

// Every embedder hook has to see the same thing whether or not the JIT is on. The way that is
// arranged is not by making compiled code call hooks -- it is by refusing to compile at all while
// any of them are installed, which block_liveness_eligible decides.
//
// That gate is worth a test rather than a reading, because it is exactly the kind of list that goes
// stale: it already turned out to say nothing about mmio regions, which is how a device ended up
// being read 256 bytes at a time by the block compiler's prefetch. This pins each hook type by
// behaviour -- nothing compiles, and the hook fires exactly as often as it does under the plain
// interpreter -- and pins the negative case too, since a gate that refused everything would satisfy
// the first half while making the JIT pointless.
TEST(KuberaJit, EveryEmbedderHookSeesTheSameRunWithTheJitOn) {
  const std::vector<std::uint8_t> code = {0x48, 0x01, 0xC8, 0x48, 0x01, 0xC8, 0x48, 0x01, 0xC8};
  enum Kind { kNone, kInstruction, kCode, kExecution, kExecutionAddress, kAccess, kCount };
  const char* names[] = {"no hooks", "instruction hook", "code hook",
                         "execution hook", "execution-address hook", "memory access hook"};

  for (int kind = 0; kind < kCount; ++kind) {
    int jit_hits = 0;
    int interp_hits = 0;

    const auto arm = [&](seven::Executor& executor, seven::Memory& memory, int& hits) {
      switch (kind) {
        case kInstruction:
          EXPECT_NE(executor.add_instruction_hook([&](seven::InstructionHookContext&) {
            ++hits;
            return seven::InstructionHookResult{};
          }), 0u);
          break;
        case kCode:
          EXPECT_NE(executor.add_code_hook(iced_x86::Code::ADD_RM64_R64,
                                           [&](seven::InstructionHookContext&) {
                                             ++hits;
                                             return seven::InstructionHookResult{};
                                           }), 0u);
          break;
        case kExecution:
          EXPECT_NE(executor.add_execution_hook([&](std::uint64_t) { ++hits; }), 0u);
          break;
        case kExecutionAddress:
          EXPECT_NE(executor.add_execution_hook(kBase, [&](std::uint64_t) { ++hits; }), 0u);
          break;
        case kAccess:
          EXPECT_NE(memory.add_access_hook([&](const seven::MemoryAccessEvent&) {
            ++hits;
            return true;
          }), 0u);
          break;
        default:
          break;
      }
    };

    seven::Memory jit_memory{};
    jit_memory.map(kBase, 0x1000);
    ASSERT_TRUE(jit_memory.write(kBase, code.data(), code.size()));
    seven::CpuState jit_state = seed_state();
    seven_jit::JitExecutor jit_executor;
    arm(jit_executor.interpreter(), jit_memory, jit_hits);
    const auto jit_result = jit_executor.run(jit_state, jit_memory, 3);

    seven::Memory interp_memory{};
    interp_memory.map(kBase, 0x1000);
    ASSERT_TRUE(interp_memory.write(kBase, code.data(), code.size()));
    seven::CpuState interp_state = seed_state();
    seven::Executor interpreter;
    arm(interpreter, interp_memory, interp_hits);
    const auto interp_result = interpreter.run(interp_state, interp_memory, 3);

    if (kind == kNone) {
      EXPECT_GT(jit_executor.compile_count(), 0u)
          << "the JIT never compiled even with nothing installed, so the cases below prove nothing";
    } else {
      EXPECT_EQ(jit_executor.compile_count(), 0u)
          << names[kind] << " did not take the JIT out of service";
      EXPECT_GT(interp_hits, 0) << names[kind] << " never fired at all, so nothing is being compared";
    }
    EXPECT_EQ(jit_hits, interp_hits) << names[kind] << " fired a different number of times";
    EXPECT_EQ(static_cast<int>(jit_result.reason), static_cast<int>(interp_result.reason)) << names[kind];
    EXPECT_EQ(jit_result.retired, interp_result.retired) << names[kind];
    EXPECT_EQ(jit_state.gpr, interp_state.gpr) << names[kind];
  }
}

// An embedder rebuilding guest memory from inside a device callback, while a compiled block that
// made that very access is still on the stack.
//
// restore_pages frees every PageEntry and builds new ones, so any cached host pointer into the old
// ones dies with them. The compiled block is mid-instruction at that moment: it called the
// trampoline, the trampoline called Memory::read, and the device callback is running underneath
// both. What has to hold afterwards is that the block finishes on the rebuilt memory rather than
// through a pointer to the freed original, and that the second instruction reads the restored
// value rather than a stale one.
TEST(KuberaJit, RebuildingMemoryFromInsideADeviceCallbackLeavesNothingStale) {
  constexpr std::uint64_t kMmio = 0x50000;
  constexpr std::uint64_t kData = 0x2000;
  constexpr std::uint64_t kMarker = 0xAABBCCDD11223344ull;
  // add rax, [rbp+0] then add rax, [rbx+0]. The first operand is the device, the second an
  // ordinary page, so the block spans the callback and keeps going after it.
  const std::vector<std::uint8_t> code = {0x48, 0x03, 0x45, 0x00, 0x48, 0x03, 0x03};

  seven::Memory memory{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, code.data(), code.size()));
  memory.map(kData, 0x1000, seven::kMemoryPermissionReadWrite);
  ASSERT_TRUE(memory.write(kData, kMarker));

  const auto snapshot = memory.snapshot_pages();
  int callback_calls = 0;
  const auto id = memory.map_mmio(
      kMmio, 0x1000,
      [&](std::uint64_t, void* dst, std::size_t size) {
        ++callback_calls;
        std::memset(dst, 0, size);
        memory.restore_pages(snapshot);
        return true;
      },
      [](std::uint64_t, const void*, std::size_t) { return true; });
  ASSERT_NE(id, 0u);

  seven::CpuState state = seed_state();
  state.gpr[5] = kMmio;   // rbp, the device
  state.gpr[3] = kData;   // rbx, an ordinary page
  state.gpr[0] = 0;
  seven_jit::JitExecutor jit;
  const auto result = jit.run(state, memory, 2);

  EXPECT_EQ(callback_calls, 1) << "the callback never ran, so nothing was rebuilt mid-block";
  EXPECT_EQ(static_cast<int>(result.reason), static_cast<int>(seven::StopReason::execution_limit));
  EXPECT_EQ(result.retired, 2u) << "the block did not finish after memory was rebuilt under it";
  EXPECT_EQ(state.gpr[0], kMarker) << "the read after the rebuild did not see the restored page";

  // Why this is safe is worth stating, because it is not "the cache was invalidated in time".
  // Registering any mmio region takes the whole jit_tlb out of service: refresh_jit_tlb_slot
  // declines to populate anything while jit_fast_path_blocked is set, and the emitted fast path
  // re-checks that flag on every access. So in this configuration there is no cached host pointer
  // for the restore to invalidate in the first place.
  //
  // That is asserted rather than described, because checking slot coherence here would pass no
  // matter what -- there are never any slots to be stale, so removing restore_pages own
  // invalidation does not fail this test. The coherence of populated slots across restore_pages is
  // covered by EveryMappingMutatorLeavesTheJitTlbCoherent, where the cache is actually warm.
  EXPECT_TRUE(memory.jit_fast_path_blocked)
      << "an mmio region must keep the fast path out of service for the whole run";
  for (const auto& slot : memory.jit_tlb) {
    EXPECT_EQ(slot.guest_page, ~0ull)
        << "a slot was cached even though a device model is installed";
  }
}

// run() checks jit_bypass_eligible once, on the way into a block. A device callback runs host code
// after that and can install a hook, which the rest of the block would then never fire even though
// the interpreter fires it on the very next instruction. Access hooks were already covered by
// jit_fast_path_blocked; instruction/code/execution hooks had no such path.
TEST(KuberaJit, AHookInstalledFromInsideADeviceCallbackIsNotSkipped) {
  constexpr std::uint64_t kMmio = 0x50000;
  // add eax,[rbx] ; add ecx,edx ; add esi,edi ; hlt -- rbx addresses the device, so the first
  // instruction's operand read runs the callback, and the two adds after it are what the hook has
  // to be seen by. They are plain register ALU ops, so nothing but the block gate decides it.
  const std::vector<std::uint8_t> code = {0x03, 0x03, 0x01, 0xD1, 0x01, 0xFE, 0xF4};

  const auto go = [&](bool use_jit, int& hits, int& device_calls, std::size_t& compiles,
                      seven::ExecutionResult& out, seven::CpuState& st) {
    seven::Memory memory{};
    memory.map(kBase, 0x1000);
    ASSERT_TRUE(memory.write(kBase, code.data(), code.size()));
    seven_jit::JitExecutor jit;
    seven::Executor plain;
    seven::Executor& exec = use_jit ? jit.interpreter() : plain;
    const auto id = memory.map_mmio(
        kMmio, 0x1000,
        [&](std::uint64_t, void* dst, std::size_t size) {
          std::memset(dst, 0, size);
          if (device_calls++ == 0) {
            EXPECT_NE(exec.add_instruction_hook([&](seven::InstructionHookContext&) {
              ++hits;
              return seven::InstructionHookResult{};
            }), 0u);
          }
          return true;
        },
        [](std::uint64_t, const void*, std::size_t) { return true; });
    ASSERT_NE(id, 0u);
    st = seven::CpuState{};
    st.mode = seven::ExecutionMode::long64;
    st.rip = kBase;
    st.rflags = 0x202;
    st.gpr[3] = kMmio;
    st.gpr[4] = 0x30000;
    out = use_jit ? jit.run(st, memory, 64) : plain.run(st, memory, 64);
    compiles = use_jit ? jit.compile_count() : 0;
  };

  int jit_hits = 0;
  int interp_hits = 0;
  int jit_device_calls = 0;
  int interp_device_calls = 0;
  std::size_t jit_compiles = 0;
  std::size_t unused_compiles = 0;
  seven::ExecutionResult jit_result{};
  seven::ExecutionResult interp_result{};
  seven::CpuState jit_state{};
  seven::CpuState interp_state{};
  go(true, jit_hits, jit_device_calls, jit_compiles, jit_result, jit_state);
  go(false, interp_hits, interp_device_calls, unused_compiles, interp_result, interp_state);

  ASSERT_GT(jit_device_calls, 0) << "the device was never read, so the hook was never installed";
  ASSERT_GT(interp_device_calls, 0) << "the device was never read on the interpreter side either";
  ASSERT_GT(jit_compiles, 0u)
      << "the JIT compiled nothing here, so a matching hook count proves nothing";
  ASSERT_GT(interp_hits, 0) << "the hook never fired at all, so there is nothing to compare";
  EXPECT_EQ(jit_hits, interp_hits)
      << "a hook installed from a device callback fired a different number of times under the JIT";
  EXPECT_EQ(static_cast<int>(jit_result.reason), static_cast<int>(interp_result.reason));
  EXPECT_EQ(jit_state.gpr, interp_state.gpr);
  EXPECT_EQ(jit_state.rip, interp_state.rip);
}

// An embedder rewriting guest code from inside the fetch that is compiling it. A passthrough is
// host code serving that read, so a write from there used to land in the page-epoch stamp taken
// afterwards, leaving the block looking fresh forever while replaying bytes that are gone. The
// interpreter is the oracle: both engines have to agree about what the rewrite did.
TEST(KuberaJit, CodeRewrittenDuringTheCompilingFetchDoesNotLeaveAStaleBlock) {
  constexpr std::uint64_t kProg = 0x1000;
  // loop: add rax,rbx ; sub rcx,1 ; jne loop ; hlt   -- the patch turns the add into a sub, so the
  // two engines disagree in the result register unless both see the rewrite.
  const std::vector<std::uint8_t> original = {0x48, 0x01, 0xD8, 0x48, 0x83, 0xE9, 0x01, 0x75, 0xF7, 0xF4};
  const std::vector<std::uint8_t> patched = {0x48, 0x29, 0xD8};  // sub rax, rbx

  const auto go = [&](bool use_jit, seven::CpuState& st, seven::ExecutionResult& out,
                      int& patches, std::size_t& compiles) {
    std::vector<std::uint8_t> backing(0x4000, 0);
    std::memcpy(backing.data() + kProg, original.data(), original.size());
    seven::Memory memory{};
    seven_jit::JitExecutor jit;
    seven::Executor plain;
    int calls = 0;
    memory.set_passthrough(
        [&](std::uint64_t addr, void* dst, std::size_t size) {
          if (addr + size > backing.size()) return false;
          // Serve the fetch with what is there NOW, then rewrite. Patching first would just hand
          // the compiler the new bytes and prove nothing; the bug is the block being compiled from
          // bytes that stop being current before the epoch is ever sampled. The rewrite goes
          // through Memory::write rather than straight into the backing store, because that is what
          // moves code_epoch_ -- which is the whole signal the staleness check runs on.
          std::memcpy(dst, backing.data() + addr, size);
          if (calls++ == 0) {
            ++patches;
            (void)memory.write(kProg, patched.data(), patched.size());
          }
          return true;
        },
        [&](std::uint64_t addr, const void* src, std::size_t size) {
          if (addr + size > backing.size()) return false;
          std::memcpy(backing.data() + addr, src, size);
          return true;
        });
    st = seven::CpuState{};
    st.mode = seven::ExecutionMode::long64;
    st.rip = kProg;
    st.rflags = 0x202;
    st.gpr[0] = 0;      // rax
    st.gpr[3] = 1;      // rbx
    st.gpr[1] = 5;      // rcx -- five trips round the loop
    st.gpr[4] = 0x3000;
    out = use_jit ? jit.run(st, memory, 256) : plain.run(st, memory, 256);
    compiles = use_jit ? jit.compile_count() : 0;
  };

  seven::CpuState jit_state{};
  seven::CpuState interp_state{};
  seven::ExecutionResult jit_result{};
  seven::ExecutionResult interp_result{};
  int jit_patches = 0;
  int interp_patches = 0;
  std::size_t jit_compiles = 0;
  std::size_t unused = 0;
  go(true, jit_state, jit_result, jit_patches, jit_compiles);
  go(false, interp_state, interp_result, interp_patches, unused);

  ASSERT_EQ(jit_patches, 1) << "the rewrite never happened on the JIT side";
  ASSERT_EQ(interp_patches, 1) << "the rewrite never happened on the interpreter side";
  ASSERT_GT(jit_compiles, 0u) << "the JIT compiled nothing, so agreeing with the interpreter is free";
  EXPECT_EQ(jit_state.gpr[0], interp_state.gpr[0])
      << "the compiled block kept running code the embedder had already replaced";
  EXPECT_EQ(jit_state.rip, interp_state.rip);
  EXPECT_EQ(static_cast<int>(jit_result.reason), static_cast<int>(interp_result.reason));
}

// The recycle bound counts blocks_emitted, but run() caches compile_at's verdict even when it
// compiled nothing, so a guest that keeps it declining grew the cache per distinct rip while the
// counter never moved. compat32 is one such configuration and the guest picks its own bitness with
// a far jmp, so this needs no embedder help.
TEST(KuberaJit, TheRecycleBoundHoldsEvenWhenNothingCompiles) {
  constexpr std::uint64_t kProg = 0x10000;
  constexpr std::size_t kSpan = 0x8000;
  seven::Memory memory{};
  memory.map(kProg, kSpan + 0x2000);
  const std::vector<std::uint8_t> nops(kSpan, 0x90);
  ASSERT_TRUE(memory.write(kProg, nops.data(), nops.size()));

  seven_jit::JitExecutor jit;
  jit.set_recycle_threshold(64);
  seven::CpuState state{};
  state.mode = seven::ExecutionMode::compat32;
  state.rip = kProg;
  state.rflags = 0x202;
  state.gpr[4] = kProg + kSpan;
  const auto result = jit.run(state, memory, 20000);

  ASSERT_EQ(result.retired, 20000u) << "the run did not get far enough to accumulate anything";
  ASSERT_GT(jit.compile_count(), 1000u)
      << "nothing reached compile_at, so there is no accumulation to bound";
  EXPECT_GT(jit.auto_recycle_count(), 0u)
      << "20000 distinct rips past a threshold of 64 and the bound never once fired";
  EXPECT_LT(jit.cache_size(), 1000u)
      << "the block cache grew one entry per guest instruction with no bound";
}

TEST(KuberaJit, AFaultHookGetsAChanceToRecoverInsideACompiledBlock) {
  constexpr std::uint64_t kProg = 0x1000;
  constexpr std::uint64_t kLazy = 0x40000;

  // add eax,1 ; add eax,[rbx] ; add eax,1 ; hlt
  const std::vector<std::uint8_t> code = {0x83, 0xC0, 0x01, 0x03, 0x03, 0x83, 0xC0, 0x01, 0xF4};

  const auto go = [&](bool use_jit) {
    seven::Memory memory{};
    memory.map(kProg, 0x1000);
    EXPECT_TRUE(memory.write(kProg, code.data(), code.size()));

    seven_jit::JitExecutor jit{};
    auto& interp = jit.interpreter();
    int hook_calls = 0;
    // Scoped to the page fault: the hlt at the end raises its own stop through the same hooks.
    const auto id = interp.add_fault_hook([&](const seven::FaultHookEvent& event) {
      if (event.result.reason != seven::StopReason::page_fault) {
        return seven::FaultHookAction::stop;
      }
      ++hook_calls;
      EXPECT_EQ(event.fault_address, kLazy);
      event.memory.map(kLazy & ~std::uint64_t{0xFFF}, 0x1000);
      const std::uint32_t value = 0x11223344;
      EXPECT_TRUE(event.memory.write(kLazy, &value, sizeof(value)));
      return seven::FaultHookAction::restart_instruction;
    });
    EXPECT_NE(id, 0u);

    seven::CpuState state{};
    state.mode = seven::ExecutionMode::long64;
    state.rip = kProg;
    state.rflags = 0x202;
    state.gpr[3] = kLazy;
    state.gpr[4] = kProg + 0x800;
    const auto result = use_jit ? jit.run(state, memory, 64) : interp.run(state, memory, 64);
    return std::tuple{result.reason, state.gpr[0], state.gpr[1], hook_calls};
  };

  const auto interp_run = go(false);
  const auto jit_run = go(true);
  EXPECT_EQ(std::get<0>(interp_run), seven::StopReason::halted);
  EXPECT_EQ(std::get<1>(interp_run), 0x11223346u);
  EXPECT_EQ(std::get<3>(interp_run), 1);
  EXPECT_EQ(jit_run, interp_run) << "the compiled block faulted without ever consulting the fault hook";
}

TEST(KuberaJit, ADeviceInsideTheFetchWindowIsNotCompiledFromPageBytes) {
  constexpr std::uint64_t kProg = 0x1000;
  // Past rip, but well inside the 256 bytes compile_at fetches in one go.
  constexpr std::uint64_t kDevice = kProg + 0x30;

  const auto go = [&](bool use_jit) {
    seven::Memory memory{};
    memory.map(kProg, 0x1000);
    std::vector<std::uint8_t> code;
    for (int i = 0; i < 24; ++i) {
      code.insert(code.end(), {0x83, 0xC0, 0x01});  // add eax,1
    }
    code.push_back(0xF4);
    EXPECT_TRUE(memory.write(kProg, code.data(), code.size()));

    // Answers every fetch with hlt, so the page bytes under it are simply not what runs.
    const auto id = memory.map_mmio(
        kDevice, 0x20,
        [](std::uint64_t, void* dst, std::size_t size) {
          std::memset(dst, 0xF4, size);
          return true;
        },
        [](std::uint64_t, const void*, std::size_t) { return true; });
    EXPECT_NE(id, 0u);

    seven::CpuState state{};
    state.mode = seven::ExecutionMode::long64;
    state.rip = kProg;
    state.rflags = 0x202;
    state.gpr[4] = kProg + 0x800;
    seven_jit::JitExecutor jit{};
    const auto result = use_jit ? jit.run(state, memory, 64) : jit.interpreter().run(state, memory, 64);
    return std::pair{result.reason, state.gpr[0]};
  };

  const auto interp_run = go(false);
  const auto jit_run = go(true);
  EXPECT_EQ(interp_run.first, seven::StopReason::halted);
  EXPECT_EQ(interp_run.second, 16u) << "the device should have ended the run at kProg+0x30";
  EXPECT_EQ(jit_run, interp_run) << "the block was compiled from the page bytes under the device";
}

TEST(KuberaJit, RunningACompiledBlockLeavesAnOuterCalloutStopReasonAlone) {
  seven::Memory memory{};
  memory.map(0x1000, 0x1000);
  const std::vector<std::uint8_t> code = {0x83, 0xC0, 0x01};  // add eax,1
  ASSERT_TRUE(memory.write(0x1000, code.data(), code.size()));

  iced_x86::Decoder decoder(64, std::span<const std::uint8_t>(code.data(), code.size()), 0x1000,
                            iced_x86::DecoderOptions::NO_INVALID_CHECK);
  const auto decoded = decoder.decode();
  ASSERT_TRUE(decoded.has_value());
  const std::vector<const iced_x86::Instruction*> instrs = {&*decoded};

  seven_jit::BlockCompiler compiler{};
  auto block = compiler.compile(instrs, std::vector<std::uint64_t>(1, 0));
  ASSERT_TRUE(block.has_value());

  // Stands in for an outer frame's parked reason, which a nested run must not consume.
  seven_jit::detail::callout_stop_reason() = seven::StopReason::divide_error;
  seven::CpuState state{};
  state.mode = seven::ExecutionMode::long64;
  state.rip = 0x1000;
  state.gpr[4] = 0x1800;
  const auto result = block->run(state, memory);
  EXPECT_EQ(result.instructions_completed, 1u);
  EXPECT_EQ(seven_jit::detail::callout_stop_reason(), seven::StopReason::divide_error)
      << "a nested block cleared the slot the outer frame was going to read";
  seven_jit::detail::callout_stop_reason() = seven::StopReason::none;
}

// compile() takes the dead-flag masks from its caller, so the only thing keeping this shape out of
// reach is which flag sets seven_core's liveness table happens to produce. AF is the one flag a
// shift writes that is never read back off native EFLAGS (seven always writes it false), so a mask
// leaving AF as the only live flag has to clear it rather than skip the flag write entirely.
TEST(KuberaJit, AShiftWhoseOnlyLiveFlagIsAuxiliaryStillWritesIt) {
  const std::vector<std::uint8_t> code = {0xD1, 0xE0};  // shl eax,1
  constexpr std::uint64_t kDeadMask =
      seven::kFlagCF | seven::kFlagPF | seven::kFlagZF | seven::kFlagSF | seven::kFlagOF;

  iced_x86::Decoder decoder(64, std::span<const std::uint8_t>(code.data(), code.size()), 0x1000,
                            iced_x86::DecoderOptions::NO_INVALID_CHECK);
  const auto decoded = decoder.decode();
  ASSERT_TRUE(decoded.has_value());
  const std::vector<const iced_x86::Instruction*> instrs = {&*decoded};

  seven_jit::BlockCompiler compiler{};
  const auto block = compiler.compile(instrs, std::vector<std::uint64_t>(1, kDeadMask));
  ASSERT_TRUE(block.has_value());
  ASSERT_EQ(block->instructions_compiled(), 1u);

  seven::Memory memory{};
  memory.map(0x1000, 0x1000);
  ASSERT_TRUE(memory.write(0x1000, code.data(), code.size()));

  const auto start = [] {
    seven::CpuState state{};
    state.mode = seven::ExecutionMode::long64;
    state.rip = 0x1000;
    state.rflags = 0x202 | seven::kFlagAF;
    state.gpr[0] = 0x4000'0000;
    state.gpr[4] = 0x1800;
    return state;
  };

  auto jit_state = start();
  const auto result = block->run(jit_state, memory);
  ASSERT_EQ(result.instructions_completed, 1u);

  auto interp_state = start();
  seven::Executor interpreter{};
  ASSERT_EQ(interpreter.step(interp_state, memory).reason, seven::StopReason::none);

  EXPECT_EQ(jit_state.rflags & seven::kFlagAF, interp_state.rflags & seven::kFlagAF)
      << "the flag merge was skipped, so AF kept its incoming value";
}

// DR7 bit 10 reads as 1 on every real x86-64, so 0x400 is what an OS writes to mean "no breakpoints
// armed". Gating on the whole register rather than on the enable bits turned the JIT off for that.
TEST(KuberaJit, DR7WithNoBreakpointsArmedDoesNotDisableTheJit) {
  constexpr std::uint64_t kProg = 0x1000;
  std::vector<std::uint8_t> code;
  for (int i = 0; i < 8; ++i) {
    code.insert(code.end(), {0x83, 0xC0, 0x01});  // add eax,1
  }
  code.push_back(0xF4);  // hlt

  const auto go = [&](std::uint64_t dr7) {
    seven::Memory memory{};
    memory.map(kProg, 0x1000);
    EXPECT_TRUE(memory.write(kProg, code.data(), code.size()));
    seven_jit::JitExecutor jit{};
    seven::CpuState state{};
    state.mode = seven::ExecutionMode::long64;
    state.rip = kProg;
    state.rflags = 0x202;
    state.dr[7] = dr7;
    state.gpr[4] = kProg + 0x800;
    const auto result = jit.run(state, memory, 64);
    return std::tuple{result.reason, state.gpr[0], jit.compile_count()};
  };

  const auto plain = go(0);
  const auto reserved_only = go(0x400);
  EXPECT_EQ(std::get<0>(plain), seven::StopReason::halted);
  EXPECT_EQ(std::get<1>(plain), 8u);
  EXPECT_GT(std::get<2>(plain), 0u);
  EXPECT_EQ(reserved_only, plain) << "a DR7 with no enable bits set still turned off compilation";

  // An actually-armed breakpoint must still take everything back to the interpreter.
  const auto armed = go(0x1);
  EXPECT_EQ(std::get<0>(armed), seven::StopReason::halted);
  EXPECT_EQ(std::get<1>(armed), 8u);
  EXPECT_EQ(std::get<2>(armed), 0u) << "an armed breakpoint must not run compiled blocks";
}

// The block's own page range reaches the emitted code as the two operands of a `cmp r64, imm`, and
// cmp has no 64-bit immediate form. A page index stops fitting one as soon as the guest runs above
// 8TB, which is exactly where a Windows image is ordinarily loaded -- asmjit refuses the encoding,
// nothing here checks what it returned, and the two conditional jumps that follow are left reading
// whatever flags the `shr` before them happened to set. The store then never marks the block as
// having rewritten itself, and the rest of the block runs the bytes it was compiled from.
TEST(KuberaJit, AStoreOntoItsOwnPageStopsTheBlockAtAHighGuestAddress) {
  constexpr std::uint64_t kHighBase = 0x0000'7FF8'0000'0000ull;
  static_assert(kHighBase / seven::Memory::kPageSize > 0x7FFF'FFFFull,
                "the page index has to be past what a cmp immediate can hold for this to prove anything");

  const std::vector<std::uint8_t> bytes = {
      0x01, 0x03,  // add dword ptr [rbx], eax  -- rbx points at the instruction right after this one
      0x01, 0xC8,  // add eax, ecx              -- rewritten to `sub eax, ecx` by the store above
      0xF4,        // hlt   -- ends the block here
      0x90,        // padding, so the dword the store touches is fully inside the block
  };

  std::vector<iced_x86::Instruction> instrs;
  iced_x86::Decoder decoder(64, std::span<const std::uint8_t>(bytes.data(), bytes.size()), kHighBase,
                             iced_x86::DecoderOptions::NO_INVALID_CHECK);
  for (;;) {
    const auto decoded = decoder.decode();
    if (!decoded.has_value()) break;
    instrs.push_back(*decoded);
  }
  std::vector<const iced_x86::Instruction*> ptrs;
  std::vector<std::uint64_t> masks;
  liveness_for(instrs, ptrs, masks);

  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(ptrs, masks);
  ASSERT_TRUE(compiled.has_value());
  ASSERT_EQ(compiled->instructions_compiled(), 2u)
      << "both adds have to compile natively -- declining the block is not a fix for this";

  seven::Memory memory{};
  memory.map(kHighBase, 0x1000, seven::kMemoryPermissionAll);
  ASSERT_TRUE(memory.write(kHighBase, bytes.data(), bytes.size()));

  seven::CpuState state = seed_state();
  state.rip = kHighBase;
  state.gpr[0] = 0x28;           // eax: turns the 0x01 opcode byte at kHighBase+2 into 0x29
  state.gpr[1] = 5;              // ecx
  state.gpr[3] = kHighBase + 2;  // rbx
  const auto result = compiled->run(state, memory);

  EXPECT_TRUE(result.code_changed)
      << "a store onto the block's own executable page has to stop the block";
  EXPECT_EQ(result.instructions_completed, 1u)
      << "the instruction the store rewrote ran from the bytes it was compiled from";
}

// ---------------------------------------------------------------------------------------------
// Re-derives, by actually compiling, which instructions the callout bridge will inline today.
// classify_callout's gates are spread across four different predicates in three repositories
// (iced's flow_control stub, Executor::is_trap_instruction, seven::can_fault, and this compiler's
// own redirects_control_flow), and every one of them has been wrong at least once. Reading them is
// not the same as asking the compiler.
namespace {

struct BridgeProbe {
  std::size_t decoded = 0;
  std::size_t compiled = 0;
};

// [add rax,rbx] SUSPECT [add rcx,rdx]. compiled == 1 means the suspect was refused and the block
// stopped in front of it; 2 means it was claimed as a block-terminating branch; 3 means it was
// inlined and compilation carried on past it.
BridgeProbe probe_bridge(const std::vector<std::uint8_t>& suspect) {
  std::vector<std::uint8_t> bytes = {0x48, 0x01, 0xD8};
  bytes.insert(bytes.end(), suspect.begin(), suspect.end());
  bytes.insert(bytes.end(), {0x48, 0x01, 0xD1});

  const auto instrs = decode_all(bytes);
  BridgeProbe probe;
  probe.decoded = instrs.size();
  if (instrs.empty()) return probe;

  std::vector<const iced_x86::Instruction*> ptrs;
  std::vector<std::uint64_t> masks;
  liveness_for(instrs, ptrs, masks);
  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(ptrs, masks);
  probe.compiled = compiled.has_value() ? compiled->instructions_compiled() : 0;
  return probe;
}

}  // namespace

// Every instruction whose handler writes ctx.state.rip, enumerated from seven_core rather than
// guessed: the Jcc/JMP/CALL/RET families (claimed by classify_branch or refused by iced's
// flow_control), the LOOP/JECXZ family, IRET, the fast-syscall pair, and everything that reaches
// dispatch_interrupt. A handler that redirects rip and still reports success makes the compiled
// block carry on executing at an address the guest chose -- the shape already found once for IRET.
TEST(KuberaJit, NothingThatRewritesRipIsInlinedIntoABlock) {
  struct Case {
    const char* name;
    std::vector<std::uint8_t> bytes;
    std::size_t expected;  // 1 = refused, 2 = claimed as this block's terminating branch
  };
  const std::vector<Case> cases = {
      {"iretd", {0xCF}, 1},
      {"iretq", {0x48, 0xCF}, 1},
      {"iretw", {0x66, 0xCF}, 1},
      {"sysenter", {0x0F, 0x34}, 1},
      {"sysexitd", {0x0F, 0x35}, 1},
      {"sysexitq", {0x48, 0x0F, 0x35}, 1},
      {"sysretd", {0x0F, 0x07}, 1},
      {"sysretq", {0x48, 0x0F, 0x07}, 1},
      {"syscall", {0x0F, 0x05}, 1},
      {"int3", {0xCC}, 1},
      {"int1", {0xF1}, 1},
      {"int 0x80", {0xCD, 0x80}, 1},
      {"retf", {0xCB}, 1},
      {"retfq", {0x48, 0xCB}, 1},
      {"retf imm16", {0xCA, 0x08, 0x00}, 1},
      {"jmp far [rax]", {0xFF, 0x28}, 1},
      {"call far [rax]", {0xFF, 0x18}, 1},
      {"popfq", {0x9D}, 1},
      {"pushfq", {0x9C}, 1},
      {"hlt", {0xF4}, 1},
      {"ud2", {0x0F, 0x0B}, 1},
      {"xsetbv", {0x0F, 0x01, 0xD1}, 1},
      {"wrmsr", {0x0F, 0x30}, 1},
      {"rdmsr", {0x0F, 0x32}, 1},
      {"swapgs", {0x0F, 0x01, 0xF8}, 1},
      {"cli", {0xFA}, 1},
      {"sti", {0xFB}, 1},
      {"mov cr0, rax", {0x0F, 0x22, 0xC0}, 1},
      {"rep movsb", {0xF3, 0xA4}, 1},
      {"rep stosq", {0xF3, 0x48, 0xAB}, 1},
      {"ret", {0xC3}, 2},
      {"ret imm16", {0xC2, 0x08, 0x00}, 2},
      {"loop", {0xE2, 0xFE}, 2},
      {"loope", {0xE1, 0xFE}, 2},
      {"jrcxz", {0xE3, 0xFE}, 2},
      {"jecxz (67 prefix)", {0x67, 0xE3, 0xFE}, 2},
      {"jmp rax", {0xFF, 0xE0}, 2},
      {"call rax", {0xFF, 0xD0}, 2},
      {"jne $-2", {0x75, 0xFE}, 2},
  };

  for (const auto& c : cases) {
    const auto probe = probe_bridge(c.bytes);
    EXPECT_EQ(probe.decoded, 3u) << c.name << ": the probe span itself did not decode as expected";
    EXPECT_EQ(probe.compiled, c.expected)
        << c.name << " compiled " << probe.compiled << " instructions, expected " << c.expected;
  }
}

// The other half of the same question: the bridge really does inline things, so the test above is
// measuring a gate rather than a compiler that refuses everything. x87 register forms are the ones
// that matter here -- they carry no memory operand, so can_fault() is false and they reach
// Executor::dispatch_handler straight from compiled code.
TEST(KuberaJit, X87RegisterFormsDoReachTheCalloutBridge) {
  const std::vector<std::pair<const char*, std::vector<std::uint8_t>>> inlined = {
      {"fadd st0, st1", {0xD8, 0xC1}},
      {"fmul st0, st1", {0xD8, 0xC9}},
      {"fxch st1", {0xD9, 0xC9}},
      {"fld1", {0xD9, 0xE8}},
      {"fsqrt", {0xD9, 0xFA}},
      {"fabs", {0xD9, 0xE1}},
      {"fchs", {0xD9, 0xE0}},
      {"fprem", {0xD9, 0xF8}},
      {"fpatan", {0xD9, 0xF3}},
      {"fsin", {0xD9, 0xFE}},
      {"nop", {0x90}},
  };
  for (const auto& [name, bytes] : inlined) {
    const auto probe = probe_bridge(bytes);
    EXPECT_EQ(probe.decoded, 3u) << name;
    EXPECT_EQ(probe.compiled, 3u) << name << " was not inlined -- the gate test above proves nothing";
  }
}

// The bridge decides what to inline from an allowlist, so an instruction nobody has considered
// interprets rather than running its handler in the middle of a compiled block. This pins the other
// direction of that: instructions whose handlers reach past the register files a block models must
// stay out. They are not hypothetical -- when the gate was still a denylist, measuring what got
// through it found 1414 distinct codes reaching the bridge during this suite alone, these among
// them, alongside the whole of x87 and SSE.
//
// Refusal is what is being asserted, not which gate does the refusing: several of these are also
// caught by can_fault() or the trap check, and that redundancy is the point of keeping those behind
// the allowlist rather than replacing them with it.
TEST(KuberaJit, SystemAndPortInstructionsAreNeverInlinedByTheBridge) {
  const std::vector<std::pair<const char*, std::vector<std::uint8_t>>> refused = {
      {"in al, 0x60", {0xE4, 0x60}},
      {"out 0x60, al", {0xE6, 0x60}},
      {"in eax, dx", {0xED}},
      {"out dx, eax", {0xEF}},
      {"vmread rax, rbx", {0x0F, 0x78, 0xD8}},
      {"vmwrite rax, rbx", {0x0F, 0x79, 0xC3}},
      {"lar eax, ebx", {0x0F, 0x02, 0xC3}},
      {"lsl eax, ebx", {0x0F, 0x03, 0xC3}},
      {"sldt eax", {0x0F, 0x00, 0xC0}},
      {"lldt ax", {0x0F, 0x00, 0xD0}},
      {"verw ax", {0x0F, 0x00, 0xE8}},
      {"rdpmc", {0x0F, 0x33}},
      {"wrpkru", {0x0F, 0x01, 0xEF}},
      {"rdfsbase rax", {0xF3, 0x48, 0x0F, 0xAE, 0xC0}},
      {"wrfsbase rax", {0xF3, 0x48, 0x0F, 0xAE, 0xD0}},
  };
  for (const auto& [name, bytes] : refused) {
    const auto probe = probe_bridge(bytes);
    EXPECT_EQ(probe.decoded, 3u) << name << ": the probe span itself did not decode as expected";
    EXPECT_EQ(probe.compiled, 1u)
        << name << " was inlined into a compiled block (" << probe.compiled << " instructions)";
  }
}

// ---------------------------------------------------------------------------------------------
// x87 register forms are the largest block of newly-reachable callout-bridge traffic, and their
// handlers now save and restore two softfloat globals around every operation. Host state that
// survives a guest instruction is the bug class that produced the DF/popfq leak, so this runs the
// same random x87 chains through JitExecutor and the plain interpreter and compares the whole
// architectural x87 file, not just the registers an ALU test would look at -- plus the two globals
// themselves, which no state comparison would ever notice.
TEST(KuberaJit, X87ChainsThroughTheBridgeMatchTheInterpreter) {
  constexpr std::uint64_t kX87Base = 0x1000;
  std::mt19937_64 rng(0xF00D'1234'5678'9ABCull);

  std::size_t blocks_run_total = 0;
  for (int trial = 0; trial < 4000; ++trial) {
    std::vector<std::uint8_t> bytes;
    // Seed the stack so the chain is not just a wall of underflows: fld1 / fldz / fldpi.
    const std::array<std::array<std::uint8_t, 2>, 3> seeds = {{{0xD9, 0xE8}, {0xD9, 0xEE}, {0xD9, 0xEB}}};
    const auto seed_count = 1 + (rng() % 4);
    for (std::size_t i = 0; i < seed_count; ++i) {
      const auto& s = seeds[rng() % seeds.size()];
      bytes.push_back(s[0]);
      bytes.push_back(s[1]);
    }
    const auto op_count = 1 + (rng() % 5);
    for (std::size_t i = 0; i < op_count; ++i) {
      bytes.push_back(static_cast<std::uint8_t>(0xD8 + (rng() % 8)));
      bytes.push_back(static_cast<std::uint8_t>(0xC0 + (rng() % 0x40)));
      if ((rng() % 3) == 0) {  // an ALU op in the mix, so the block is not purely callouts
        bytes.push_back(0x48);
        bytes.push_back(0x01);
        bytes.push_back(0xD8);
      }
    }

    const auto instrs = decode_all(bytes);
    ASSERT_FALSE(instrs.empty()) << "trial " << trial;
    const auto budget = instrs.size();

    const std::uint16_t control_word =
        static_cast<std::uint16_t>(0x0300u | (rng() & 0x0C00u) | (rng() & 0x003Fu));

    const auto make_state = [&] {
      seven::CpuState state = seed_state();
      state.rip = kX87Base;
      state.set_x87_control_word(control_word);
      return state;
    };

    seven::Memory jit_memory{};
    jit_memory.map(kX87Base, 0x1000);
    ASSERT_TRUE(jit_memory.write(kX87Base, bytes.data(), bytes.size()));
    seven::CpuState jit_state = make_state();
    seven_jit::JitExecutor jit_executor;

    softfloat_roundingMode = softfloat_round_near_even;
    softfloat_exceptionFlags = 0;
    const auto jit_result = jit_executor.run(jit_state, jit_memory, budget);
    const auto jit_rounding_after = softfloat_roundingMode;
    const auto jit_flags_after = softfloat_exceptionFlags;
    blocks_run_total += jit_executor.blocks_run_count();

    seven::Memory interp_memory{};
    interp_memory.map(kX87Base, 0x1000);
    ASSERT_TRUE(interp_memory.write(kX87Base, bytes.data(), bytes.size()));
    seven::CpuState interp_state = make_state();
    seven::Executor interpreter{};
    softfloat_roundingMode = softfloat_round_near_even;
    softfloat_exceptionFlags = 0;
    const auto interp_result = interpreter.run(interp_state, interp_memory, budget);
    const auto interp_rounding_after = softfloat_roundingMode;
    const auto interp_flags_after = softfloat_exceptionFlags;

    std::string hex;
    for (const auto b : bytes) {
      char buf[4];
      std::snprintf(buf, sizeof(buf), "%02X ", b);
      hex += buf;
    }
    const std::string where = "trial " + std::to_string(trial) + " bytes: " + hex;

    EXPECT_EQ(jit_rounding_after, interp_rounding_after)
        << where << ": the compiled path left the host softfloat rounding mode somewhere the "
                    "interpreter did not";
    EXPECT_EQ(jit_flags_after, interp_flags_after)
        << where << ": the compiled path left the host softfloat exception flags somewhere the "
                    "interpreter did not";
    ASSERT_EQ(static_cast<int>(jit_result.reason), static_cast<int>(interp_result.reason)) << where;
    EXPECT_EQ(jit_result.retired, interp_result.retired) << where;
    EXPECT_EQ(jit_state.rip, interp_state.rip) << where;
    EXPECT_EQ(jit_state.get_x87_top(), interp_state.get_x87_top()) << where;
    EXPECT_EQ(jit_state.get_x87_status_word(), interp_state.get_x87_status_word()) << where;
    EXPECT_EQ(jit_state.get_x87_control_word(), interp_state.get_x87_control_word()) << where;
    for (std::size_t i = 0; i < 8; ++i) {
      EXPECT_EQ(jit_state.x87_stack[i].val.signif, interp_state.x87_stack[i].val.signif) << where << " st" << i;
      EXPECT_EQ(jit_state.x87_stack[i].val.signExp, interp_state.x87_stack[i].val.signExp) << where << " st" << i;
      EXPECT_EQ(jit_state.x87_tags[i], interp_state.x87_tags[i]) << where << " tag" << i;
      EXPECT_EQ(jit_state.gpr[i], interp_state.gpr[i]) << where << " gpr" << i;
    }
    EXPECT_EQ(jit_state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask) << where;
    if (::testing::Test::HasFailure()) break;
  }
  EXPECT_GT(blocks_run_total, 0u) << "no compiled block was ever entered -- this measured nothing";
}

// The decoder now produces LES, LDS and BOUND where it used to report a decode error, and BOUND
// dispatches #BR through the guest stack. The expectation is that this is invisible to a long-mode
// compiler, which is worth confirming rather than assuming: 0xC4/0xC5/0x62 are the VEX and EVEX
// prefixes at bitness 64, so the three opcodes have no long-mode encoding at all, and everything
// they could decode to instead either declines or carries a memory operand that can_fault() already
// keeps off the callout bridge. compile_at refusing every mode but long64 is the second layer, and
// is covered separately by the compat32 tests in kubera_jit_executor_tests.cpp.
TEST(KuberaJit, BoundLesAndLdsHaveNoLongModeEncodingToReach) {
  const std::vector<std::vector<std::uint8_t>> leads = {
      {0x62, 0x00, 0x00, 0x00}, {0x62, 0x01, 0x02, 0x03}, {0xC4, 0x00, 0x00, 0x00},
      {0xC4, 0x01, 0x02, 0x03}, {0xC5, 0x00, 0x00, 0x00}, {0xC5, 0x01, 0x02, 0x03},
  };
  for (const auto& bytes : leads) {
    const auto instrs = decode_all(bytes);
    for (const auto& instr : instrs) {
      EXPECT_NE(instr.code(), iced_x86::Code::BOUND_R16_M1616);
      EXPECT_NE(instr.code(), iced_x86::Code::BOUND_R32_M3232);
      EXPECT_NE(instr.code(), iced_x86::Code::LES_R16_M1616);
      EXPECT_NE(instr.code(), iced_x86::Code::LES_R32_M1632);
      EXPECT_NE(instr.code(), iced_x86::Code::LDS_R16_M1616);
      EXPECT_NE(instr.code(), iced_x86::Code::LDS_R32_M1632);
    }
  }
}

// The mutator sweep above only covers the operations Memory names. Assignment is a mutator too, and
// the guard that is supposed to catch one -- cache_owner_ -- is an ADDRESS. The header's own
// argument for why instance_id() exists ("a destroyed Memory's address gets handed straight back out
// for the next one") applies to that pointer word for word and was never applied to it: a Memory
// assigned from a copy of ITSELF is handed its own address back as the tag, so the guard matches,
// the inherited jit_tlb survives, and every host_data in it names storage that belongs to some other
// object now. Compiled code reads that table directly, without ever asking Memory anything.
//
// `keeper` takes the original pages by move first so every byte this touches is still live and the
// store that gets through is observable rather than undefined -- an unordered_map move relocates the
// map, not its nodes, so their addresses survive. Without it the same sequence is a plain
// use-after-free on the assignment's own freed nodes.
TEST(KuberaJit, AJitStoreCannotReachAMemoryItsOwnerWasCopiedFrom) {
  constexpr std::uint64_t kDataBase = 0x2000;
  constexpr std::uint64_t kDataPage = kDataBase / seven::Memory::kPageSize;
  const std::vector<std::uint8_t> bytes = {0x48, 0x01, 0x43, 0x10};  // add [rbx+0x10], rax

  seven::Memory guest{};
  guest.map(kBase, 0x1000);
  guest.map(kDataBase, 0x1000, seven::kMemoryPermissionReadWrite);
  ASSERT_TRUE(guest.write(kBase, bytes.data(), bytes.size()));

  seven_jit::JitExecutor jit;
  const auto step_once = [&](seven::Memory& memory, std::uint64_t addend) {
    seven::CpuState state = seed_state();
    state.gpr[3] = kDataBase;
    state.gpr[0] = addend;
    (void)jit.run(state, memory, 1);
  };
  step_once(guest, 0x11);
  step_once(guest, 0x11);
  ASSERT_GT(guest.jit_fast_path_hits, 0u) << "the fast path never engaged, so nothing is proven";

  const seven::Memory snapshot = guest;      // snapshot's cache tag is &guest
  seven::Memory keeper = std::move(guest);   // keeper inherits the very PageEntry objects jit_tlb names
  guest = snapshot;                          // fresh pages, and its own address handed back as the tag

  const auto value_at = [](const seven::Memory& memory, std::size_t offset) {
    std::uint64_t value = 0;
    std::memcpy(&value, memory.page_data(kDataPage) + offset, sizeof(value));
    return value;
  };
  const auto keeper_before = value_at(keeper, 0x10);
  const auto guest_before = value_at(guest, 0x10);

  step_once(guest, 0x11);

  EXPECT_EQ(value_at(keeper, 0x10), keeper_before)
      << "a compiled store aimed at one Memory landed in another one's page";
  EXPECT_EQ(value_at(guest, 0x10), guest_before + 0x11) << "guest's own page never got the store";
}

// The same tag, reached without any assignment at all. Moving a Memory leaves the source's jit_tlb
// and its cache tag exactly as they were while every page the table names becomes the destination's,
// so the source keeps passing its own guard with a table describing somebody else's storage. The
// moved-from object has no pages left, so every store below should fault; instead the warm slot
// answers for a page that is not there.
TEST(KuberaJit, AMovedFromMemoryDoesNotKeepAFastPathIntoItsDestination) {
  const std::vector<std::uint8_t> bytes = {0x48, 0x01, 0x43, 0x10};  // add [rbx+0x10], rax
  const auto instrs = decode_all(bytes);
  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);
  seven_jit::BlockCompiler compiler;
  const auto compiled = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(compiled.has_value());
  ASSERT_EQ(compiled->instructions_compiled(), 1u);

  constexpr std::uint64_t kDataBase = 0x2000;
  constexpr std::uint64_t kDataPage = kDataBase / seven::Memory::kPageSize;

  seven::Memory source{};
  source.map(kDataBase, 0x1000, seven::kMemoryPermissionReadWrite);
  const auto store = [&](seven::Memory& memory, std::uint64_t addend) {
    seven::CpuState state = seed_state();
    state.gpr[3] = kDataBase;
    state.gpr[0] = addend;
    return compiled->run(state, memory);
  };
  store(source, 0x11);
  store(source, 0x11);
  ASSERT_GT(source.jit_fast_path_hits, 0u) << "the fast path never engaged, so nothing is proven";

  seven::Memory moved_to = std::move(source);
  std::uint64_t before = 0;
  std::memcpy(&before, moved_to.page_data(kDataPage) + 0x10, sizeof(before));

  const auto result = store(source, 0x11);
  EXPECT_EQ(result.instructions_completed, 0u) << "a store into a Memory with no pages must fault";
  std::uint64_t after = 0;
  std::memcpy(&after, moved_to.page_data(kDataPage) + 0x10, sizeof(after));
  EXPECT_EQ(after, before) << "a store against a moved-from Memory reached the object it was moved into";
}
