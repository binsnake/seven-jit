#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <iced_x86/decoder.hpp>

#include "seven/flag_liveness.hpp"
#include "seven/handler_helpers.hpp"
#include "seven_jit/block_compiler.hpp"
#include "seven_jit/jit_executor.hpp"

// Randomized differential fuzzing for BlockCompiler/JitExecutor, generating short random
// straight-line instruction chains (and, separately, same-shape chain PAIRS for self-modifying-code
// coverage) from the pool of forms BlockCompiler compiles natively or through the callout bridge,
// then checking compiled output against the interpreter bit-for-bit. This is the systematic
// complement to this project's hand-written differential tests -- per the Roadmap note's
// "Validation" section, every correctness bug found so far was a hand-written test or a benchmark
// tripping over it by accident, not something exhaustive/randomized coverage caught on purpose.
//
// A FIXED default seed keeps this reproducible in CI -- any failure prints the seed, trial index,
// and hex bytes needed to reproduce it standalone, no separate corpus/finding-file machinery the
// way seven-fuzzer's hardware-lane fuzzing needs (that project's TestCase/LaneOutcome contract is a
// one-shot-in-one-shot-out model built around a three-way hardware-oracle comparison; it has no
// notion of a multi-instruction span or of re-executing the same address after mutating it, and a
// hardware oracle has nothing to say about "did the JIT's own cache invalidation fire correctly"
// regardless -- that question only has meaning relative to this project's own interpreter, which is
// exactly what these tests already have on hand).
//
// Instructions are hand-encoded directly to raw bytes rather than built via
// iced_x86::InstructionFactory + Encoder: the vendored port's InstructionFactory picks an
// immediate operand's OpKind (IMMEDIATE8 vs IMMEDIATE32 vs IMMEDIATE32TO64 etc.) through
// get_immediate_op_kind() in instruction_create.cpp, which is an unconditional stub always
// returning UNKNOWN_OP_KIND (see the comment block there) -- the encoder then validates the
// resulting instruction against Code's real expected operand shape and rejects it. Same "iced_x86's
// non-decoder tables are unreliable, don't trust them" finding this project has already hit for
// rflags/flow_control (see [[iced-x86-rflags-stub]]), just in a third table. Every other
// instruction-generating test in this codebase (ImmediateFormsMatchInterpreter,
// ShiftRotateChainMatchInterpreter, the RCL/RCR chain tests, etc.) already sidesteps this the same
// way -- hand-encoded bytes, not the factory -- for exactly this reason.

namespace {

// Deliberately up where a real image gets loaded rather than at a token low address. A guest RIP
// below 2^43 keeps its page index inside a 32-bit immediate, and codegen that only breaks past
// that point is invisible to a corpus that never leaves page 1 -- which is exactly how the
// self-modification guard came to be emitted as an unencodable cmp r64, imm64 and silently
// dropped by the assembler. The three move together: RIP-relative operands encode
// kDataBase - next_rip as a disp32, so the distances between them have to stay small even though
// the region itself does not.
constexpr std::uint64_t kBase = 0x0000'7FF8'0000'1000;
constexpr std::uint64_t kDataBase = 0x0000'7FF8'0000'2000;
constexpr std::uint64_t kStackMid = 0x0000'7FF8'0000'5000;
constexpr std::uint64_t kAluStatusFlagsMask =
    seven::kFlagCF | seven::kFlagPF | seven::kFlagAF | seven::kFlagZF | seven::kFlagSF | seven::kFlagOF;

// Register index pool excludes RSP (4) -- reserved for genuine stack semantics via PUSH/POP -- and
// RBP (5) and RBX (3), reserved as the fixed memory-operand base and SIB index below, so a generated
// instruction can never clobber the address later memory operands in the same chain depend on (a
// pop/alu writing rbp would otherwise send later [rbp+disp] operands to an unmapped, effectively
// random address, which is a bug in the generator's addressing scheme, not a real
// JIT-vs-interpreter divergence to catch).
// Indices double directly as both seven::CpuState::gpr[] indices and x86 ModRM/opcode register
// field values -- rax=0,rcx=1,rdx=2,rbx=3,rsp=4,rbp=5,rsi=6,rdi=7 is both conventions at once, so no
// translation table is needed anywhere below. Staying within 0-7 also means no REX.R/X/B extension
// bit is ever needed, only REX.W for 64-bit width.
constexpr std::array<int, 5> kGprPool = {0, 1, 2, 6, 7};
constexpr int kMemBaseIndex = 5;  // rbp, fixed -- never a member of kGprPool
// rbx, held out of the pool for the same reason rbp is: it is the SIB index, and an instruction
// free to write it would send later scaled operands somewhere random, which tests the generator
// rather than the compiler. Seeded small enough that base + index*8 + disp stays in the data page.
constexpr int kMemIndexIndex = 3;

using Rng = std::mt19937_64;

seven::CpuState fuzz_seed_state() {
  seven::CpuState state{};
  state.mode = seven::ExecutionMode::long64;
  state.rip = kBase;
  state.gpr[0] = 0x0000'0000'FFFF'FFF0ull;  // rax
  state.gpr[1] = 0x0000'0000'0000'0011ull;  // rcx
  state.gpr[2] = 0x0000'0000'8000'0001ull;  // rdx
  state.gpr[3] = 0x0000'0000'0000'0007ull;  // rbx -- fixed SIB index, small enough to stay in page
  state.gpr[4] = kStackMid;                 // rsp
  state.gpr[5] = kDataBase;                 // rbp -- fixed memory-operand base
  state.gpr[6] = 0x0F0F'0F0F'0F0F'0F0Full;   // rsi
  state.gpr[7] = 0x1234'5678'9ABC'DEF0ull;   // rdi
  return state;
}

int pick_reg(Rng& rng) {
  std::uniform_int_distribution<std::size_t> dist(0, kGprPool.size() - 1);
  return kGprPool[dist(rng)];
}

int pick_width(Rng& rng) {
  std::uniform_int_distribution<int> dist(0, 1);
  return dist(rng) == 0 ? 4 : 8;
}

void emit_rex_w(std::vector<std::uint8_t>& out, int width) {
  if (width == 8) out.push_back(0x48);
}

std::uint8_t modrm(std::uint8_t mod, std::uint8_t reg, std::uint8_t rm) {
  return static_cast<std::uint8_t>((mod << 6) | ((reg & 7) << 3) | (rm & 7));
}

void emit_le32(std::vector<std::uint8_t>& out, std::int32_t v) {
  const auto u = static_cast<std::uint32_t>(v);
  out.push_back(static_cast<std::uint8_t>(u));
  out.push_back(static_cast<std::uint8_t>(u >> 8));
  out.push_back(static_cast<std::uint8_t>(u >> 16));
  out.push_back(static_cast<std::uint8_t>(u >> 24));
}

// ADD/OR/ADC/SBB/AND/SUB/XOR/CMP, in the exact order their opcode bytes and group1 /digit values
// both increment -- see the x86 opcode map: Ev,Gv forms are 0x01 + 8*index, Gv,Ev forms are
// 0x03 + 8*index, and 0x81/0x83 (group 1 immediate forms) use the same index as the ModRM /digit.
enum class AluOp { kAdd, kOr, kAdc, kSbb, kAnd, kSub, kXor, kCmp };
constexpr int kAluOpCount = 8;

void emit_alu_reg_reg(std::vector<std::uint8_t>& out, AluOp op, int width, int dst, int src) {
  emit_rex_w(out, width);
  out.push_back(static_cast<std::uint8_t>(0x01 + 8 * static_cast<int>(op)));
  out.push_back(modrm(3, static_cast<std::uint8_t>(src), static_cast<std::uint8_t>(dst)));
}

void emit_alu_reg_imm8(std::vector<std::uint8_t>& out, AluOp op, int width, int dst, std::int8_t imm) {
  emit_rex_w(out, width);
  out.push_back(0x83);
  out.push_back(modrm(3, static_cast<std::uint8_t>(op), static_cast<std::uint8_t>(dst)));
  out.push_back(static_cast<std::uint8_t>(imm));
}

void emit_alu_reg_imm32(std::vector<std::uint8_t>& out, AluOp op, int width, int dst, std::int32_t imm) {
  emit_rex_w(out, width);
  out.push_back(0x81);
  out.push_back(modrm(3, static_cast<std::uint8_t>(op), static_cast<std::uint8_t>(dst)));
  emit_le32(out, imm);
}

// Which addressing form a memory operand uses. The compiler accepts base+disp, SIB with and without
// an index, and RIP-relative, and each reaches different codegen, so pinning every operand to one of
// them (this generator used to emit nothing but [rbp+disp8]) left the rest untested.
enum class MemForm { kBaseDisp, kSibNoIndex, kSibIndex, kRipRelative };
constexpr int kMemFormCount = 4;

std::uint8_t sib(std::uint8_t scale_log2, std::uint8_t index, std::uint8_t base) {
  return static_cast<std::uint8_t>((scale_log2 << 6) | ((index & 7) << 3) | (base & 7));
}

// Emits the ModRM (plus SIB and displacement) for one memory operand, all forms resolving to
// kDataBase + disp. `trailing` is how many bytes the caller still appends after this, which
// RIP-relative needs because its displacement is measured from the end of the whole instruction.
// Chains are always assembled at kBase, which is what makes that computable here.
void emit_mem_operand(std::vector<std::uint8_t>& out, std::uint8_t reg_field, MemForm form,
                      std::int8_t disp, std::uint8_t scale_log2, std::size_t trailing) {
  switch (form) {
    case MemForm::kBaseDisp:
      // mod=01 even for disp==0: mod=00 with rm=101 is the RIP-relative encoding, not [rbp].
      out.push_back(modrm(1, reg_field, kMemBaseIndex));
      out.push_back(static_cast<std::uint8_t>(disp));
      break;
    case MemForm::kSibNoIndex:
      out.push_back(modrm(1, reg_field, 4));
      out.push_back(sib(0, 4, kMemBaseIndex));  // index=100 encodes "no index"
      out.push_back(static_cast<std::uint8_t>(disp));
      break;
    case MemForm::kSibIndex:
      out.push_back(modrm(1, reg_field, 4));
      out.push_back(sib(scale_log2, kMemIndexIndex, kMemBaseIndex));
      out.push_back(static_cast<std::uint8_t>(disp));
      break;
    case MemForm::kRipRelative: {
      out.push_back(modrm(0, reg_field, 5));
      const auto next_rip = kBase + out.size() + 4 + trailing;
      emit_le32(out, static_cast<std::int32_t>(kDataBase + static_cast<std::uint64_t>(disp) - next_rip));
      break;
    }
  }
}

void emit_alu_mem_reg(std::vector<std::uint8_t>& out, AluOp op, int width, std::int8_t disp, int src,
                      MemForm form, std::uint8_t scale_log2) {
  emit_rex_w(out, width);
  out.push_back(static_cast<std::uint8_t>(0x01 + 8 * static_cast<int>(op)));
  emit_mem_operand(out, static_cast<std::uint8_t>(src), form, disp, scale_log2, 0);
}

void emit_alu_reg_mem(std::vector<std::uint8_t>& out, AluOp op, int width, int dst, std::int8_t disp,
                      MemForm form, std::uint8_t scale_log2) {
  emit_rex_w(out, width);
  out.push_back(static_cast<std::uint8_t>(0x03 + 8 * static_cast<int>(op)));
  emit_mem_operand(out, static_cast<std::uint8_t>(dst), form, disp, scale_log2, 0);
}

void emit_alu_mem_imm8(std::vector<std::uint8_t>& out, AluOp op, int width, std::int8_t disp,
                       std::int8_t imm, MemForm form, std::uint8_t scale_log2) {
  emit_rex_w(out, width);
  out.push_back(0x83);
  emit_mem_operand(out, static_cast<std::uint8_t>(op), form, disp, scale_log2, 1);
  out.push_back(static_cast<std::uint8_t>(imm));
}

// SHL/SHR/SAR/ROL/ROR/RCL/RCR, mapped to their real ModRM /digit values (not contiguous: ROL=0,
// ROR=1, RCL=2, RCR=3, SHL=4, SHR=5, SAR=7 -- 6 is an undefined/alias slot, deliberately skipped).
enum class ShiftOp { kShl, kShr, kSar, kRol, kRor, kRcl, kRcr };
constexpr int kShiftOpCount = 7;
std::uint8_t shift_digit(ShiftOp op) {
  switch (op) {
    case ShiftOp::kRol: return 0;
    case ShiftOp::kRor: return 1;
    case ShiftOp::kRcl: return 2;
    case ShiftOp::kRcr: return 3;
    case ShiftOp::kShl: return 4;
    case ShiftOp::kShr: return 5;
    case ShiftOp::kSar: return 7;
  }
  return 0;
}

void emit_shift_reg_1(std::vector<std::uint8_t>& out, ShiftOp op, int width, int dst) {
  emit_rex_w(out, width);
  out.push_back(0xD1);
  out.push_back(modrm(3, shift_digit(op), static_cast<std::uint8_t>(dst)));
}

void emit_shift_reg_imm8(std::vector<std::uint8_t>& out, ShiftOp op, int width, int dst, std::uint8_t count) {
  emit_rex_w(out, width);
  out.push_back(0xC1);
  out.push_back(modrm(3, shift_digit(op), static_cast<std::uint8_t>(dst)));
  out.push_back(count);
}

void emit_shift_reg_cl(std::vector<std::uint8_t>& out, ShiftOp op, int width, int dst) {
  emit_rex_w(out, width);
  out.push_back(0xD3);
  out.push_back(modrm(3, shift_digit(op), static_cast<std::uint8_t>(dst)));
}

// A memory-operand shift (C1 /digit against [mem], imm8). BlockCompiler handles shifts on a register
// operand only, so it DECLINES this form -- which is exactly why it is here. It is the one thing the
// generator can emit that ends a compiled block early and hands the rest to JitExecutor's interpreter
// fallback, the boundary the always-compile lanes never reach. It reads and writes the data page like
// any other memory operand, so both engines running the same handler for it must leave the page equal.
void emit_shift_mem_imm8(std::vector<std::uint8_t>& out, ShiftOp op, int width, std::int8_t disp,
                         std::uint8_t count, MemForm form, std::uint8_t scale_log2) {
  emit_rex_w(out, width);
  out.push_back(0xC1);
  emit_mem_operand(out, shift_digit(op), form, disp, scale_log2, 1);
  out.push_back(count);
}

void emit_push_reg(std::vector<std::uint8_t>& out, int reg) {
  out.push_back(static_cast<std::uint8_t>(0x50 + reg));
}
void emit_pop_reg(std::vector<std::uint8_t>& out, int reg) {
  out.push_back(static_cast<std::uint8_t>(0x58 + reg));
}
void emit_push_imm8(std::vector<std::uint8_t>& out, std::int8_t imm) {
  out.push_back(0x6A);
  out.push_back(static_cast<std::uint8_t>(imm));
}
void emit_push_imm32(std::vector<std::uint8_t>& out, std::int32_t imm) {
  out.push_back(0x68);
  emit_le32(out, imm);
}
void emit_push_mem(std::vector<std::uint8_t>& out, std::int8_t disp, MemForm form, std::uint8_t scale_log2) {
  out.push_back(0xFF);
  emit_mem_operand(out, 6, form, disp, scale_log2, 0);
}
void emit_pop_mem(std::vector<std::uint8_t>& out, std::int8_t disp, MemForm form, std::uint8_t scale_log2) {
  out.push_back(0x8F);
  emit_mem_operand(out, 0, form, disp, scale_log2, 0);
}

// Register-operand forms BlockCompiler has no native codegen for, so it inlines each through the
// callout bridge (seven_jit_callout -> the interpreter's own handler) instead. INC/DEC are FF /0 and
// /1, NOT/NEG are F7 /2 and /3, TEST reg,reg is 85 /r. Every other form the generator emits is
// codegen'd directly, so before these were added the callout path had no differential coverage at
// all -- and it is exactly the path that has historically inlined instructions it should have
// terminated the block on (IRET, string ops), so a compiled-vs-interpreter check over it is the one
// worth having. All five are register-only, non-faulting, non-branching and interpreter-handled, so
// they keep both the always-fully-compiles and the never-faults invariants the lanes below depend on.
// INC/DEC/NOT/NEG and TEST write or ignore flags. The CMOVcc forms are here for the opposite
// direction: their result READS the flags a preceding native op left in state->rflags, so they are
// what exercises "a native flag write hands off correctly to a callout that consumes it" (CMOVE and
// CMOVNE read ZF, CMOVB reads CF). Both engines run the same interpreter handler for a callout, so
// CMOV can never diverge on its own semantics here -- it isolates the callout flag-input handoff.
enum class CalloutOp { kInc, kDec, kNot, kNeg, kTest, kCmovE, kCmovNE, kCmovB };
constexpr int kCalloutOpCount = 8;

void emit_callout_op(std::vector<std::uint8_t>& out, CalloutOp op, int width, int reg, int reg2) {
  emit_rex_w(out, width);
  switch (op) {
    case CalloutOp::kInc:
      out.push_back(0xFF);
      out.push_back(modrm(3, 0, static_cast<std::uint8_t>(reg)));
      break;
    case CalloutOp::kDec:
      out.push_back(0xFF);
      out.push_back(modrm(3, 1, static_cast<std::uint8_t>(reg)));
      break;
    case CalloutOp::kNot:
      out.push_back(0xF7);
      out.push_back(modrm(3, 2, static_cast<std::uint8_t>(reg)));
      break;
    case CalloutOp::kNeg:
      out.push_back(0xF7);
      out.push_back(modrm(3, 3, static_cast<std::uint8_t>(reg)));
      break;
    case CalloutOp::kTest:
      out.push_back(0x85);
      out.push_back(modrm(3, static_cast<std::uint8_t>(reg2), static_cast<std::uint8_t>(reg)));
      break;
    case CalloutOp::kCmovE:
      out.push_back(0x0F);
      out.push_back(0x44);
      out.push_back(modrm(3, static_cast<std::uint8_t>(reg), static_cast<std::uint8_t>(reg2)));
      break;
    case CalloutOp::kCmovNE:
      out.push_back(0x0F);
      out.push_back(0x45);
      out.push_back(modrm(3, static_cast<std::uint8_t>(reg), static_cast<std::uint8_t>(reg2)));
      break;
    case CalloutOp::kCmovB:
      out.push_back(0x0F);
      out.push_back(0x42);
      out.push_back(modrm(3, static_cast<std::uint8_t>(reg), static_cast<std::uint8_t>(reg2)));
      break;
  }
}

// One random instruction from the pool BlockCompiler is expected to ALWAYS compile (natively or
// via the callout bridge, never a decline) -- see the category list in BlockCompiler's class doc
// comment. Memory-operand shifts/rotates are deliberately excluded: they're the one category still
// in scope elsewhere that BlockCompiler declines (register operand only), so generating one here
// would violate the always-fully-compiles invariant these tests rely on rather than exercise a real
// gap.
void emit_random_instruction(std::vector<std::uint8_t>& out, Rng& rng) {
  std::uniform_int_distribution<int> category(0, 14);
  std::uniform_int_distribution<int> op_dist(0, kAluOpCount - 1);
  std::uniform_int_distribution<int> shift_op_dist(0, kShiftOpCount - 1);
  std::uniform_int_distribution<int> callout_op_dist(0, kCalloutOpCount - 1);
  std::uniform_int_distribution<std::int32_t> imm32_dist(INT32_MIN, INT32_MAX);
  std::uniform_int_distribution<int> imm8_dist(-128, 127);
  std::uniform_int_distribution<int> disp_dist(0, 127);
  std::uniform_int_distribution<int> count_dist(0, 63);
  std::uniform_int_distribution<int> form_dist(0, kMemFormCount - 1);
  std::uniform_int_distribution<int> scale_dist(0, 3);

  const int width = pick_width(rng);
  const auto op = static_cast<AluOp>(op_dist(rng));
  const auto shift_op = static_cast<ShiftOp>(shift_op_dist(rng));
  const auto form = static_cast<MemForm>(form_dist(rng));
  const auto scale = static_cast<std::uint8_t>(scale_dist(rng));

  switch (category(rng)) {
    case 0: emit_alu_reg_reg(out, op, width, pick_reg(rng), pick_reg(rng)); break;
    case 1: emit_alu_reg_imm8(out, op, width, pick_reg(rng), static_cast<std::int8_t>(imm8_dist(rng))); break;
    case 2: emit_alu_reg_imm32(out, op, width, pick_reg(rng), imm32_dist(rng)); break;
    case 3: emit_alu_mem_reg(out, op, width, static_cast<std::int8_t>(disp_dist(rng)), pick_reg(rng), form, scale); break;
    case 4: emit_alu_reg_mem(out, op, width, pick_reg(rng), static_cast<std::int8_t>(disp_dist(rng)), form, scale); break;
    case 5: emit_alu_mem_imm8(out, op, width, static_cast<std::int8_t>(disp_dist(rng)), static_cast<std::int8_t>(imm8_dist(rng)), form, scale); break;
    case 6: emit_shift_reg_1(out, shift_op, width, pick_reg(rng)); break;
    case 7: emit_shift_reg_imm8(out, shift_op, width, pick_reg(rng), static_cast<std::uint8_t>(count_dist(rng))); break;
    case 8: emit_shift_reg_cl(out, shift_op, width, pick_reg(rng)); break;
    case 9: emit_push_reg(out, pick_reg(rng)); break;
    case 10: emit_push_imm32(out, imm32_dist(rng)); break;
    case 11: emit_push_mem(out, static_cast<std::int8_t>(disp_dist(rng)), form, scale); break;
    case 12: emit_pop_mem(out, static_cast<std::int8_t>(disp_dist(rng)), form, scale); break;
    case 13: emit_pop_reg(out, pick_reg(rng)); break;
    case 14:
    default: emit_callout_op(out, static_cast<CalloutOp>(callout_op_dist(rng)), width, pick_reg(rng), pick_reg(rng)); break;
  }
}

std::vector<std::uint8_t> generate_chain_bytes(Rng& rng, int length) {
  std::vector<std::uint8_t> bytes;
  for (int i = 0; i < length; ++i) emit_random_instruction(bytes, rng);
  return bytes;
}

// Same as generate_chain_bytes but splices one BlockCompiler-declined memory-operand shift in at a
// random position, so the chain is guaranteed to make JitExecutor end a block early and resume after
// an interpreter step. emit_random_instruction never produces a declined form on its own, so this
// injected one is the only decline in the chain.
std::vector<std::uint8_t> generate_chain_with_a_decline(Rng& rng, int length) {
  std::uniform_int_distribution<int> shift_op_dist(0, kShiftOpCount - 1);
  std::uniform_int_distribution<int> count_dist(0, 63);
  std::uniform_int_distribution<int> disp_dist(0, 127);
  std::uniform_int_distribution<int> form_dist(0, kMemFormCount - 1);
  std::uniform_int_distribution<int> scale_dist(0, 3);
  std::uniform_int_distribution<int> pos_dist(0, length);

  const int insert_at = pos_dist(rng);
  std::vector<std::uint8_t> bytes;
  const auto splice = [&] {
    emit_shift_mem_imm8(bytes, static_cast<ShiftOp>(shift_op_dist(rng)), pick_width(rng),
                        static_cast<std::int8_t>(disp_dist(rng)), static_cast<std::uint8_t>(count_dist(rng)),
                        static_cast<MemForm>(form_dist(rng)), static_cast<std::uint8_t>(scale_dist(rng)));
  };
  for (int i = 0; i < length; ++i) {
    if (i == insert_at) splice();
    emit_random_instruction(bytes, rng);
  }
  if (insert_at == length) splice();
  return bytes;
}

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

std::string hex_dump(const std::vector<std::uint8_t>& bytes) {
  std::ostringstream out;
  out << std::hex;
  for (const auto b : bytes) out << static_cast<int>(b) << ' ';
  return out.str();
}

void map_fuzz_regions(seven::Memory& memory) {
  // Only the code page is executable. The data and stack pages are read/write, which is both the
  // realistic layout and the one that actually exercises the compiler's inline store: a write to an
  // executable page is always pushed down the slow path so it can move the code epoch, so mapping
  // everything RWX (which is what this used to do) left the emitted store unreached by every trial.
  memory.map(kBase, 0x1000);
  memory.map(kDataBase, 0x1000, seven::kMemoryPermissionReadWrite);
  memory.map(kStackMid - 0x1000, 0x2000, seven::kMemoryPermissionReadWrite);
}

constexpr std::uint64_t kDefaultSeed = 0xC0FFEE'1234ull;
constexpr int kTrials = 100000;
constexpr int kMinChainLength = 1;
constexpr int kMaxChainLength = 8;

}  // namespace

TEST(KuberaJitFuzz, RandomStraightLineChainsMatchInterpreter) {
  Rng rng(kDefaultSeed);
  std::uniform_int_distribution<int> length_dist(kMinChainLength, kMaxChainLength);

  for (int trial = 0; trial < kTrials; ++trial) {
    const int length = length_dist(rng);
    const auto bytes = generate_chain_bytes(rng, length);
    const auto instrs = decode_all(bytes);
    ASSERT_EQ(instrs.size(), static_cast<std::size_t>(length))
        << "trial " << trial << " failed to decode back to " << length << " instructions: " << hex_dump(bytes);

    std::vector<const iced_x86::Instruction*> instr_ptrs;
    std::vector<std::uint64_t> dead_masks;
    liveness_for(instrs, instr_ptrs, dead_masks);

    seven_jit::BlockCompiler compiler;
    const auto compiled = compiler.compile(instr_ptrs, dead_masks);
    ASSERT_TRUE(compiled.has_value())
        << "trial " << trial << " declined entirely: " << hex_dump(bytes);
    ASSERT_EQ(compiled->instructions_compiled(), instrs.size())
        << "trial " << trial << " partial-prefix stop, expected full compile: " << hex_dump(bytes);

    seven::CpuState jit_state = fuzz_seed_state();
    seven::Memory jit_memory{};
    map_fuzz_regions(jit_memory);
    const auto jit_result = compiled->run(jit_state, jit_memory);
    ASSERT_EQ(jit_result.instructions_completed, instrs.size())
        << "trial " << trial << " compiled block faulted unexpectedly: " << hex_dump(bytes);

    seven::CpuState interp_state = fuzz_seed_state();
    seven::Memory interp_memory{};
    map_fuzz_regions(interp_memory);
    ASSERT_TRUE(interp_memory.write(kBase, bytes.data(), bytes.size()));
    seven::Executor executor{};
    const auto interp_result = executor.run(interp_state, interp_memory, instrs.size());
    ASSERT_EQ(interp_result.reason, seven::StopReason::execution_limit)
        << "trial " << trial << " interpreter faulted unexpectedly: " << hex_dump(bytes);

    for (std::size_t i = 0; i < 16; ++i) {
      EXPECT_EQ(jit_state.gpr[i], interp_state.gpr[i])
          << "trial " << trial << " gpr[" << i << "], seed 0x" << std::hex << kDefaultSeed
          << ", bytes: " << hex_dump(bytes);
    }
    EXPECT_EQ(jit_state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask)
        << "trial " << trial << " rflags, seed 0x" << std::hex << kDefaultSeed << ", bytes: " << hex_dump(bytes);

    std::array<std::uint8_t, 0x1000> jit_data{};
    std::array<std::uint8_t, 0x1000> interp_data{};
    ASSERT_TRUE(jit_memory.read(kDataBase, jit_data.data(), jit_data.size()));
    ASSERT_TRUE(interp_memory.read(kDataBase, interp_data.data(), interp_data.size()));
    EXPECT_EQ(jit_data, interp_data) << "trial " << trial << " data page mismatch, bytes: " << hex_dump(bytes);

    std::array<std::uint8_t, 0x2000> jit_stack{};
    std::array<std::uint8_t, 0x2000> interp_stack{};
    ASSERT_TRUE(jit_memory.read(kStackMid - 0x1000, jit_stack.data(), jit_stack.size()));
    ASSERT_TRUE(interp_memory.read(kStackMid - 0x1000, interp_stack.data(), interp_stack.size()));
    EXPECT_EQ(jit_stack, interp_stack) << "trial " << trial << " stack mismatch, bytes: " << hex_dump(bytes);
  }
}

// Same random straight-line chains, but with a no-op access hook installed on both engines. A hook
// sets Memory::jit_fast_path_blocked, which forces every compiled memory access down the slow-path
// trampoline (seven_jit_mem_read/write -> Memory::read/write -> access_allowed) instead of the inline
// jit_tlb fast path the lane above exercises. No existing fuzz lane installs a hook, passthrough or
// MMIO region at all, so the slow path's agreement with the interpreter under a config had no
// randomized coverage -- which is the same blind spot the write-only-passthrough SMC bug lived in.
// The hook allows every access (returns true) and only counts, so semantics are unchanged and any
// divergence is a genuine slow-path bug; the count assertion proves the slow path was actually taken
// rather than the whole thing silently no-opping.
TEST(KuberaJitFuzz, RandomStraightLineChainsMatchInterpreterUnderAnAccessHook) {
  Rng rng(kDefaultSeed);
  std::uniform_int_distribution<int> length_dist(kMinChainLength, kMaxChainLength);

  std::uint64_t total_hook_calls = 0;
  for (int trial = 0; trial < kTrials / 4; ++trial) {
    const int length = length_dist(rng);
    const auto bytes = generate_chain_bytes(rng, length);
    const auto instrs = decode_all(bytes);
    ASSERT_EQ(instrs.size(), static_cast<std::size_t>(length))
        << "trial " << trial << " failed to decode back to " << length << " instructions: " << hex_dump(bytes);

    std::vector<const iced_x86::Instruction*> instr_ptrs;
    std::vector<std::uint64_t> dead_masks;
    liveness_for(instrs, instr_ptrs, dead_masks);

    seven_jit::BlockCompiler compiler;
    const auto compiled = compiler.compile(instr_ptrs, dead_masks);
    ASSERT_TRUE(compiled.has_value()) << "trial " << trial << " declined entirely: " << hex_dump(bytes);
    ASSERT_EQ(compiled->instructions_compiled(), instrs.size())
        << "trial " << trial << " partial-prefix stop, expected full compile: " << hex_dump(bytes);

    std::uint64_t jit_hook_calls = 0;
    seven::CpuState jit_state = fuzz_seed_state();
    seven::Memory jit_memory{};
    map_fuzz_regions(jit_memory);
    (void)jit_memory.add_access_hook([&](const seven::MemoryAccessEvent&) { ++jit_hook_calls; return true; },
                               std::nullopt,
                               static_cast<seven::MemoryAccessKindMask>(seven::bit(seven::MemoryAccessKind::data_read) | seven::bit(seven::MemoryAccessKind::data_write)));
    const auto jit_result = compiled->run(jit_state, jit_memory);
    ASSERT_EQ(jit_result.instructions_completed, instrs.size())
        << "trial " << trial << " compiled block faulted unexpectedly: " << hex_dump(bytes);

    std::uint64_t interp_hook_calls = 0;
    seven::CpuState interp_state = fuzz_seed_state();
    seven::Memory interp_memory{};
    map_fuzz_regions(interp_memory);
    ASSERT_TRUE(interp_memory.write(kBase, bytes.data(), bytes.size()));
    (void)interp_memory.add_access_hook([&](const seven::MemoryAccessEvent&) { ++interp_hook_calls; return true; },
                                  std::nullopt,
                               static_cast<seven::MemoryAccessKindMask>(seven::bit(seven::MemoryAccessKind::data_read) | seven::bit(seven::MemoryAccessKind::data_write)));
    seven::Executor executor{};
    const auto interp_result = executor.run(interp_state, interp_memory, instrs.size());
    ASSERT_EQ(interp_result.reason, seven::StopReason::execution_limit)
        << "trial " << trial << " interpreter faulted unexpectedly: " << hex_dump(bytes);

    for (std::size_t i = 0; i < 16; ++i) {
      EXPECT_EQ(jit_state.gpr[i], interp_state.gpr[i])
          << "trial " << trial << " gpr[" << i << "] under hook, seed 0x" << std::hex << kDefaultSeed
          << ", bytes: " << hex_dump(bytes);
    }
    EXPECT_EQ(jit_state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask)
        << "trial " << trial << " rflags under hook, bytes: " << hex_dump(bytes);

    std::array<std::uint8_t, 0x1000> jit_data{};
    std::array<std::uint8_t, 0x1000> interp_data{};
    ASSERT_TRUE(jit_memory.read_unchecked(kDataBase, jit_data.data(), jit_data.size()));
    ASSERT_TRUE(interp_memory.read_unchecked(kDataBase, interp_data.data(), interp_data.size()));
    EXPECT_EQ(jit_data, interp_data) << "trial " << trial << " data page mismatch under hook, bytes: " << hex_dump(bytes);

    std::array<std::uint8_t, 0x2000> jit_stack{};
    std::array<std::uint8_t, 0x2000> interp_stack{};
    ASSERT_TRUE(jit_memory.read_unchecked(kStackMid - 0x1000, jit_stack.data(), jit_stack.size()));
    ASSERT_TRUE(interp_memory.read_unchecked(kStackMid - 0x1000, interp_stack.data(), interp_stack.size()));
    EXPECT_EQ(jit_stack, interp_stack) << "trial " << trial << " stack mismatch under hook, bytes: " << hex_dump(bytes);

    EXPECT_EQ(jit_hook_calls, interp_hook_calls)
        << "trial " << trial << " the hook saw a different number of accesses from each engine, bytes: " << hex_dump(bytes);
    total_hook_calls += jit_hook_calls;
  }
  EXPECT_GT(total_hook_calls, 0u) << "the access hook never fired -- the slow path was not exercised at all";
}

// Self-modifying-code fuzzing: generalizes the hand-written SMC tests
// (InvalidatesCacheOnSelfModifyingWrite, HintedSuccessorStillDetectsSelfModifyingWriteBeforeReuse in
// kubera_jit_executor_tests.cpp) across many random block shapes instead of one or two fixed
// chains. Each trial builds TWO same-length-per-position ALU chains (chain A and chain B) -- for
// each position, a random width/register pair is picked once, then a DIFFERENT random op for A vs
// B at that same width/registers, which guarantees identical encoded length per instruction (same
// ModRM, same REX-or-not) without needing a general byte-length search. Runs chain A through
// JitExecutor (populating the cache), overwrites the SAME code address with chain B's bytes, runs
// again from the same rip on the SAME evolving CpuState, and compares the result against an
// interpreter that simply keeps interpreting: first chain A, then (after the same overwrite) chain
// B, on its own separately-evolving state. If JitExecutor failed to notice the code changed and
// replayed the stale compiled block for chain A instead of picking up chain B, this comparison
// would diverge.
TEST(KuberaJitFuzz, RandomSelfModifyingChainsMatchInterpreter) {
  Rng rng(kDefaultSeed ^ 0x5EED'0000ull);
  std::uniform_int_distribution<int> length_dist(kMinChainLength, kMaxChainLength);
  std::uniform_int_distribution<int> op_dist(0, kAluOpCount - 1);

  for (int trial = 0; trial < kTrials / 4; ++trial) {
    const int length = length_dist(rng);
    std::vector<std::uint8_t> bytes_a;
    std::vector<std::uint8_t> bytes_b;
    for (int i = 0; i < length; ++i) {
      const int width = pick_width(rng);
      const int reg1 = pick_reg(rng);
      const int reg2 = pick_reg(rng);
      const auto op_a = static_cast<AluOp>(op_dist(rng));
      auto op_b = static_cast<AluOp>(op_dist(rng));
      while (op_b == op_a) op_b = static_cast<AluOp>(op_dist(rng));

      emit_alu_reg_reg(bytes_a, op_a, width, reg1, reg2);
      emit_alu_reg_reg(bytes_b, op_b, width, reg1, reg2);
    }
    ASSERT_EQ(bytes_a.size(), bytes_b.size()) << "same width/registers must encode to the same length";

    seven::CpuState jit_state = fuzz_seed_state();
    seven::Memory jit_memory{};
    map_fuzz_regions(jit_memory);
    ASSERT_TRUE(jit_memory.write(kBase, bytes_a.data(), bytes_a.size()));
    seven_jit::JitExecutor jit_executor;
    jit_state.rip = kBase;
    const auto first_result = jit_executor.run(jit_state, jit_memory, static_cast<std::size_t>(length));
    ASSERT_EQ(first_result.reason, seven::StopReason::execution_limit) << "trial " << trial;
    const auto compiles_before = jit_executor.compile_count();

    ASSERT_TRUE(jit_memory.write(kBase, bytes_b.data(), bytes_b.size()));
    jit_state.rip = kBase;
    const auto second_result = jit_executor.run(jit_state, jit_memory, static_cast<std::size_t>(length));
    ASSERT_EQ(second_result.reason, seven::StopReason::execution_limit) << "trial " << trial;
    EXPECT_GT(jit_executor.compile_count(), compiles_before)
        << "trial " << trial << " chain B must force a real recompile, not replay chain A's stale block";

    seven::CpuState interp_state = fuzz_seed_state();
    seven::Memory interp_memory{};
    map_fuzz_regions(interp_memory);
    ASSERT_TRUE(interp_memory.write(kBase, bytes_a.data(), bytes_a.size()));
    seven::Executor executor{};
    interp_state.rip = kBase;
    const auto interp_first = executor.run(interp_state, interp_memory, static_cast<std::size_t>(length));
    ASSERT_EQ(interp_first.reason, seven::StopReason::execution_limit) << "trial " << trial;

    ASSERT_TRUE(interp_memory.write(kBase, bytes_b.data(), bytes_b.size()));
    interp_state.rip = kBase;
    const auto interp_second = executor.run(interp_state, interp_memory, static_cast<std::size_t>(length));
    ASSERT_EQ(interp_second.reason, seven::StopReason::execution_limit) << "trial " << trial;

    for (std::size_t i = 0; i < 16; ++i) {
      EXPECT_EQ(jit_state.gpr[i], interp_state.gpr[i])
          << "trial " << trial << " gpr[" << i << "] after SMC, seed 0x" << std::hex
          << (kDefaultSeed ^ 0x5EED'0000ull) << ", A: " << hex_dump(bytes_a) << ", B: " << hex_dump(bytes_b);
    }
    EXPECT_EQ(jit_state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask)
        << "trial " << trial << " rflags after SMC";
  }
}

// Both lanes above require that nothing faults, so neither says anything about the case an
// embedder's isolation actually rests on: when an access is refused, is it refused the same way in
// both engines? A compiled block that faults one instruction later than the interpreter has run an
// access the guest was not entitled to.
//
// Same chains, but rbp's page is read-only, so a large share of the generated stores are refused.
// The interesting comparison is no longer the final state alone but where each engine stopped.
TEST(KuberaJitFuzz, RandomChainsFaultAtTheSamePlaceAsTheInterpreter) {
  Rng rng(kDefaultSeed ^ 0x0DD0'FACEull);
  std::uniform_int_distribution<int> length_dist(kMinChainLength, kMaxChainLength);

  const auto map_regions = [](seven::Memory& memory) {
    memory.map(kBase, 0x1000);
    memory.map(kDataBase, 0x1000, static_cast<seven::MemoryPermissionMask>(seven::MemoryPermission::read));
    memory.map(kStackMid - 0x1000, 0x2000, seven::kMemoryPermissionReadWrite);
  };

  int refused = 0;
  for (int trial = 0; trial < kTrials; ++trial) {
    const int length = length_dist(rng);
    const auto bytes = generate_chain_bytes(rng, length);
    const auto instrs = decode_all(bytes);
    ASSERT_EQ(instrs.size(), static_cast<std::size_t>(length));

    std::vector<const iced_x86::Instruction*> instr_ptrs;
    std::vector<std::uint64_t> dead_masks;
    liveness_for(instrs, instr_ptrs, dead_masks);

    seven_jit::BlockCompiler compiler;
    const auto compiled = compiler.compile(instr_ptrs, dead_masks);
    ASSERT_TRUE(compiled.has_value()) << "trial " << trial << " declined: " << hex_dump(bytes);
    ASSERT_EQ(compiled->instructions_compiled(), instrs.size());

    seven::CpuState jit_state = fuzz_seed_state();
    seven::Memory jit_memory{};
    map_regions(jit_memory);
    const auto jit_result = compiled->run(jit_state, jit_memory);

    seven::CpuState interp_state = fuzz_seed_state();
    seven::Memory interp_memory{};
    map_regions(interp_memory);
    ASSERT_TRUE(interp_memory.write(kBase, bytes.data(), bytes.size()));
    seven::Executor executor{};
    const auto interp_result = executor.run(interp_state, interp_memory, instrs.size());

    const bool interp_faulted = interp_result.reason != seven::StopReason::execution_limit;
    if (interp_faulted) ++refused;

    ASSERT_EQ(jit_result.fault_address.has_value(), interp_faulted)
        << "trial " << trial << " one engine faulted and the other did not: " << hex_dump(bytes);
    ASSERT_EQ(jit_result.instructions_completed, interp_result.retired)
        << "trial " << trial << " engines stopped at different instructions: " << hex_dump(bytes);

    for (std::size_t i = 0; i < 16; ++i) {
      EXPECT_EQ(jit_state.gpr[i], interp_state.gpr[i])
          << "trial " << trial << " gpr[" << i << "], bytes: " << hex_dump(bytes);
    }
    // rip is deliberately not compared. A CompiledBlock leaves it alone and JitExecutor advances it
    // afterwards from instructions_completed, which is the value checked above, so at this level the
    // two engines are not describing the same thing.
    EXPECT_EQ(jit_state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask)
        << "trial " << trial << " rflags, bytes: " << hex_dump(bytes);

    std::array<std::uint8_t, 0x1000> jit_data{};
    std::array<std::uint8_t, 0x1000> interp_data{};
    ASSERT_TRUE(jit_memory.read(kDataBase, jit_data.data(), jit_data.size()));
    ASSERT_TRUE(interp_memory.read(kDataBase, interp_data.data(), interp_data.size()));
    EXPECT_EQ(jit_data, interp_data)
        << "trial " << trial << " read-only page differs, bytes: " << hex_dump(bytes);

    std::array<std::uint8_t, 0x2000> jit_stack{};
    std::array<std::uint8_t, 0x2000> interp_stack{};
    ASSERT_TRUE(jit_memory.read(kStackMid - 0x1000, jit_stack.data(), jit_stack.size()));
    ASSERT_TRUE(interp_memory.read(kStackMid - 0x1000, interp_stack.data(), interp_stack.size()));
    EXPECT_EQ(jit_stack, interp_stack) << "trial " << trial << " stack, bytes: " << hex_dump(bytes);
  }

  // A lane where nothing was ever refused would compare two engines doing the same easy thing.
  EXPECT_GT(refused, 0) << "no generated chain was ever refused, so this lane tested nothing new";
}

// The lane above refuses stores on a mapped-but-read-only page, which exercises the permission gate.
// It never generates an address OUTSIDE the mapped region, so the OTHER half of the bounds check --
// an operand landing on an unmapped page, or a wide access straddling the mapped boundary into one --
// went unrandomized for data operands (only hostile-rsp hand-tests reached it, and only on the
// stack). Those hit different fast-path gates than a permission refusal: the jit_tlb slot-mismatch
// for an unmapped page and the single-page range check for a straddle, both routing to the slow path.
// Here rbp sits 0x40 bytes short of the data page's end, so a [rbp+disp] operand with a large enough
// displacement, or a wide access crossing the boundary, reaches the unmapped page past the data
// region. In-bounds operands still succeed, so it is a mix -- and the compiled block is obligated to
// fault on exactly the accesses the interpreter refuses, never one instruction later (which would
// mean it read or wrote memory the guest was never entitled to) and never one earlier.
TEST(KuberaJitFuzz, RandomChainsFaultTogetherWhenOperandsRunOutOfBounds) {
  Rng rng(kDefaultSeed ^ 0x00B0'0B00ull);
  std::uniform_int_distribution<int> length_dist(kMinChainLength, kMaxChainLength);

  const auto seed = [] {
    auto s = fuzz_seed_state();
    s.gpr[5] = kDataBase + 0x0FC0;  // rbp, near the data-page boundary
    return s;
  };
  const auto map_regions = [](seven::Memory& memory) {
    memory.map(kBase, 0x1000);
    memory.map(kDataBase, 0x1000, seven::kMemoryPermissionReadWrite);
    memory.map(kStackMid - 0x1000, 0x2000, seven::kMemoryPermissionReadWrite);
  };

  int faulted = 0;
  for (int trial = 0; trial < kTrials; ++trial) {
    const int length = length_dist(rng);
    const auto bytes = generate_chain_bytes(rng, length);
    const auto instrs = decode_all(bytes);
    ASSERT_EQ(instrs.size(), static_cast<std::size_t>(length));

    std::vector<const iced_x86::Instruction*> instr_ptrs;
    std::vector<std::uint64_t> dead_masks;
    liveness_for(instrs, instr_ptrs, dead_masks);

    seven_jit::BlockCompiler compiler;
    const auto compiled = compiler.compile(instr_ptrs, dead_masks);
    ASSERT_TRUE(compiled.has_value()) << "trial " << trial << " declined: " << hex_dump(bytes);
    ASSERT_EQ(compiled->instructions_compiled(), instrs.size());

    seven::CpuState jit_state = seed();
    seven::Memory jit_memory{};
    map_regions(jit_memory);
    const auto jit_result = compiled->run(jit_state, jit_memory);

    seven::CpuState interp_state = seed();
    seven::Memory interp_memory{};
    map_regions(interp_memory);
    ASSERT_TRUE(interp_memory.write(kBase, bytes.data(), bytes.size()));
    seven::Executor executor{};
    const auto interp_result = executor.run(interp_state, interp_memory, instrs.size());

    const bool interp_faulted = interp_result.reason != seven::StopReason::execution_limit;
    if (interp_faulted) ++faulted;

    ASSERT_EQ(jit_result.fault_address.has_value(), interp_faulted)
        << "trial " << trial << " one engine faulted and the other did not: " << hex_dump(bytes);
    ASSERT_EQ(jit_result.instructions_completed, interp_result.retired)
        << "trial " << trial << " engines stopped at different instructions: " << hex_dump(bytes);

    for (std::size_t i = 0; i < 16; ++i) {
      EXPECT_EQ(jit_state.gpr[i], interp_state.gpr[i])
          << "trial " << trial << " gpr[" << i << "], bytes: " << hex_dump(bytes);
    }
    EXPECT_EQ(jit_state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask)
        << "trial " << trial << " rflags, bytes: " << hex_dump(bytes);

    std::array<std::uint8_t, 0x1000> jit_data{};
    std::array<std::uint8_t, 0x1000> interp_data{};
    ASSERT_TRUE(jit_memory.read(kDataBase, jit_data.data(), jit_data.size()));
    ASSERT_TRUE(interp_memory.read(kDataBase, interp_data.data(), interp_data.size()));
    EXPECT_EQ(jit_data, interp_data) << "trial " << trial << " data page differs: " << hex_dump(bytes);

    std::array<std::uint8_t, 0x2000> jit_stack{};
    std::array<std::uint8_t, 0x2000> interp_stack{};
    ASSERT_TRUE(jit_memory.read(kStackMid - 0x1000, jit_stack.data(), jit_stack.size()));
    ASSERT_TRUE(interp_memory.read(kStackMid - 0x1000, interp_stack.data(), interp_stack.size()));
    EXPECT_EQ(jit_stack, interp_stack) << "trial " << trial << " stack: " << hex_dump(bytes);
  }

  EXPECT_GT(faulted, 0) << "no chain ever ran out of bounds, so the bounds-check fault path went untested";
}

// The lane above drives BlockCompiler directly, which leaves rip alone -- JitExecutor is what
// advances it, by summing the lengths of however many instructions actually retired. On the fault
// path that sum is the only thing deciding which guest bytes run next, and until now it was covered
// only by a handful of hand-written cases. A rip that comes out one instruction off after a refused
// store puts the guest somewhere it never asked to be.
//
// So: same chains, same read-only data page, but through the full JitExecutor (cache, block
// chaining, fault path) against the interpreter, and this time rip is part of the comparison.
TEST(KuberaJitFuzz, JitExecutorAndInterpreterAgreeAcrossRefusedStores) {
  Rng rng(kDefaultSeed ^ 0x1CE0'BEEFull);
  std::uniform_int_distribution<int> length_dist(kMinChainLength, kMaxChainLength);

  const auto map_regions = [](seven::Memory& memory, const std::vector<std::uint8_t>& bytes) {
    memory.map(kBase, 0x1000);
    if (!memory.write(kBase, bytes.data(), bytes.size())) return false;
    memory.map(kDataBase, 0x1000, static_cast<seven::MemoryPermissionMask>(seven::MemoryPermission::read));
    memory.map(kStackMid - 0x1000, 0x2000, seven::kMemoryPermissionReadWrite);
    return true;
  };

  int refused = 0;
  for (int trial = 0; trial < kTrials; ++trial) {
    const int length = length_dist(rng);
    const auto bytes = generate_chain_bytes(rng, length);
    const auto instrs = decode_all(bytes);
    ASSERT_EQ(instrs.size(), static_cast<std::size_t>(length));

    seven::Memory jit_memory{};
    ASSERT_TRUE(map_regions(jit_memory, bytes));
    seven::CpuState jit_state = fuzz_seed_state();
    seven_jit::JitExecutor jit_executor;
    const auto jit_result = jit_executor.run(jit_state, jit_memory, instrs.size());

    seven::Memory interp_memory{};
    ASSERT_TRUE(map_regions(interp_memory, bytes));
    seven::CpuState interp_state = fuzz_seed_state();
    seven::Executor interpreter{};
    const auto interp_result = interpreter.run(interp_state, interp_memory, instrs.size());

    if (interp_result.reason != seven::StopReason::execution_limit) ++refused;

    ASSERT_EQ(static_cast<int>(jit_result.reason), static_cast<int>(interp_result.reason))
        << "trial " << trial << " stop reasons differ: " << hex_dump(bytes);
    ASSERT_EQ(jit_result.retired, interp_result.retired)
        << "trial " << trial << " retired counts differ: " << hex_dump(bytes);
    EXPECT_EQ(jit_state.rip, interp_state.rip)
        << "trial " << trial << " rip differs, so the two would run different bytes next: "
        << hex_dump(bytes);

    for (std::size_t i = 0; i < 16; ++i) {
      EXPECT_EQ(jit_state.gpr[i], interp_state.gpr[i])
          << "trial " << trial << " gpr[" << i << "]: " << hex_dump(bytes);
    }
    EXPECT_EQ(jit_state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask)
        << "trial " << trial << " rflags: " << hex_dump(bytes);

    std::array<std::uint8_t, 0x2000> jit_stack{};
    std::array<std::uint8_t, 0x2000> interp_stack{};
    ASSERT_TRUE(jit_memory.read(kStackMid - 0x1000, jit_stack.data(), jit_stack.size()));
    ASSERT_TRUE(interp_memory.read(kStackMid - 0x1000, interp_stack.data(), interp_stack.size()));
    EXPECT_EQ(jit_stack, interp_stack) << "trial " << trial << " stack: " << hex_dump(bytes);
  }

  EXPECT_GT(refused, 0) << "no chain was ever refused, so the fault path went untested";
}

// Guards the premise of the lane below: BlockCompiler must decline the memory-operand shift, or the
// fallback path never gets exercised. [native add][declined mem-shift] has to compile to exactly one
// instruction -- the add -- with the block ending at the shift.
TEST(KuberaJitFuzz, AMemoryOperandShiftIsDeclinedSoTheFallbackLaneHasSomethingToTest) {
  std::vector<std::uint8_t> bytes;
  emit_alu_reg_reg(bytes, AluOp::kAdd, 8, kGprPool[0], kGprPool[1]);
  emit_shift_mem_imm8(bytes, ShiftOp::kShl, 8, 0x10, 3, MemForm::kBaseDisp, 0);

  const auto instrs = decode_all(bytes);
  ASSERT_EQ(instrs.size(), 2u);
  std::vector<const iced_x86::Instruction*> instr_ptrs;
  std::vector<std::uint64_t> dead_masks;
  liveness_for(instrs, instr_ptrs, dead_masks);

  seven_jit::BlockCompiler compiler{};
  const auto block = compiler.compile(instr_ptrs, dead_masks);
  ASSERT_TRUE(block.has_value());
  EXPECT_EQ(block->instructions_compiled(), 1u)
      << "the memory-operand shift compiled instead of being declined, so the fallback lane below "
         "tests nothing new";
}

// Every lane so far generates only forms BlockCompiler fully compiles, so JitExecutor's interpreter
// fallback -- end the block early on a declined instruction, run that one through the interpreter,
// resume compiling after it -- had no randomized coverage. That boundary is where state has to be
// handed off intact in both directions: the compiled prefix's register/flag/memory writes have to be
// visible to the interpreter step, and the interpreter step's writes have to be visible to the
// resumed block. generate_chain_with_a_decline splices exactly one declined memory-operand shift into
// each chain to force it, and the data page is writable here (unlike the refused-stores lane) so the
// declined instruction genuinely runs and its memory effect is part of what gets compared.
TEST(KuberaJitFuzz, JitExecutorAgreesWithInterpreterAcrossADeclinedInstruction) {
  Rng rng(kDefaultSeed ^ 0xDEC1'11E5ull);
  std::uniform_int_distribution<int> length_dist(kMinChainLength, kMaxChainLength);

  const auto map_regions = [](seven::Memory& memory, const std::vector<std::uint8_t>& bytes) {
    memory.map(kBase, 0x1000);
    if (!memory.write(kBase, bytes.data(), bytes.size())) return false;
    memory.map(kDataBase, 0x1000, seven::kMemoryPermissionReadWrite);
    memory.map(kStackMid - 0x1000, 0x2000, seven::kMemoryPermissionReadWrite);
    return true;
  };

  for (int trial = 0; trial < kTrials; ++trial) {
    const int length = length_dist(rng);
    const auto bytes = generate_chain_with_a_decline(rng, length);
    const auto instrs = decode_all(bytes);
    ASSERT_EQ(instrs.size(), static_cast<std::size_t>(length) + 1)
        << "trial " << trial << " decoded to an unexpected count: " << hex_dump(bytes);

    seven::Memory jit_memory{};
    ASSERT_TRUE(map_regions(jit_memory, bytes));
    seven::CpuState jit_state = fuzz_seed_state();
    seven_jit::JitExecutor jit_executor;
    const auto jit_result = jit_executor.run(jit_state, jit_memory, instrs.size());

    seven::Memory interp_memory{};
    ASSERT_TRUE(map_regions(interp_memory, bytes));
    seven::CpuState interp_state = fuzz_seed_state();
    seven::Executor interpreter{};
    const auto interp_result = interpreter.run(interp_state, interp_memory, instrs.size());

    ASSERT_EQ(static_cast<int>(jit_result.reason), static_cast<int>(interp_result.reason))
        << "trial " << trial << " stop reasons differ: " << hex_dump(bytes);
    ASSERT_EQ(jit_result.retired, interp_result.retired)
        << "trial " << trial << " retired counts differ: " << hex_dump(bytes);
    EXPECT_EQ(jit_state.rip, interp_state.rip)
        << "trial " << trial << " rip differs after the fallback: " << hex_dump(bytes);

    for (std::size_t i = 0; i < 16; ++i) {
      EXPECT_EQ(jit_state.gpr[i], interp_state.gpr[i])
          << "trial " << trial << " gpr[" << i << "]: " << hex_dump(bytes);
    }
    EXPECT_EQ(jit_state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask)
        << "trial " << trial << " rflags: " << hex_dump(bytes);

    std::array<std::uint8_t, 0x1000> jit_data{};
    std::array<std::uint8_t, 0x1000> interp_data{};
    ASSERT_TRUE(jit_memory.read(kDataBase, jit_data.data(), jit_data.size()));
    ASSERT_TRUE(interp_memory.read(kDataBase, interp_data.data(), interp_data.size()));
    EXPECT_EQ(jit_data, interp_data) << "trial " << trial << " data page differs: " << hex_dump(bytes);

    std::array<std::uint8_t, 0x2000> jit_stack{};
    std::array<std::uint8_t, 0x2000> interp_stack{};
    ASSERT_TRUE(jit_memory.read(kStackMid - 0x1000, jit_stack.data(), jit_stack.size()));
    ASSERT_TRUE(interp_memory.read(kStackMid - 0x1000, interp_stack.data(), interp_stack.size()));
    EXPECT_EQ(jit_stack, interp_stack) << "trial " << trial << " stack: " << hex_dump(bytes);
  }
}

// A passthrough is the embedder's whole memory backend: Memory::read/write route EVERY access
// through it, so it forces the compiled slow path (jit_fast_path_blocked) AND, being neither an MMIO
// region nor an access hook, still leaves compiled blocks eligible to run (jit_bypass_eligible only
// asks about hooks, not passthrough). Every passthrough access bumps device_dispatch_count, which a
// compiled block reads as kAccessDeviceRan and stops on -- so this is the only config that drives
// run()'s device-ran clean-stop-and-re-resolve path with a data operand hitting a device MID a
// compiled block. No other lane reaches it: the access-hook lane forces interpret-only, everything
// else runs plain RAM. A passthrough write also bumps the global code epoch, so under one every write
// invalidates every cached block (page_code_epoch reports the global counter while a passthrough is
// installed) -- which means this also exercises that invalidation across random chains, not just the
// two hand-written self-modifying-passthrough cases. The functor is the whole address space backed by
// one byte vector per engine, seeded identically, so both engines see the same memory and any
// divergence is a real bug in how the JIT hands the slow path and the re-resolve off to run().
TEST(KuberaJitFuzz, JitExecutorAgreesWithInterpreterUnderAMemoryPassthrough) {
  Rng rng(kDefaultSeed ^ 0x9A55'7409ull);
  std::uniform_int_distribution<int> length_dist(kMinChainLength, kMaxChainLength);

  // Enough headroom below/above the code, data and stack the generator uses (code at kBase, data at
  // kBase+0x1000, stack around kBase+0x4000). Smaller trial count than the plain lanes because every
  // passthrough write recompiles the whole cache, so each trial does far more work.
  constexpr std::uint64_t kSpan = 0x6000;
  constexpr int kPassthroughTrials = 20000;

  const auto install = [](seven::Memory& memory, const std::shared_ptr<std::vector<std::uint8_t>>& backing) {
    memory.set_passthrough(
        [backing](std::uint64_t addr, void* dst, std::size_t size) -> bool {
          if (addr < kBase || addr - kBase + size > backing->size()) return false;
          std::memcpy(dst, backing->data() + (addr - kBase), size);
          return true;
        },
        [backing](std::uint64_t addr, const void* src, std::size_t size) -> bool {
          if (addr < kBase || addr - kBase + size > backing->size()) return false;
          std::memcpy(backing->data() + (addr - kBase), src, size);
          return true;
        });
  };

  std::size_t total_blocks_run = 0;
  for (int trial = 0; trial < kPassthroughTrials; ++trial) {
    const int length = length_dist(rng);
    const auto bytes = generate_chain_bytes(rng, length);
    const auto instrs = decode_all(bytes);
    ASSERT_EQ(instrs.size(), static_cast<std::size_t>(length));

    const auto seed_backing = [&] {
      auto b = std::make_shared<std::vector<std::uint8_t>>(kSpan, std::uint8_t{0});
      std::memcpy(b->data(), bytes.data(), bytes.size());  // code lives at offset 0, which is kBase
      return b;
    };

    auto jit_backing = seed_backing();
    seven::Memory jit_memory{};
    install(jit_memory, jit_backing);
    seven::CpuState jit_state = fuzz_seed_state();
    seven_jit::JitExecutor jit_executor;
    const auto jit_result = jit_executor.run(jit_state, jit_memory, instrs.size());
    total_blocks_run += jit_executor.blocks_run_count();

    auto interp_backing = seed_backing();
    seven::Memory interp_memory{};
    install(interp_memory, interp_backing);
    seven::CpuState interp_state = fuzz_seed_state();
    seven::Executor interpreter{};
    const auto interp_result = interpreter.run(interp_state, interp_memory, instrs.size());

    ASSERT_EQ(static_cast<int>(jit_result.reason), static_cast<int>(interp_result.reason))
        << "trial " << trial << " stop reasons differ: " << hex_dump(bytes);
    ASSERT_EQ(jit_result.retired, interp_result.retired)
        << "trial " << trial << " retired counts differ: " << hex_dump(bytes);
    EXPECT_EQ(jit_state.rip, interp_state.rip) << "trial " << trial << " rip differs: " << hex_dump(bytes);

    for (std::size_t i = 0; i < 16; ++i) {
      EXPECT_EQ(jit_state.gpr[i], interp_state.gpr[i]) << "trial " << trial << " gpr[" << i << "]: " << hex_dump(bytes);
    }
    EXPECT_EQ(jit_state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask)
        << "trial " << trial << " rflags: " << hex_dump(bytes);
    EXPECT_EQ(*jit_backing, *interp_backing)
        << "trial " << trial << " passthrough-backed memory differs: " << hex_dump(bytes);
  }

  EXPECT_GT(total_blocks_run, 0u)
      << "no compiled block ran under the passthrough, so this lane only compared the interpreter to itself";
}

// Every lane above generates straight-line code, so none of them has ever produced a branch. That
// leaves the branch codegen -- the conditional path in particular, which restores guest rflags into
// the host's own flags with a popfq before testing the condition -- covered only by hand-written
// cases. The one real bug found in that code (guest DF surviving the popfq and reversing the host's
// own string copies) came from precisely there.
//
// Chains here get a conditional jump appended, aimed at a recorded instruction boundary so both
// engines decode the same bytes whichever way it goes. A backward target makes a loop, which the
// instruction budget bounds and which exercises block reuse and successor hints as a side effect.
TEST(KuberaJitFuzz, RandomChainsWithConditionalBranchesMatchInterpreter) {
  Rng rng(kDefaultSeed ^ 0xB2A0'C40Dull);
  std::uniform_int_distribution<int> length_dist(kMinChainLength, kMaxChainLength);
  std::uniform_int_distribution<int> cc_dist(0, 15);
  constexpr std::size_t kBudget = 32;

  int backward = 0;
  int forward = 0;
  int refused_data_page = 0;
  for (int trial = 0; trial < kTrials; ++trial) {
    std::vector<std::uint8_t> bytes;
    std::vector<std::size_t> boundaries;
    const int length = length_dist(rng);
    for (int i = 0; i < length; ++i) {
      boundaries.push_back(bytes.size());
      emit_random_instruction(bytes, rng);
    }
    boundaries.push_back(bytes.size());

    // jcc rel8 goes down with a placeholder displacement. The instructions after it are emitted
    // first so their boundaries are candidate targets too -- picking only from what came before
    // would make every branch backward, which an assertion at the end of this test now checks.
    const auto jcc_pos = bytes.size();
    bytes.push_back(static_cast<std::uint8_t>(0x70 | cc_dist(rng)));
    bytes.push_back(0);
    for (int i = 0; i < 2; ++i) {
      boundaries.push_back(bytes.size());
      emit_random_instruction(bytes, rng);
    }
    boundaries.push_back(bytes.size());

    std::uniform_int_distribution<std::size_t> target_dist(0, boundaries.size() - 1);
    const auto target = boundaries[target_dist(rng)];
    const auto rel = static_cast<std::int64_t>(target) - static_cast<std::int64_t>(jcc_pos + 2);
    if (rel < -128 || rel > 127) continue;
    bytes[jcc_pos + 1] = static_cast<std::uint8_t>(static_cast<std::int8_t>(rel));
    if (rel < 0) ++backward; else if (rel > 0) ++forward;

    // Alternate the data page between writable and read-only. The read-only half puts a refused
    // store inside a block that ends in a branch, which is a case jit_executor.cpp makes an explicit
    // claim about ("a fault here means the branch itself never got far enough to touch state.rip")
    // and which no lane reached before: the fault lanes generate no branches and this one used to
    // let every store succeed.
    const bool writable_data = (trial % 2) == 0;
    if (!writable_data) ++refused_data_page;
    const auto map_regions = [&](seven::Memory& memory) {
      memory.map(kBase, 0x1000);
      if (!memory.write(kBase, bytes.data(), bytes.size())) return false;
      memory.map(kDataBase, 0x1000,
                 writable_data ? seven::kMemoryPermissionReadWrite
                               : static_cast<seven::MemoryPermissionMask>(seven::MemoryPermission::read));
      memory.map(kStackMid - 0x1000, 0x2000, seven::kMemoryPermissionReadWrite);
      return true;
    };

    seven::Memory jit_memory{};
    ASSERT_TRUE(map_regions(jit_memory));
    seven::CpuState jit_state = fuzz_seed_state();
    seven_jit::JitExecutor jit_executor;
    const auto jit_result = jit_executor.run(jit_state, jit_memory, kBudget);

    seven::Memory interp_memory{};
    ASSERT_TRUE(map_regions(interp_memory));
    seven::CpuState interp_state = fuzz_seed_state();
    seven::Executor interpreter{};
    const auto interp_result = interpreter.run(interp_state, interp_memory, kBudget);

    ASSERT_EQ(static_cast<int>(jit_result.reason), static_cast<int>(interp_result.reason))
        << "trial " << trial << " stop reasons differ: " << hex_dump(bytes);
    ASSERT_EQ(jit_result.retired, interp_result.retired)
        << "trial " << trial << " retired counts differ: " << hex_dump(bytes);
    EXPECT_EQ(jit_state.rip, interp_state.rip)
        << "trial " << trial << " rip differs after the branch: " << hex_dump(bytes);

    for (std::size_t i = 0; i < 16; ++i) {
      EXPECT_EQ(jit_state.gpr[i], interp_state.gpr[i])
          << "trial " << trial << " gpr[" << i << "]: " << hex_dump(bytes);
    }
    EXPECT_EQ(jit_state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask)
        << "trial " << trial << " rflags: " << hex_dump(bytes);
    // The whole of rflags, not just the ALU status bits: DF is the one that got out last time, and
    // the mask used everywhere else would not have noticed it.
    EXPECT_EQ(jit_state.rflags, interp_state.rflags)
        << "trial " << trial << " full rflags: " << hex_dump(bytes);

    std::array<std::uint8_t, 0x1000> jit_data{};
    std::array<std::uint8_t, 0x1000> interp_data{};
    ASSERT_TRUE(jit_memory.read(kDataBase, jit_data.data(), jit_data.size()));
    ASSERT_TRUE(interp_memory.read(kDataBase, interp_data.data(), interp_data.size()));
    EXPECT_EQ(jit_data, interp_data) << "trial " << trial << " data page: " << hex_dump(bytes);

    std::array<std::uint8_t, 0x2000> jit_stack{};
    std::array<std::uint8_t, 0x2000> interp_stack{};
    ASSERT_TRUE(jit_memory.read(kStackMid - 0x1000, jit_stack.data(), jit_stack.size()));
    ASSERT_TRUE(interp_memory.read(kStackMid - 0x1000, interp_stack.data(), interp_stack.size()));
    EXPECT_EQ(jit_stack, interp_stack) << "trial " << trial << " stack: " << hex_dump(bytes);
  }

  EXPECT_GT(backward, 0) << "no backward branch was generated, so no loop was ever formed";
  EXPECT_GT(forward, 0) << "no forward branch was generated";
  EXPECT_GT(refused_data_page, 0) << "no trial ran against a read-only data page";
}

// The remaining compiled-but-unfuzzed shapes, and the ones where the guest picks the destination:
// JMP/CALL through a register, JMP through memory, and RET, which takes its target off the guest
// stack. The conditional lane above only ever produces a target the compiler baked in itself.
//
// r8 is the indirect register because the chain generator draws from {rax,rcx,rdx,rbx,rsi,rdi} and
// uses rbp as its memory base, so nothing it emits can disturb r8. Both engines are seeded with the
// same value, and one trial in eight gets a deliberately wild one: an indirect branch to an
// unmapped address has to fail the same way in both, which is the property that says the target is
// being treated as a guest address rather than something the host acts on.
TEST(KuberaJitFuzz, RandomIndirectBranchesMatchInterpreter) {
  Rng rng(kDefaultSeed ^ 0x1D1E'C701ull);
  std::uniform_int_distribution<int> length_dist(kMinChainLength, kMaxChainLength);
  std::uniform_int_distribution<int> form_dist(0, 5);
  std::uniform_int_distribution<int> wild_dist(0, 7);
  constexpr std::size_t kBudget = 32;
  constexpr std::uint64_t kIndirectSlot = kDataBase + 0x40;

  std::array<int, 6> form_counts{};
  int wild_targets = 0;
  for (int trial = 0; trial < kTrials; ++trial) {
    std::vector<std::uint8_t> bytes;
    std::vector<std::size_t> boundaries;
    const int length = length_dist(rng);
    for (int i = 0; i < length; ++i) {
      boundaries.push_back(bytes.size());
      emit_random_instruction(bytes, rng);
    }
    boundaries.push_back(bytes.size());

    std::uniform_int_distribution<std::size_t> target_dist(0, boundaries.size() - 1);
    const auto target_off = boundaries[target_dist(rng)];
    const bool wild = wild_dist(rng) == 0;
    if (wild) ++wild_targets;
    // An address that is canonical but mapped nowhere, so both engines have to refuse it.
    const std::uint64_t target = wild ? 0x0000'7FFF'DEAD'0000ull : kBase + target_off;

    const int form = form_dist(rng);
    ++form_counts[static_cast<std::size_t>(form)];
    const auto branch_at = bytes.size();
    switch (form) {
      case 0: {  // jmp r8
        bytes.insert(bytes.end(), {0x41, 0xFF, 0xE0});
        break;
      }
      case 1: {  // call r8
        bytes.insert(bytes.end(), {0x41, 0xFF, 0xD0});
        break;
      }
      case 2: {  // jmp qword [rbp+0x40]
        bytes.insert(bytes.end(), {0xFF, 0x65, 0x40});
        break;
      }
      case 3: {  // push imm32 ; ret -- a return to a target the guest just chose
        bytes.push_back(0x68);
        for (int b = 0; b < 4; ++b) bytes.push_back(static_cast<std::uint8_t>((target >> (8 * b)) & 0xFF));
        bytes.push_back(0xC3);
        break;
      }
      case 4: {  // call r8, and a ret at the far end so the call can come back
        bytes.insert(bytes.end(), {0x41, 0xFF, 0xD0});
        bytes.push_back(0xC3);
        break;
      }
      default: {  // loop rel8, backward into the body
        const auto rel = static_cast<std::int64_t>(target_off) - static_cast<std::int64_t>(branch_at + 2);
        if (rel < -128 || rel > 127) continue;
        bytes.push_back(0xE2);
        bytes.push_back(static_cast<std::uint8_t>(static_cast<std::int8_t>(rel)));
        break;
      }
    }
    for (int i = 0; i < 2; ++i) emit_random_instruction(bytes, rng);

    const auto prepare = [&](seven::Memory& memory, seven::CpuState& state) {
      memory.map(kBase, 0x1000);
      if (!memory.write(kBase, bytes.data(), bytes.size())) return false;
      memory.map(kDataBase, 0x1000, seven::kMemoryPermissionReadWrite);
      memory.map(kStackMid - 0x1000, 0x2000, seven::kMemoryPermissionReadWrite);
      if (!memory.write(kIndirectSlot, target)) return false;
      state = fuzz_seed_state();
      state.gpr[8] = target;
      return true;
    };

    seven::Memory jit_memory{};
    seven::CpuState jit_state{};
    ASSERT_TRUE(prepare(jit_memory, jit_state));
    seven_jit::JitExecutor jit_executor;
    const auto jit_result = jit_executor.run(jit_state, jit_memory, kBudget);

    seven::Memory interp_memory{};
    seven::CpuState interp_state{};
    ASSERT_TRUE(prepare(interp_memory, interp_state));
    seven::Executor interpreter{};
    const auto interp_result = interpreter.run(interp_state, interp_memory, kBudget);

    ASSERT_EQ(static_cast<int>(jit_result.reason), static_cast<int>(interp_result.reason))
        << "trial " << trial << " form " << form << " stop reasons differ: " << hex_dump(bytes);
    ASSERT_EQ(jit_result.retired, interp_result.retired)
        << "trial " << trial << " form " << form << " retired counts differ: " << hex_dump(bytes);
    EXPECT_EQ(jit_state.rip, interp_state.rip)
        << "trial " << trial << " form " << form << " rip differs: " << hex_dump(bytes);

    for (std::size_t i = 0; i < 16; ++i) {
      EXPECT_EQ(jit_state.gpr[i], interp_state.gpr[i])
          << "trial " << trial << " form " << form << " gpr[" << i << "]: " << hex_dump(bytes);
    }
    EXPECT_EQ(jit_state.rflags, interp_state.rflags)
        << "trial " << trial << " form " << form << " rflags: " << hex_dump(bytes);

    std::array<std::uint8_t, 0x2000> jit_stack{};
    std::array<std::uint8_t, 0x2000> interp_stack{};
    ASSERT_TRUE(jit_memory.read(kStackMid - 0x1000, jit_stack.data(), jit_stack.size()));
    ASSERT_TRUE(interp_memory.read(kStackMid - 0x1000, interp_stack.data(), interp_stack.size()));
    EXPECT_EQ(jit_stack, interp_stack)
        << "trial " << trial << " form " << form << " stack: " << hex_dump(bytes);
  }

  for (std::size_t i = 0; i < form_counts.size(); ++i) {
    EXPECT_GT(form_counts[i], 0) << "branch form " << i << " was never generated";
  }
  EXPECT_GT(wild_targets, 0) << "no unmapped target was ever tried";
}

// Self-modifying code, driven by the guest rather than by the harness. The existing SMC lane
// rewrites the code page from the outside, between two runs, which is not the shape this project
// exists for: a self-decrypting loop rewrites its own bytes with its own stores, from inside a block
// that is already executing and already compiled.
//
// Pointing the generator's memory base at the code page is enough to produce that. The stores land
// wherever the random displacements say, so the instruction stream rewrites itself mid-flight, and
// the two engines have to stay in step through every re-decode. A stale compiled block surviving a
// store that changed the bytes under it is the whole failure mode, and it shows up here as the JIT
// retiring different instructions from the interpreter.
TEST(KuberaJitFuzz, GuestDrivenSelfModifyingChainsMatchInterpreter) {
  Rng rng(kDefaultSeed ^ 0x5E1F'0DEDull);
  std::uniform_int_distribution<int> length_dist(kMinChainLength, kMaxChainLength);
  constexpr std::size_t kBudget = 24;
  // The generator bases every memory operand on rbp with a displacement of 0..127, so pointing rbp
  // here keeps the stores inside the code page and mostly on top of the chain itself.
  constexpr std::uint64_t kCodeWriteBase = kBase;

  int diverged_from_plain_run = 0;
  for (int trial = 0; trial < kTrials; ++trial) {
    const int length = length_dist(rng);
    const auto bytes = generate_chain_bytes(rng, length);

    const auto prepare = [&](seven::Memory& memory, seven::CpuState& state) {
      // Executable AND writable on purpose: this is the configuration where a guest store can
      // invalidate compiled code, and the one the fast path has to refuse to handle inline.
      memory.map(kBase, 0x1000, seven::kMemoryPermissionAll);
      if (!memory.write(kBase, bytes.data(), bytes.size())) return false;
      memory.map(kStackMid - 0x1000, 0x2000, seven::kMemoryPermissionReadWrite);
      state = fuzz_seed_state();
      state.gpr[5] = kCodeWriteBase;  // rbp
      return true;
    };

    seven::Memory jit_memory{};
    seven::CpuState jit_state{};
    ASSERT_TRUE(prepare(jit_memory, jit_state));
    seven_jit::JitExecutor jit_executor;
    const auto jit_result = jit_executor.run(jit_state, jit_memory, kBudget);

    seven::Memory interp_memory{};
    seven::CpuState interp_state{};
    ASSERT_TRUE(prepare(interp_memory, interp_state));
    seven::Executor interpreter{};
    const auto interp_result = interpreter.run(interp_state, interp_memory, kBudget);

    ASSERT_EQ(static_cast<int>(jit_result.reason), static_cast<int>(interp_result.reason))
        << "trial " << trial << " stop reasons differ: " << hex_dump(bytes);
    ASSERT_EQ(jit_result.retired, interp_result.retired)
        << "trial " << trial << " retired counts differ: " << hex_dump(bytes);
    EXPECT_EQ(jit_state.rip, interp_state.rip)
        << "trial " << trial << " rip differs: " << hex_dump(bytes);

    for (std::size_t i = 0; i < 16; ++i) {
      EXPECT_EQ(jit_state.gpr[i], interp_state.gpr[i])
          << "trial " << trial << " gpr[" << i << "]: " << hex_dump(bytes);
    }
    EXPECT_EQ(jit_state.rflags, interp_state.rflags)
        << "trial " << trial << " rflags: " << hex_dump(bytes);

    // The code page itself, which is now also the data the chain was writing to.
    std::array<std::uint8_t, 0x1000> jit_code{};
    std::array<std::uint8_t, 0x1000> interp_code{};
    ASSERT_TRUE(jit_memory.read(kBase, jit_code.data(), jit_code.size()));
    ASSERT_TRUE(interp_memory.read(kBase, interp_code.data(), interp_code.size()));
    EXPECT_EQ(jit_code, interp_code) << "trial " << trial << " code page: " << hex_dump(bytes);

    // Counts the trials that actually rewrote something before finishing, so a lane that only ever
    // generated harmless chains cannot pass by testing nothing.
    if (std::memcmp(jit_code.data(), bytes.data(), bytes.size()) != 0) ++diverged_from_plain_run;
  }

  EXPECT_GT(diverged_from_plain_run, 0) << "no trial ever modified its own code, so nothing was tested";
}

// Guards the coverage the generator claims. If BlockCompiler ever declines one of these forms, the
// chains above still pass -- they would just quietly run it through the interpreter on both sides
// and compare two identical reference results, testing nothing.
TEST(KuberaJitFuzz, EveryAddressingFormTheGeneratorEmitsIsCompiledNatively) {
  for (int f = 0; f < kMemFormCount; ++f) {
    const auto form = static_cast<MemForm>(f);
    std::vector<std::uint8_t> bytes;
    emit_alu_reg_mem(bytes, AluOp::kAdd, 8, 0, 0x10, form, 3);

    iced_x86::Decoder decoder(64, std::span<const std::uint8_t>(bytes.data(), bytes.size()), kBase,
                              iced_x86::DecoderOptions::NO_INVALID_CHECK);
    const auto decoded = decoder.decode();
    ASSERT_TRUE(decoded.has_value()) << "form " << f << " did not decode";
    ASSERT_EQ(decoded->length(), bytes.size()) << "form " << f << " decoded a different length";

    const std::vector<const iced_x86::Instruction*> instrs = {&*decoded};
    seven_jit::BlockCompiler compiler{};
    const auto block = compiler.compile(instrs, std::vector<std::uint64_t>(1, 0));
    ASSERT_TRUE(block.has_value()) << "form " << f << " produced no block";
    EXPECT_EQ(block->instructions_compiled(), 1u) << "form " << f << " was declined, so the chains "
                                                    "above are comparing the interpreter to itself";
  }
}

// The mirror of the check above for the callout-bridged forms: each of INC/DEC/NOT/NEG/TEST reg has
// to compile to a full one-instruction block. BlockCompiler has no native codegen for any of them,
// so a block that compiles is a block that inlined the callout -- which is the whole reason they are
// in the generator. If a later change adds native codegen for one, this still passes but the callout
// path quietly loses its only randomized coverage; this lane at least keeps the "does not decline"
// half honest, the same way the native lane above does.
TEST(KuberaJitFuzz, EveryCalloutFormTheGeneratorEmitsCompilesThroughTheBridge) {
  for (int o = 0; o < kCalloutOpCount; ++o) {
    const auto op = static_cast<CalloutOp>(o);
    for (const int width : {4, 8}) {
      std::vector<std::uint8_t> bytes;
      emit_callout_op(bytes, op, width, kGprPool[0], kGprPool[1]);

      iced_x86::Decoder decoder(64, std::span<const std::uint8_t>(bytes.data(), bytes.size()), kBase,
                                iced_x86::DecoderOptions::NO_INVALID_CHECK);
      const auto decoded = decoder.decode();
      ASSERT_TRUE(decoded.has_value()) << "callout op " << o << " width " << width << " did not decode";
      ASSERT_EQ(decoded->length(), bytes.size())
          << "callout op " << o << " width " << width << " decoded a different length";

      const std::vector<const iced_x86::Instruction*> instrs = {&*decoded};
      seven_jit::BlockCompiler compiler{};
      const auto block = compiler.compile(instrs, std::vector<std::uint64_t>(1, 0));
      ASSERT_TRUE(block.has_value()) << "callout op " << o << " width " << width << " produced no block";
      EXPECT_EQ(block->instructions_compiled(), 1u)
          << "callout op " << o << " width " << width << " was declined, so the chains above never "
             "exercise the callout bridge";
    }
  }
}

// The random chains above always point their memory operands near kDataBase, so they never build
// the two addresses an attacker would actually reach for: one that wraps past 2^64, and one that
// crosses the canonical boundary. Both matter because the fast path derives its slot key and its
// offset from the address by shifting and masking (rip >> 12, addr & 0xFFF), and either shape can
// make those agree with a mapped page the guest was never given. Each case runs the same single
// [rbp+disp] load compiled and interpreted and requires them to agree. Every address here is
// unmapped, non-canonical, or wrapped, so agreeing means both refuse and rax is left alone.
TEST(KuberaJitFuzz, AddressWrapAndNonCanonicalOperandsAreRefusedByBothEngines) {
  struct Case {
    std::uint64_t rbp;
    std::int8_t disp;
    const char* what;
  };
  const Case cases[] = {
      {0xFFFF'FFFF'FFFF'FFF8ull, 0x00, "canonical but unmapped, right below 2^64"},
      {0xFFFF'FFFF'FFFF'FFFCull, 0x00, "8-byte read straddling the 2^64 wrap"},
      {0xFFFF'FFFF'FFFF'FFF0ull, 0x40, "base+disp wraps 2^64 down to a low address"},
      {0x0000'8000'0000'0000ull, 0x00, "the first non-canonical address"},
      {0x0000'7FFF'FFFF'FFF8ull, 0x10, "canonical base whose disp carries it over the boundary"},
      {0xFFFF'8000'0000'0000ull, 0x00, "lowest high-half canonical, unmapped"},
  };

  for (const auto& c : cases) {
    std::vector<std::uint8_t> bytes;
    emit_alu_reg_mem(bytes, AluOp::kAdd, 8, 0 /*rax*/, c.disp, MemForm::kBaseDisp, 0);

    const auto instrs = decode_all(bytes);
    ASSERT_EQ(instrs.size(), 1u) << c.what;
    std::vector<const iced_x86::Instruction*> instr_ptrs;
    std::vector<std::uint64_t> dead_masks;
    liveness_for(instrs, instr_ptrs, dead_masks);
    seven_jit::BlockCompiler compiler{};
    const auto compiled = compiler.compile(instr_ptrs, dead_masks);
    ASSERT_TRUE(compiled.has_value()) << c.what;
    ASSERT_EQ(compiled->instructions_compiled(), 1u)
        << c.what << " was declined, so this case never reached the compiled bounds check";

    seven::CpuState jit_state = fuzz_seed_state();
    jit_state.gpr[5] = c.rbp;
    seven::Memory jit_memory{};
    map_fuzz_regions(jit_memory);
    const auto jit_result = compiled->run(jit_state, jit_memory);

    seven::CpuState interp_state = fuzz_seed_state();
    interp_state.gpr[5] = c.rbp;
    seven::Memory interp_memory{};
    map_fuzz_regions(interp_memory);
    ASSERT_TRUE(interp_memory.write(kBase, bytes.data(), bytes.size())) << c.what;
    seven::Executor executor{};
    const auto interp_result = executor.step(interp_state, interp_memory);

    EXPECT_NE(interp_result.reason, seven::StopReason::none)
        << c.what << ": the interpreter allowed this access, so the case is not hostile after all";
    EXPECT_TRUE(jit_result.fault_address.has_value())
        << c.what << ": the compiled block completed an access the interpreter refused";
    EXPECT_EQ(jit_state.gpr[0], interp_state.gpr[0])
        << c.what << ": rax diverged, so the compiled block read somewhere the interpreter did not";
  }
}
