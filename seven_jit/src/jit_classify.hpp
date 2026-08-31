#pragma once

#include <cstddef>
#include <cstdint>

#include <asmjit/x86.h>

#include <iced_x86/code.hpp>
#include <iced_x86/instruction.hpp>
#include <iced_x86/register.hpp>

#include "seven/types.hpp"

// Everything the compiler decides about an instruction BEFORE any code is emitted: what it accepts,
// and what shape it hands the emitter. Only a Jcc's condition code reaches into asmjit here, and
// only because that is the form the emitter wants it in.
namespace seven_jit::detail {

using iced_x86::Register;

// A guest memory operand: base+disp32, base+index*scale+disp32 (SIB), or RIP-relative (already
// resolved to an absolute compile-time-constant target by iced's decoder). Absolute no-base
// addressing (a bare disp32, no base or index register at all) stays out of scope -- rare in
// practice and not needed by anything this compiler has been asked to cover yet.
struct MemOperand {
  enum class Kind { kBaseDisp, kBaseIndexDisp, kAbsolute };
  Kind kind = Kind::kBaseDisp;
  unsigned base_index = 0;    // valid for kBaseDisp/kBaseIndexDisp -- indexes state->gpr[]
  unsigned index_reg = 0;     // valid for kBaseIndexDisp -- indexes state->gpr[]
  std::uint32_t scale_shift = 0;  // valid for kBaseIndexDisp -- 0/1/2/3 for a *1/*2/*4/*8 scale
  std::int32_t disp = 0;      // valid for kBaseDisp/kBaseIndexDisp
  std::uint64_t abs_target = 0;   // valid for kAbsolute
};

// kAdc/kSbb read the guest's carry flag as an input in addition to writing one -- see the carry-in
// seeding in the compile loop below, which only fires for these two ops.
enum class AluOp { kAdd, kSub, kAnd, kOr, kXor, kCmp, kAdc, kSbb };

enum class SrcKind { kRegister, kImmediate8, kImmediate32 };

struct FormInfo {
  AluOp op = AluOp::kAdd;
  int width = 0;
  // Only meaningful when src_kind == kRegister: true means iced operand 0 is the destination and
  // operand 1 is the source (the RM32_R32/RM64_R64 encodings, where operand 0 may resolve to a
  // register OR a memory operand at runtime); false means operand 0 is the destination register
  // and operand 1 is the source RM operand for the R32_RM32/R64_RM64 encodings (where operand 1
  // may resolve to a register OR memory). Either way, whichever operand is NOT the "RM" one is
  // always a plain register -- ModRM.reg can't encode memory. Immediate forms are unambiguous --
  // operand 0 is always the (possibly-memory) destination.
  bool dst_is_op0 = true;
  SrcKind src_kind = SrcKind::kRegister;
};

constexpr std::uint64_t kAluStatusFlagsMask = seven::kFlagCF | seven::kFlagPF | seven::kFlagAF |
                                               seven::kFlagZF | seven::kFlagSF | seven::kFlagOF;

struct DescribedInstr {
  AluOp op = AluOp::kAdd;
  int width = 0;

  bool dst_is_memory = false;
  unsigned dst_index = 0;    // valid if !dst_is_memory
  MemOperand dst_mem{};       // valid if dst_is_memory

  bool src_is_register = false;
  bool src_is_memory = false;  // src_is_register and src_is_memory are mutually exclusive; if
                                // both are false, the source is the immediate in src_imm.
  unsigned src_reg_index = 0;  // valid if src_is_register
  MemOperand src_mem{};         // valid if src_is_memory
  // Already sign-extended to 64 bits regardless of the encoded immediate size (8 or 32 bits) --
  // matches seven_core's own handlers (e.g. handle_code_ADD_RM64_IMM8), which read the raw
  // immediate and sign-extend by hand rather than trusting iced's per-op-kind accessor. For a
  // 32-bit destination the extra high bits are simply unused by the emitted 32-bit ALU op.
  std::int64_t src_imm = 0;
};

// The frame's scratch slot, where every memory operand's value is staged on its way to or from the
// trampolines. Declared here as well as used in compile() below because describe() has to refuse
// any width it could not hold.
constexpr int kScratchSlotBytes = 8;

// Shift/rotate by 1 or imm8, register operand only. The count is masked at compile time, so a
// masked-to-zero count declines and the interpreter takes it. RCL/RCR's extra % (bits+1) reduction
// is a no-op at every width this sees. The CL form is separate (describe_shift_cl): its count is
// only known at runtime, so it always compiles and branches internally, and ROL/ROR's OF rule
// differs between the two.
enum class ShiftRotateOp { kShl, kShr, kSar, kRol, kRor, kRcl, kRcr };

struct DescribedShift {
  ShiftRotateOp op = ShiftRotateOp::kShl;
  int width = 0;
  unsigned dst_index = 0;
  unsigned masked_count = 0;
  // Which flags this instruction can write, independent of liveness. Shifts write all six; rotates
  // leave ZF/SF/PF/AF genuinely untouched and only write CF, plus OF at a masked count of 1 for
  // ROL/ROR or unconditionally for RCL/RCR. Wrong either way is a correctness bug: too few leaves a
  // stale flag, too many stomps a live one.
  std::uint64_t writable_flags_mask = 0;
  bool writes_of = false;
};

// CL-form shift/rotate, all seven ops, register operand only -- same memory-operand exclusion as
// the compile-time-count path above. Unlike DescribedShift, there's no masked_count field: CL is a
// runtime value, so the codegen below always compiles and branches internally on whether the
// masked count is zero, rather than deciding that at describe-time like the imm8/by-1 path can.
struct DescribedShiftCl {
  ShiftRotateOp op = ShiftRotateOp::kShl;
  int width = 0;
  unsigned dst_index = 0;
};

// PUSH/POP in register, immediate and memory-operand forms, same addressing rules as everything
// else here. Long64 only, so only the R64/RM64/IMM8/IMM32 codes matter, and PUSH_RM64/POP_RM64
// carry either a register or a memory operand (distinguished by op0_kind()). Neither touches a
// flag, so there is no liveness interaction at all.
enum class PushPopKind { kPushReg, kPushImm, kPushMem, kPop, kPopMem };

struct DescribedPushPop {
  PushPopKind kind = PushPopKind::kPushReg;
  unsigned reg_index = 0;  // valid for kPushReg/kPop -- indexes state->gpr[]
  // Already sign-extended to 64 bits, same convention as DescribedInstr::src_imm -- PUSHQ_IMM8/
  // PUSHQ_IMM32 both push a full 8 bytes in 64-bit mode regardless of the encoded immediate size
  // (see push_imm_width's stack_width=8 argument for both in push.cpp).
  std::int64_t imm = 0;  // valid for kPushImm
  MemOperand mem;         // valid for kPushMem/kPopMem
};

// Near control flow plus the JECXZ/LOOP family; no far forms, no RETF/IRET. Always compiled as the
// LAST instruction of a span, since nothing stitches two compiled blocks together -- JitExecutor's
// rip-keyed cache picks up whatever runs next. That is also why flag liveness needs no changes: the
// lifter already stops at any non-NEXT instruction, so a branch can never sit between an elided
// write and its cover.
enum class BranchKind { kJmp, kJcc, kCall, kRet, kJmpIndirect, kCallIndirect, kLoopFamily };

// LOOP decrements the counter and branches iff it's still nonzero; LOOPE/LOOPNE additionally
// require the counter be nonzero AND guest rflags' ZF match (== for LOOPE, != for LOOPNE) --
// crucially, that ZF read is whatever an EARLIER instruction last set, completely unrelated to the
// decrement's own result, so it needs its own separate check, not the decrement's native flags.
// JECXZ/JRCXZ don't decrement at all -- they just test whether the counter is ALREADY zero, with
// the OPPOSITE branch polarity from LOOP (branches WHEN zero, not when nonzero).
enum class LoopFamilyKind { kLoop, kLoope, kLoopne, kJecxz };

struct DescribedBranch {
  BranchKind kind = BranchKind::kJmp;
  asmjit::x86::CondCode cond = asmjit::x86::CondCode::kO;  // valid only for kJcc
  std::uint64_t target = 0;       // valid for kJmp/kJcc/kCall/kLoopFamily -- a compile-time-constant near target
  std::uint64_t fallthrough = 0;  // valid for kJcc/kLoopFamily (not-taken) and kCall/kCallIndirect (pushed return address)
  std::uint16_t ret_imm16 = 0;    // valid only for kRet -- extra bytes RET adds to rsp

  // kJmpIndirect/kCallIndirect only -- the target isn't a compile-time constant, it's read from a
  // register or memory operand at runtime, the same way an ALU instruction's memory operand is.
  bool target_is_memory = false;
  unsigned target_reg_index = 0;  // valid if !target_is_memory
  MemOperand target_mem{};        // valid if target_is_memory

  // kLoopFamily only.
  LoopFamilyKind loop_kind = LoopFamilyKind::kLoop;
  unsigned counter_reg_index = 1;  // always ECX/RCX's gpr[] index
  int counter_width = 4;           // 4 (ECX) or 8 (RCX)
};

bool classify(iced_x86::Code code, FormInfo& form);
bool describe(const iced_x86::Instruction& instr, DescribedInstr& out);
bool describe_shift(const iced_x86::Instruction& instr, DescribedShift& out);
bool describe_shift_cl(const iced_x86::Instruction& instr, DescribedShiftCl& out);
bool describe_push_pop(const iced_x86::Instruction& instr, DescribedPushPop& out);
bool classify_branch(const iced_x86::Instruction& instr, DescribedBranch& out);
bool classify_callout(const iced_x86::Instruction& instr);

}  // namespace seven_jit::detail
