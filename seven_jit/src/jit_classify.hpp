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

// Shift/rotate-by-1 and shift/rotate-by-imm8, register operand only -- memory forms of
// shift/rotate stay out of scope (a separate extension, not added here). RCL/RCR join this same
// compile-time-count path for their by-1/imm8 forms: like ROL/ROR, the count is masked by
// shift_count_mask (0x1F/0x3F) at compile time, so "masked to zero -> decline, let the
// interpreter take it" applies identically (see describe_shift below). RCL/RCR's own further
// `% (bits+1)` reduction (rotate_carry_left/right in shift.cpp) is a no-op for every width this
// compiler ever sees -- masked is always < bits+1 (31 < 33, 63 < 65) -- so masked_count is already
// the exact rotation amount, same field DescribedShift already carries for ROL/ROR.
// CL-form (all seven ops) is handled by a separate DescribedShiftCl/describe_shift_cl path below:
// the count isn't known until runtime, so unlike this compile-time path it always compiles and
// branches internally on whether the masked count is zero, and ROL/ROR's OF-write rule for
// CL-form (always written when masked != 0) differs from the immediate-form rule just below.
enum class ShiftRotateOp { kShl, kShr, kSar, kRol, kRor, kRcl, kRcr };

struct DescribedShift {
  ShiftRotateOp op = ShiftRotateOp::kShl;
  int width = 0;
  unsigned dst_index = 0;
  unsigned masked_count = 0;
  // The subset of kAluStatusFlagsMask this SPECIFIC instruction can ever write, independent of
  // liveness -- SHL/SHR/SAR always write all six (once the degenerate masked-count-0 case is
  // rejected below); ROL/ROR only ever touch CF, plus OF but ONLY when the masked count is
  // exactly 1 (ZF/SF/PF/AF are architecturally untouched by rotates -- not zeroed, not
  // recomputed, genuinely left alone -- see rotate_left/rotate_right in shift.cpp, which never
  // call set_flag for those four at all); RCL/RCR only ever touch CF and OF (unconditionally, same
  // never-touched-ZF/SF/PF/AF shape as ROL/ROR -- see rotate_carry_left/right). Getting this wrong
  // in either direction is a real correctness bug, not a style choice: excluding a flag this
  // instruction DOES write would leave a stale value in place; including one it DOESN'T write
  // would stomp a value some other instruction (or the caller) still needs.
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

// PUSH/POP, register, immediate, and now memory-operand forms (`push qword ptr [rax]`,
// `pop qword ptr [rax]`) -- same addressing rules as every other memory operand in this file
// (base+disp32, SIB, RIP-relative; no FS/GS, no 32-bit address size -- see
// resolve_memory_operand). Long64 mode only, matching everything else here: PUSH/POP's default
// operand size in 64-bit mode is always 64-bit (no 32-bit form is even encodable without a
// REX.W-less override landing on the 16-bit form instead), so only the R64/RM64/IMM8/IMM32 Codes
// are relevant. PUSH_RM64/POP_RM64 (the FF /6 and 8F /0 long-form encodings) carry EITHER a
// register or a memory ModRM operand -- both handled below, distinguished by op0_kind(). Neither
// instruction ever touches a flag (confirmed against push.cpp/pop.cpp -- neither handler calls
// set_flag anywhere), so there's no flag-liveness interaction to reason about here at all, unlike
// every ALU-shaped instruction above.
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

// Near control flow, direct and now indirect too, plus the JECXZ/LOOP family -- no far forms, no
// RETF/IRET (mode-switching). Indirect JMP/CALL cover both the RM64 and RM32-labeled encodings
// (register or base/SIB/RIP-relative memory target) -- see the comment on the JMP_RM64/CALL_RM64
// case below for why RM32 has to be included too, not just RM64. Always compiled as the LAST
// instruction of a span: unlike every other instruction this compiler supports, a branch changes
// where execution continues, and this compiler has no notion of stitching two compiled blocks
// together directly -- it relies on JitExecutor's existing rip-keyed cache to pick up whatever
// runs next, the same way it already picks up an interpreter-fallback tail. That's also exactly
// why compute_flag_liveness needs no changes for this: the interpreter's own block-lifting logic
// already stops lifting at any non-`FlowControl::NEXT` instruction (see executor.cpp), so a branch
// is already the last instruction in any liveness-computed span, and it never writes a flag itself
// -- there is no way for it to sit between an elided write and its covering instruction. (LOOPE/
// LOOPNE READ a flag -- ZF -- but flag_liveness.cpp already accounts for that read like any other,
// and being the span's last instruction means there's no elided write downstream of it to worry
// about either way.)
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
