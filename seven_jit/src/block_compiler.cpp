#include "seven_jit/block_compiler.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <asmjit/x86.h>

#include <iced_x86/flow_control.hpp>
#include <iced_x86/instruction_info.hpp>

#include "seven/executor.hpp"
#include "seven/flag_liveness.hpp"
#include "seven/handler_helpers.hpp"
#include "seven/memory.hpp"

namespace seven_jit {

namespace detail {

seven::StopReason& callout_stop_reason() noexcept {
  thread_local seven::StopReason reason = seven::StopReason::none;
  return reason;
}

}  // namespace detail

namespace {

using iced_x86::Register;

bool gpr64_index(Register reg, unsigned& index) {
  switch (reg) {
    case Register::RAX: index = 0; return true;
    case Register::RCX: index = 1; return true;
    case Register::RDX: index = 2; return true;
    case Register::RBX: index = 3; return true;
    case Register::RSP: index = 4; return true;
    case Register::RBP: index = 5; return true;
    case Register::RSI: index = 6; return true;
    case Register::RDI: index = 7; return true;
    case Register::R8: index = 8; return true;
    case Register::R9: index = 9; return true;
    case Register::R10: index = 10; return true;
    case Register::R11: index = 11; return true;
    case Register::R12: index = 12; return true;
    case Register::R13: index = 13; return true;
    case Register::R14: index = 14; return true;
    case Register::R15: index = 15; return true;
    default: return false;
  }
}

bool gpr32_index(Register reg, unsigned& index) {
  switch (reg) {
    case Register::EAX: index = 0; return true;
    case Register::ECX: index = 1; return true;
    case Register::EDX: index = 2; return true;
    case Register::EBX: index = 3; return true;
    case Register::ESP: index = 4; return true;
    case Register::EBP: index = 5; return true;
    case Register::ESI: index = 6; return true;
    case Register::EDI: index = 7; return true;
    case Register::R8_D: index = 8; return true;
    case Register::R9_D: index = 9; return true;
    case Register::R10_D: index = 10; return true;
    case Register::R11_D: index = 11; return true;
    case Register::R12_D: index = 12; return true;
    case Register::R13_D: index = 13; return true;
    case Register::R14_D: index = 14; return true;
    case Register::R15_D: index = 15; return true;
    default: return false;
  }
}

// Register-only GPR operands, 32- or 64-bit width. Anything else (8/16-bit sub-registers, xmm,
// segment/control/debug registers) is out of v1 scope and reported as unresolved.
bool resolve_gpr(Register reg, int& width, unsigned& index) {
  if (gpr64_index(reg, index)) { width = 8; return true; }
  if (gpr32_index(reg, index)) { width = 4; return true; }
  return false;
}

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

// FS/GS-relative addressing needs a segment base this compiler doesn't apply -- seven's own
// memory_address() (handler_helpers.cpp) adds state.fs_base/gs_base for those two specifically,
// everything else (including no prefix at all) is treated as flat/zero. Declining here rather
// than silently computing the wrong address was a real gap this compiler already had before SIB
// support existed (nothing checked segment_prefix() at all); worth closing now rather than
// widening its blast radius by compiling more instructions that could carry it.
bool resolve_memory_operand(const iced_x86::Instruction& instr, MemOperand& out) {
  const auto seg = instr.segment_prefix();
  if (seg == Register::FS || seg == Register::GS) return false;

  if (instr.memory_base() == Register::RIP) {
    out.kind = MemOperand::Kind::kAbsolute;
    out.abs_target = instr.ip_rel_memory_address();
    return true;
  }
  if (instr.memory_base() == Register::EIP) return false;  // 32-bit address size, out of scope

  unsigned base_index = 0;
  if (!gpr64_index(instr.memory_base(), base_index)) return false;
  out.disp = static_cast<std::int32_t>(instr.memory_displacement32());

  if (instr.memory_index() == Register::NONE) {
    out.kind = MemOperand::Kind::kBaseDisp;
    out.base_index = base_index;
    return true;
  }

  unsigned index_index = 0;
  if (!gpr64_index(instr.memory_index(), index_index)) return false;

  std::uint32_t shift = 0;
  switch (instr.memory_index_scale()) {
    case 1: shift = 0; break;
    case 2: shift = 1; break;
    case 4: shift = 2; break;
    case 8: shift = 3; break;
    default: return false;
  }

  out.kind = MemOperand::Kind::kBaseIndexDisp;
  out.base_index = base_index;
  out.index_reg = index_index;
  out.scale_shift = shift;
  return true;
}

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

bool classify(iced_x86::Code code, FormInfo& form) {
  using Code = iced_x86::Code;
  switch (code) {
    case Code::ADD_RM32_R32: form = {AluOp::kAdd, 4, true, SrcKind::kRegister}; return true;
    case Code::ADD_RM64_R64: form = {AluOp::kAdd, 8, true, SrcKind::kRegister}; return true;
    case Code::ADD_R32_RM32: form = {AluOp::kAdd, 4, false, SrcKind::kRegister}; return true;
    case Code::ADD_R64_RM64: form = {AluOp::kAdd, 8, false, SrcKind::kRegister}; return true;
    case Code::ADD_RM32_IMM32: form = {AluOp::kAdd, 4, true, SrcKind::kImmediate32}; return true;
    case Code::ADD_RM64_IMM32: form = {AluOp::kAdd, 8, true, SrcKind::kImmediate32}; return true;
    case Code::ADD_RM32_IMM8: form = {AluOp::kAdd, 4, true, SrcKind::kImmediate8}; return true;
    case Code::ADD_RM64_IMM8: form = {AluOp::kAdd, 8, true, SrcKind::kImmediate8}; return true;
    case Code::ADD_EAX_IMM32: form = {AluOp::kAdd, 4, true, SrcKind::kImmediate32}; return true;
    case Code::ADD_RAX_IMM32: form = {AluOp::kAdd, 8, true, SrcKind::kImmediate32}; return true;

    case Code::SUB_RM32_R32: form = {AluOp::kSub, 4, true, SrcKind::kRegister}; return true;
    case Code::SUB_RM64_R64: form = {AluOp::kSub, 8, true, SrcKind::kRegister}; return true;
    case Code::SUB_R32_RM32: form = {AluOp::kSub, 4, false, SrcKind::kRegister}; return true;
    case Code::SUB_R64_RM64: form = {AluOp::kSub, 8, false, SrcKind::kRegister}; return true;
    case Code::SUB_RM32_IMM32: form = {AluOp::kSub, 4, true, SrcKind::kImmediate32}; return true;
    case Code::SUB_RM64_IMM32: form = {AluOp::kSub, 8, true, SrcKind::kImmediate32}; return true;
    case Code::SUB_RM32_IMM8: form = {AluOp::kSub, 4, true, SrcKind::kImmediate8}; return true;
    case Code::SUB_RM64_IMM8: form = {AluOp::kSub, 8, true, SrcKind::kImmediate8}; return true;
    case Code::SUB_EAX_IMM32: form = {AluOp::kSub, 4, true, SrcKind::kImmediate32}; return true;
    case Code::SUB_RAX_IMM32: form = {AluOp::kSub, 8, true, SrcKind::kImmediate32}; return true;

    case Code::AND_RM32_R32: form = {AluOp::kAnd, 4, true, SrcKind::kRegister}; return true;
    case Code::AND_RM64_R64: form = {AluOp::kAnd, 8, true, SrcKind::kRegister}; return true;
    case Code::AND_R32_RM32: form = {AluOp::kAnd, 4, false, SrcKind::kRegister}; return true;
    case Code::AND_R64_RM64: form = {AluOp::kAnd, 8, false, SrcKind::kRegister}; return true;
    case Code::AND_RM32_IMM32: form = {AluOp::kAnd, 4, true, SrcKind::kImmediate32}; return true;
    case Code::AND_RM64_IMM32: form = {AluOp::kAnd, 8, true, SrcKind::kImmediate32}; return true;
    case Code::AND_RM32_IMM8: form = {AluOp::kAnd, 4, true, SrcKind::kImmediate8}; return true;
    case Code::AND_RM64_IMM8: form = {AluOp::kAnd, 8, true, SrcKind::kImmediate8}; return true;
    case Code::AND_EAX_IMM32: form = {AluOp::kAnd, 4, true, SrcKind::kImmediate32}; return true;
    case Code::AND_RAX_IMM32: form = {AluOp::kAnd, 8, true, SrcKind::kImmediate32}; return true;

    case Code::OR_RM32_R32: form = {AluOp::kOr, 4, true, SrcKind::kRegister}; return true;
    case Code::OR_RM64_R64: form = {AluOp::kOr, 8, true, SrcKind::kRegister}; return true;
    case Code::OR_R32_RM32: form = {AluOp::kOr, 4, false, SrcKind::kRegister}; return true;
    case Code::OR_R64_RM64: form = {AluOp::kOr, 8, false, SrcKind::kRegister}; return true;
    case Code::OR_RM32_IMM32: form = {AluOp::kOr, 4, true, SrcKind::kImmediate32}; return true;
    case Code::OR_RM64_IMM32: form = {AluOp::kOr, 8, true, SrcKind::kImmediate32}; return true;
    case Code::OR_RM32_IMM8: form = {AluOp::kOr, 4, true, SrcKind::kImmediate8}; return true;
    case Code::OR_RM64_IMM8: form = {AluOp::kOr, 8, true, SrcKind::kImmediate8}; return true;
    case Code::OR_EAX_IMM32: form = {AluOp::kOr, 4, true, SrcKind::kImmediate32}; return true;
    case Code::OR_RAX_IMM32: form = {AluOp::kOr, 8, true, SrcKind::kImmediate32}; return true;

    case Code::XOR_RM32_R32: form = {AluOp::kXor, 4, true, SrcKind::kRegister}; return true;
    case Code::XOR_RM64_R64: form = {AluOp::kXor, 8, true, SrcKind::kRegister}; return true;
    case Code::XOR_R32_RM32: form = {AluOp::kXor, 4, false, SrcKind::kRegister}; return true;
    case Code::XOR_R64_RM64: form = {AluOp::kXor, 8, false, SrcKind::kRegister}; return true;
    case Code::XOR_RM32_IMM32: form = {AluOp::kXor, 4, true, SrcKind::kImmediate32}; return true;
    case Code::XOR_RM64_IMM32: form = {AluOp::kXor, 8, true, SrcKind::kImmediate32}; return true;
    case Code::XOR_RM32_IMM8: form = {AluOp::kXor, 4, true, SrcKind::kImmediate8}; return true;
    case Code::XOR_RM64_IMM8: form = {AluOp::kXor, 8, true, SrcKind::kImmediate8}; return true;
    case Code::XOR_EAX_IMM32: form = {AluOp::kXor, 4, true, SrcKind::kImmediate32}; return true;
    case Code::XOR_RAX_IMM32: form = {AluOp::kXor, 8, true, SrcKind::kImmediate32}; return true;

    case Code::CMP_RM32_R32: form = {AluOp::kCmp, 4, true, SrcKind::kRegister}; return true;
    case Code::CMP_RM64_R64: form = {AluOp::kCmp, 8, true, SrcKind::kRegister}; return true;
    case Code::CMP_R32_RM32: form = {AluOp::kCmp, 4, false, SrcKind::kRegister}; return true;
    case Code::CMP_R64_RM64: form = {AluOp::kCmp, 8, false, SrcKind::kRegister}; return true;
    case Code::CMP_RM32_IMM32: form = {AluOp::kCmp, 4, true, SrcKind::kImmediate32}; return true;
    case Code::CMP_RM64_IMM32: form = {AluOp::kCmp, 8, true, SrcKind::kImmediate32}; return true;
    case Code::CMP_RM32_IMM8: form = {AluOp::kCmp, 4, true, SrcKind::kImmediate8}; return true;
    case Code::CMP_RM64_IMM8: form = {AluOp::kCmp, 8, true, SrcKind::kImmediate8}; return true;
    case Code::CMP_EAX_IMM32: form = {AluOp::kCmp, 4, true, SrcKind::kImmediate32}; return true;
    case Code::CMP_RAX_IMM32: form = {AluOp::kCmp, 8, true, SrcKind::kImmediate32}; return true;

    case Code::ADC_RM32_R32: form = {AluOp::kAdc, 4, true, SrcKind::kRegister}; return true;
    case Code::ADC_RM64_R64: form = {AluOp::kAdc, 8, true, SrcKind::kRegister}; return true;
    case Code::ADC_R32_RM32: form = {AluOp::kAdc, 4, false, SrcKind::kRegister}; return true;
    case Code::ADC_R64_RM64: form = {AluOp::kAdc, 8, false, SrcKind::kRegister}; return true;
    case Code::ADC_RM32_IMM32: form = {AluOp::kAdc, 4, true, SrcKind::kImmediate32}; return true;
    case Code::ADC_RM64_IMM32: form = {AluOp::kAdc, 8, true, SrcKind::kImmediate32}; return true;
    case Code::ADC_RM32_IMM8: form = {AluOp::kAdc, 4, true, SrcKind::kImmediate8}; return true;
    case Code::ADC_RM64_IMM8: form = {AluOp::kAdc, 8, true, SrcKind::kImmediate8}; return true;
    case Code::ADC_EAX_IMM32: form = {AluOp::kAdc, 4, true, SrcKind::kImmediate32}; return true;
    case Code::ADC_RAX_IMM32: form = {AluOp::kAdc, 8, true, SrcKind::kImmediate32}; return true;

    case Code::SBB_RM32_R32: form = {AluOp::kSbb, 4, true, SrcKind::kRegister}; return true;
    case Code::SBB_RM64_R64: form = {AluOp::kSbb, 8, true, SrcKind::kRegister}; return true;
    case Code::SBB_R32_RM32: form = {AluOp::kSbb, 4, false, SrcKind::kRegister}; return true;
    case Code::SBB_R64_RM64: form = {AluOp::kSbb, 8, false, SrcKind::kRegister}; return true;
    case Code::SBB_RM32_IMM32: form = {AluOp::kSbb, 4, true, SrcKind::kImmediate32}; return true;
    case Code::SBB_RM64_IMM32: form = {AluOp::kSbb, 8, true, SrcKind::kImmediate32}; return true;
    case Code::SBB_RM32_IMM8: form = {AluOp::kSbb, 4, true, SrcKind::kImmediate8}; return true;
    case Code::SBB_RM64_IMM8: form = {AluOp::kSbb, 8, true, SrcKind::kImmediate8}; return true;
    case Code::SBB_EAX_IMM32: form = {AluOp::kSbb, 4, true, SrcKind::kImmediate32}; return true;
    case Code::SBB_RAX_IMM32: form = {AluOp::kSbb, 8, true, SrcKind::kImmediate32}; return true;

    default: return false;
  }
}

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

// Attempts to describe one instruction as a supported ALU op: register, immediate, or memory
// source; register or memory destination; 32- or 64-bit width. Returns false for anything else --
// callers treat that as "stop compiling here," not an error. At most one of {dst, src} can be
// memory: for the RM_R/RM_IMM encodings (dst_is_op0) only the destination can be memory (the
// source, if a register, is always ModRM.reg -- never memory); for the R_RM encodings only the
// source can be (the destination there is always ModRM.reg).
bool describe(const iced_x86::Instruction& instr, DescribedInstr& out) {
  FormInfo form;
  if (!classify(instr.code(), form)) return false;

  out.op = form.op;
  out.width = form.width;
  // The value travels through the frame's 8-byte scratch slot. Wider and the trampoline writes
  // through the frame; narrower and it fills only part of the slot while the load after it still
  // takes a full 4 or 8 back out, handing the guest whatever the host left there.
  static_assert(kScratchSlotBytes == 8, "the accepted widths are the slot's size and half of it");
  if (out.width != 4 && out.width != 8) return false;

  if (form.dst_is_op0) {
    if (instr.op0_kind() == iced_x86::OpKind::REGISTER) {
      int w0 = 0;
      unsigned i0 = 0;
      if (!resolve_gpr(instr.op_register(0), w0, i0)) return false;
      if (w0 != form.width) return false;
      out.dst_is_memory = false;
      out.dst_index = i0;
    } else if (instr.op0_kind() == iced_x86::OpKind::MEMORY) {
      MemOperand mem;
      if (!resolve_memory_operand(instr, mem)) return false;
      out.dst_is_memory = true;
      out.dst_mem = mem;
    } else {
      return false;
    }

    if (form.src_kind == SrcKind::kRegister) {
      if (instr.op1_kind() != iced_x86::OpKind::REGISTER) return false;
      int w1 = 0;
      unsigned i1 = 0;
      if (!resolve_gpr(instr.op_register(1), w1, i1)) return false;
      if (w1 != form.width) return false;
      out.src_is_register = true;
      out.src_reg_index = i1;
    } else {
      out.src_is_register = false;
      out.src_imm = (form.src_kind == SrcKind::kImmediate8)
                        ? static_cast<std::int64_t>(static_cast<std::int8_t>(instr.immediate8()))
                        : static_cast<std::int64_t>(static_cast<std::int32_t>(instr.immediate32()));
    }
    return true;
  }

  // dst_is_op0 == false: operand 0 is always a plain register destination (R_RM encodings never
  // pair with an immediate in classify()'s table, so form.src_kind == kRegister always holds here).
  int w0 = 0;
  unsigned i0 = 0;
  if (instr.op0_kind() != iced_x86::OpKind::REGISTER) return false;
  if (!resolve_gpr(instr.op_register(0), w0, i0)) return false;
  if (w0 != form.width) return false;
  out.dst_is_memory = false;
  out.dst_index = i0;

  if (instr.op1_kind() == iced_x86::OpKind::REGISTER) {
    int w1 = 0;
    unsigned i1 = 0;
    if (!resolve_gpr(instr.op_register(1), w1, i1)) return false;
    if (w1 != form.width) return false;
    out.src_is_register = true;
    out.src_reg_index = i1;
  } else if (instr.op1_kind() == iced_x86::OpKind::MEMORY) {
    MemOperand mem;
    if (!resolve_memory_operand(instr, mem)) return false;
    out.src_is_memory = true;
    out.src_mem = mem;
  } else {
    return false;
  }
  return true;
}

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

bool classify_shift(iced_x86::Code code, ShiftRotateOp& op, int& width, bool& count_is_one) {
  using Code = iced_x86::Code;
  switch (code) {
    case Code::SHL_RM32_1: op = ShiftRotateOp::kShl; width = 4; count_is_one = true; return true;
    case Code::SHL_RM64_1: op = ShiftRotateOp::kShl; width = 8; count_is_one = true; return true;
    case Code::SHL_RM32_IMM8: op = ShiftRotateOp::kShl; width = 4; count_is_one = false; return true;
    case Code::SHL_RM64_IMM8: op = ShiftRotateOp::kShl; width = 8; count_is_one = false; return true;

    case Code::SHR_RM32_1: op = ShiftRotateOp::kShr; width = 4; count_is_one = true; return true;
    case Code::SHR_RM64_1: op = ShiftRotateOp::kShr; width = 8; count_is_one = true; return true;
    case Code::SHR_RM32_IMM8: op = ShiftRotateOp::kShr; width = 4; count_is_one = false; return true;
    case Code::SHR_RM64_IMM8: op = ShiftRotateOp::kShr; width = 8; count_is_one = false; return true;

    case Code::SAR_RM32_1: op = ShiftRotateOp::kSar; width = 4; count_is_one = true; return true;
    case Code::SAR_RM64_1: op = ShiftRotateOp::kSar; width = 8; count_is_one = true; return true;
    case Code::SAR_RM32_IMM8: op = ShiftRotateOp::kSar; width = 4; count_is_one = false; return true;
    case Code::SAR_RM64_IMM8: op = ShiftRotateOp::kSar; width = 8; count_is_one = false; return true;

    case Code::ROL_RM32_1: op = ShiftRotateOp::kRol; width = 4; count_is_one = true; return true;
    case Code::ROL_RM64_1: op = ShiftRotateOp::kRol; width = 8; count_is_one = true; return true;
    case Code::ROL_RM32_IMM8: op = ShiftRotateOp::kRol; width = 4; count_is_one = false; return true;
    case Code::ROL_RM64_IMM8: op = ShiftRotateOp::kRol; width = 8; count_is_one = false; return true;

    case Code::ROR_RM32_1: op = ShiftRotateOp::kRor; width = 4; count_is_one = true; return true;
    case Code::ROR_RM64_1: op = ShiftRotateOp::kRor; width = 8; count_is_one = true; return true;
    case Code::ROR_RM32_IMM8: op = ShiftRotateOp::kRor; width = 4; count_is_one = false; return true;
    case Code::ROR_RM64_IMM8: op = ShiftRotateOp::kRor; width = 8; count_is_one = false; return true;

    case Code::RCL_RM32_1: op = ShiftRotateOp::kRcl; width = 4; count_is_one = true; return true;
    case Code::RCL_RM64_1: op = ShiftRotateOp::kRcl; width = 8; count_is_one = true; return true;
    case Code::RCL_RM32_IMM8: op = ShiftRotateOp::kRcl; width = 4; count_is_one = false; return true;
    case Code::RCL_RM64_IMM8: op = ShiftRotateOp::kRcl; width = 8; count_is_one = false; return true;

    case Code::RCR_RM32_1: op = ShiftRotateOp::kRcr; width = 4; count_is_one = true; return true;
    case Code::RCR_RM64_1: op = ShiftRotateOp::kRcr; width = 8; count_is_one = true; return true;
    case Code::RCR_RM32_IMM8: op = ShiftRotateOp::kRcr; width = 4; count_is_one = false; return true;
    case Code::RCR_RM64_IMM8: op = ShiftRotateOp::kRcr; width = 8; count_is_one = false; return true;

    default: return false;
  }
}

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

// masked count == 0 is architecturally a no-op for flags (and, per a seven-fuzzer finding baked
// into shift_rm/rotate_left/rotate_right, the destination write-back still has to happen for
// 32-bit zero-extension even though nothing else changes) -- rather than special-case "compile
// the mov but skip every flag instruction," this just declines to compile that one instruction and
// lets the interpreter, which already handles it correctly, take it.
bool describe_shift(const iced_x86::Instruction& instr, DescribedShift& out) {
  ShiftRotateOp op;
  int width = 0;
  bool count_is_one = false;
  if (!classify_shift(instr.code(), op, width, count_is_one)) return false;
  if (instr.op0_kind() != iced_x86::OpKind::REGISTER) return false;

  int w0 = 0;
  unsigned i0 = 0;
  if (!resolve_gpr(instr.op_register(0), w0, i0)) return false;
  if (w0 != width) return false;

  const unsigned raw_count = count_is_one ? 1u : instr.immediate8();
  const unsigned count_mask = (width == 8) ? 63u : 31u;
  const unsigned masked = raw_count & count_mask;
  if (masked == 0) return false;

  out.op = op;
  out.width = width;
  out.dst_index = i0;
  out.masked_count = masked;

  switch (op) {
    case ShiftRotateOp::kShl:
    case ShiftRotateOp::kShr:
    case ShiftRotateOp::kSar:
      out.writable_flags_mask = kAluStatusFlagsMask;
      out.writes_of = true;
      break;
    case ShiftRotateOp::kRol:
    case ShiftRotateOp::kRor:
      out.writes_of = (masked == 1);
      out.writable_flags_mask = seven::kFlagCF | (out.writes_of ? seven::kFlagOF : 0);
      break;
    // RCL/RCR always write both CF and OF whenever they reach codegen at all (masked == 0 already
    // declined above) -- unlike ROL/ROR, OF here has no libLISA-measured "only at masked == 1"
    // carve-out, so it's unconditional (see rotate_carry_left/right in shift.cpp).
    case ShiftRotateOp::kRcl:
    case ShiftRotateOp::kRcr:
      out.writes_of = true;
      out.writable_flags_mask = seven::kFlagCF | seven::kFlagOF;
      break;
  }
  return true;
}

// CL-form shift/rotate, all seven ops, register operand only -- same memory-operand exclusion as
// the compile-time-count path above. Unlike DescribedShift, there's no masked_count field: CL is a
// runtime value, so the codegen below always compiles and branches internally on whether the
// masked count is zero, rather than deciding that at describe-time like the imm8/by-1 path can.
struct DescribedShiftCl {
  ShiftRotateOp op = ShiftRotateOp::kShl;
  int width = 0;
  unsigned dst_index = 0;
};

bool classify_shift_cl(iced_x86::Code code, ShiftRotateOp& op, int& width) {
  using Code = iced_x86::Code;
  switch (code) {
    case Code::SHL_RM32_CL: op = ShiftRotateOp::kShl; width = 4; return true;
    case Code::SHL_RM64_CL: op = ShiftRotateOp::kShl; width = 8; return true;
    case Code::SHR_RM32_CL: op = ShiftRotateOp::kShr; width = 4; return true;
    case Code::SHR_RM64_CL: op = ShiftRotateOp::kShr; width = 8; return true;
    case Code::SAR_RM32_CL: op = ShiftRotateOp::kSar; width = 4; return true;
    case Code::SAR_RM64_CL: op = ShiftRotateOp::kSar; width = 8; return true;
    case Code::ROL_RM32_CL: op = ShiftRotateOp::kRol; width = 4; return true;
    case Code::ROL_RM64_CL: op = ShiftRotateOp::kRol; width = 8; return true;
    case Code::ROR_RM32_CL: op = ShiftRotateOp::kRor; width = 4; return true;
    case Code::ROR_RM64_CL: op = ShiftRotateOp::kRor; width = 8; return true;
    case Code::RCL_RM32_CL: op = ShiftRotateOp::kRcl; width = 4; return true;
    case Code::RCL_RM64_CL: op = ShiftRotateOp::kRcl; width = 8; return true;
    case Code::RCR_RM32_CL: op = ShiftRotateOp::kRcr; width = 4; return true;
    case Code::RCR_RM64_CL: op = ShiftRotateOp::kRcr; width = 8; return true;
    default: return false;
  }
}

bool describe_shift_cl(const iced_x86::Instruction& instr, DescribedShiftCl& out) {
  ShiftRotateOp op;
  int width = 0;
  if (!classify_shift_cl(instr.code(), op, width)) return false;
  if (instr.op0_kind() != iced_x86::OpKind::REGISTER) return false;

  int w0 = 0;
  unsigned i0 = 0;
  if (!resolve_gpr(instr.op_register(0), w0, i0)) return false;
  if (w0 != width) return false;

  out.op = op;
  out.width = width;
  out.dst_index = i0;
  return true;
}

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

bool describe_push_pop(const iced_x86::Instruction& instr, DescribedPushPop& out) {
  using Code = iced_x86::Code;
  switch (instr.code()) {
    case Code::PUSH_R64:
    case Code::PUSH_RM64: {
      if (instr.op0_kind() == iced_x86::OpKind::MEMORY) {
        if (!resolve_memory_operand(instr, out.mem)) return false;
        out.kind = PushPopKind::kPushMem;
        return true;
      }
      if (instr.op0_kind() != iced_x86::OpKind::REGISTER) return false;
      unsigned idx = 0;
      if (!gpr64_index(instr.op_register(0), idx)) return false;
      out.kind = PushPopKind::kPushReg;
      out.reg_index = idx;
      return true;
    }
    case Code::PUSHQ_IMM8:
      out.kind = PushPopKind::kPushImm;
      out.imm = static_cast<std::int64_t>(static_cast<std::int8_t>(instr.immediate8()));
      return true;
    case Code::PUSHQ_IMM32:
      out.kind = PushPopKind::kPushImm;
      out.imm = static_cast<std::int64_t>(static_cast<std::int32_t>(instr.immediate32()));
      return true;
    case Code::POP_R64:
    case Code::POP_RM64: {
      if (instr.op0_kind() == iced_x86::OpKind::MEMORY) {
        if (!resolve_memory_operand(instr, out.mem)) return false;
        out.kind = PushPopKind::kPopMem;
        return true;
      }
      if (instr.op0_kind() != iced_x86::OpKind::REGISTER) return false;
      unsigned idx = 0;
      if (!gpr64_index(instr.op_register(0), idx)) return false;
      out.kind = PushPopKind::kPop;
      out.reg_index = idx;
      return true;
    }
    default:
      return false;
  }
}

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

// Hand-mapped from iced_x86::Code straight to the matching native asmjit::x86::CondCode, rather
// than trusting iced's own instr.condition_code() helper -- this vendored fork's rflags-info layer
// is a known-unreliable stub (see the iced_x86 rflags memory note), so anything past raw Code-based
// decode gets the same "verify against seven's own source, don't trust iced's derived info"
// treatment already applied everywhere else in this file. Long64 mode only, matching every other
// addressing/width assumption already baked into this compiler -- REL8/REL32 forms both resolve to
// the same absolute near_branch64() target, so there's no reason to distinguish them here.
bool classify_branch(const iced_x86::Instruction& instr, DescribedBranch& out) {
  using Code = iced_x86::Code;
  using CC = asmjit::x86::CondCode;
  out.fallthrough = instr.next_ip();

  switch (instr.code()) {
    case Code::JMP_REL8_64:
    case Code::JMP_REL32_64:
      out.kind = BranchKind::kJmp;
      out.target = instr.near_branch64();
      return true;
    case Code::CALL_REL32_64:
      out.kind = BranchKind::kCall;
      out.target = instr.near_branch64();
      return true;
    case Code::RETNQ:
      out.kind = BranchKind::kRet;
      out.ret_imm16 = 0;
      return true;
    case Code::RETNQ_IMM16:
      out.kind = BranchKind::kRet;
      out.ret_imm16 = instr.immediate16();
      return true;
    // JMP_RM32/CALL_RM32 are included deliberately, not just RM64: iced labels the Code by the
    // ENCODED operand size, and near indirect JMP/CALL has no way to encode a 32-bit operand size
    // in long mode at all -- a plain `jmp rax`/`call [rbx]` with no REX.W (the overwhelmingly
    // common case; REX.W is redundant here so real compilers don't emit it) decodes as the RM32
    // Code even though it's architecturally a full 64-bit indirect branch. The interpreter's own
    // handle_code_{JMP,CALL}_RM32 already special-cases exactly this for long64 mode (see
    // control_flow_internal.hpp's read_near_target_width, which promotes a register operand to
    // its 64-bit form and always reads 8 bytes for a memory operand). This compiler is long64-mode
    // only throughout, so there's no runtime mode check to make -- both RM32 and RM64 forms always
    // mean "read a 64-bit target," they just differ in how iced happened to label the register
    // operand's width, which resolve_gpr already looks past (it only cares about the register
    // INDEX here, not the label).
    case Code::JMP_RM64:
    case Code::JMP_RM32:
    case Code::CALL_RM64:
    case Code::CALL_RM32: {
      const bool is_jmp = instr.code() == Code::JMP_RM64 || instr.code() == Code::JMP_RM32;
      out.kind = is_jmp ? BranchKind::kJmpIndirect : BranchKind::kCallIndirect;
      if (instr.op0_kind() == iced_x86::OpKind::REGISTER) {
        int w = 0;
        unsigned idx = 0;
        if (!resolve_gpr(instr.op_register(0), w, idx)) return false;
        out.target_is_memory = false;
        out.target_reg_index = idx;
      } else if (instr.op0_kind() == iced_x86::OpKind::MEMORY) {
        MemOperand mem;
        if (!resolve_memory_operand(instr, mem)) return false;
        out.target_is_memory = true;
        out.target_mem = mem;
      } else {
        return false;
      }
      return true;
    }
    // Only the _64_ECX/_64_RCX (LOOP family) and _REL8_64 (JECXZ/JRCXZ) forms are reachable at
    // all -- compile_at declines any mode but long64, so this compiler's decoder really is always
    // constructed at bitness 64, which it was not when this comment was first written -- and the
    // 16/32-bit-suffixed Code values correspond to a 16- or 32-bit-mode DECODER, not an address-size
    // prefix within 64-bit mode, the exact same reason classify_branch already only matches Jcc's
    // _REL8_64/_REL32_64 variants above. ECX vs RCX (JECXZ vs JRCXZ, or the two LOOP suffixes) IS
    // address-size-prefix-driven and both remain fully reachable from a 64-bit decode.
    case Code::LOOP_REL8_64_ECX:
      out.kind = BranchKind::kLoopFamily;
      out.loop_kind = LoopFamilyKind::kLoop;
      out.counter_width = 4;
      out.target = instr.near_branch64();
      return true;
    case Code::LOOP_REL8_64_RCX:
      out.kind = BranchKind::kLoopFamily;
      out.loop_kind = LoopFamilyKind::kLoop;
      out.counter_width = 8;
      out.target = instr.near_branch64();
      return true;
    case Code::LOOPE_REL8_64_ECX:
      out.kind = BranchKind::kLoopFamily;
      out.loop_kind = LoopFamilyKind::kLoope;
      out.counter_width = 4;
      out.target = instr.near_branch64();
      return true;
    case Code::LOOPE_REL8_64_RCX:
      out.kind = BranchKind::kLoopFamily;
      out.loop_kind = LoopFamilyKind::kLoope;
      out.counter_width = 8;
      out.target = instr.near_branch64();
      return true;
    case Code::LOOPNE_REL8_64_ECX:
      out.kind = BranchKind::kLoopFamily;
      out.loop_kind = LoopFamilyKind::kLoopne;
      out.counter_width = 4;
      out.target = instr.near_branch64();
      return true;
    case Code::LOOPNE_REL8_64_RCX:
      out.kind = BranchKind::kLoopFamily;
      out.loop_kind = LoopFamilyKind::kLoopne;
      out.counter_width = 8;
      out.target = instr.near_branch64();
      return true;
    case Code::JECXZ_REL8_64:
      out.kind = BranchKind::kLoopFamily;
      out.loop_kind = LoopFamilyKind::kJecxz;
      out.counter_width = 4;
      out.target = instr.near_branch64();
      return true;
    case Code::JRCXZ_REL8_64:
      out.kind = BranchKind::kLoopFamily;
      out.loop_kind = LoopFamilyKind::kJecxz;
      out.counter_width = 8;
      out.target = instr.near_branch64();
      return true;
    default:
      break;
  }

  struct JccEntry {
    Code rel8;
    Code rel32;
    CC cond;
  };
  static constexpr JccEntry kJccTable[] = {
      {Code::JO_REL8_64, Code::JO_REL32_64, CC::kO},    {Code::JNO_REL8_64, Code::JNO_REL32_64, CC::kNO},
      {Code::JB_REL8_64, Code::JB_REL32_64, CC::kC},    {Code::JAE_REL8_64, Code::JAE_REL32_64, CC::kNC},
      {Code::JE_REL8_64, Code::JE_REL32_64, CC::kZ},    {Code::JNE_REL8_64, Code::JNE_REL32_64, CC::kNZ},
      {Code::JBE_REL8_64, Code::JBE_REL32_64, CC::kBE}, {Code::JA_REL8_64, Code::JA_REL32_64, CC::kNBE},
      {Code::JS_REL8_64, Code::JS_REL32_64, CC::kS},    {Code::JNS_REL8_64, Code::JNS_REL32_64, CC::kNS},
      {Code::JP_REL8_64, Code::JP_REL32_64, CC::kP},    {Code::JNP_REL8_64, Code::JNP_REL32_64, CC::kNP},
      {Code::JL_REL8_64, Code::JL_REL32_64, CC::kL},    {Code::JGE_REL8_64, Code::JGE_REL32_64, CC::kGE},
      {Code::JLE_REL8_64, Code::JLE_REL32_64, CC::kLE}, {Code::JG_REL8_64, Code::JG_REL32_64, CC::kG},
  };
  for (const auto& entry : kJccTable) {
    if (instr.code() == entry.rel8 || instr.code() == entry.rel32) {
      out.kind = BranchKind::kJcc;
      out.cond = entry.cond;
      out.target = instr.near_branch64();
      return true;
    }
  }
  return false;
}

// After a successful slow-path access, refreshes this address's jit_tlb slot from Memory's own
// page_data()/page_permissions() -- so a miss now warms the cache emit_mem_call's fast path checks
// next time the same page is touched. Only bothers for a single-page access (the fast path never
// caches or trusts anything else) and only when nothing could need to intercept this address
// anyway (jit_fast_path_blocked) -- populating a slot the fast path would never be allowed to use
// is just wasted work, not unsound, but there's no reason to do it.
void refresh_jit_tlb_slot(seven::Memory* memory, std::uint64_t address, std::size_t size) {
  if (memory->jit_fast_path_blocked) return;
  if ((address % seven::Memory::kPageSize) + size > seven::Memory::kPageSize) return;
  const auto page = address / seven::Memory::kPageSize;
  auto* data = memory->page_data(page);
  if (data == nullptr) return;
  auto& slot = memory->jit_tlb[page & (seven::Memory::kJitTlbSize - 1)];
  slot.guest_page = page;
  slot.host_data = data;
  slot.permissions = memory->page_permissions(page);
}

// Thin trampolines around seven::Memory::read/write, called from compiled code. Their entire
// purpose is presenting a plain 4-argument C-style ABI (memory, address, buffer, size) that raw
// asmjit codegen can call directly -- Memory::read/write are non-static member functions with a
// defaulted 5th (MemoryAccessKind) parameter, neither of which is something compiled code can call
// through cleanly. Resolving that default here (data_read/data_write, matching what an ALU
// operand's memory access always means) happens once, at C++ compile time. Both also refresh the
// jit_tlb slot for this address on success -- see refresh_jit_tlb_slot and emit_mem_call's fast
// path in BlockCompiler::compile below.
// 0 is failure; on success kAccessOk plus whichever reason the block must not just carry on.
// Separate bits because they filter differently: an epoch move only matters on this block's own
// pages, a device dispatch matters wherever it happened.
constexpr std::uint8_t kAccessOk = 1;
constexpr std::uint8_t kAccessCodeEpochMoved = 2;
constexpr std::uint8_t kAccessDeviceRan = 4;

// A device callback can install an embedder hook mid-block, and run() only checks
// jit_bypass_eligible on the way in, so the rest of the block would never fire it.
std::uint8_t seven_jit_mem_read(seven::Memory* memory, std::uint64_t address, void* dst, std::size_t size) {
  const auto devices_before = memory->device_dispatch_count();
  if (!memory->read(address, dst, size)) return 0;
  refresh_jit_tlb_slot(memory, address, size);
  return static_cast<std::uint8_t>(
      kAccessOk | (memory->device_dispatch_count() != devices_before ? kAccessDeviceRan : 0));
}

// kAccessCodeEpochMoved means Memory::write bumped the code epoch, i.e. the page was executable and
// some compiled block may have just been invalidated -- possibly this one. See kMustStopOffset.
std::uint8_t seven_jit_mem_write(seven::Memory* memory, std::uint64_t address, const void* src, std::size_t size) {
  const auto epoch_before = memory->code_epoch();
  const auto devices_before = memory->device_dispatch_count();
  if (!memory->write(address, src, size)) return 0;
  refresh_jit_tlb_slot(memory, address, size);
  return static_cast<std::uint8_t>(
      kAccessOk | (memory->code_epoch() != epoch_before ? kAccessCodeEpochMoved : 0) |
      (memory->device_dispatch_count() != devices_before ? kAccessDeviceRan : 0));
}

// True if any explicit operand is a legacy MMX (MM0-MM7) register. seven::Executor::
// simd_profile_allows() only reasons about the XMM/YMM/ZMM AVX/AVX-512 profile -- it doesn't gate
// MMX at all -- and MMX's callout-bridge safety hasn't been separately audited, so it stays
// excluded outright rather than assumed safe by omission.
bool touches_mmx_register(const iced_x86::Instruction& instr) {
  for (std::uint32_t i = 0; i < instr.op_count(); ++i) {
    if (instr.op_kind(i) != iced_x86::OpKind::REGISTER) continue;
    const auto reg = instr.op_register(i);
    if (reg >= iced_x86::Register::MM0 && reg <= iced_x86::Register::MM7) return true;
  }
  return false;
}

// Instructions whose handler can return a non-none StopReason for a reason OTHER than a checked
// memory access failing. can_fault() doesn't cover these -- no memory operand is involved -- but
// seven_jit_callout below has no way to tell "the handler legitimately wants to stop" apart from
// "this instruction isn't really supported": CompiledBlock's ABI only has room for full success or
// a stop-with-address that always gets reported as unsupported_instruction. Routing HLT through
// the callout bridge without this exclusion was a real bug, found by a benchmark whose loop body
// ended in HLT: HLT's own StopReason::halted got silently replaced with unsupported_instruction.
// UD0/UD1/UD2 have the exact same shape (unconditionally raise #UD -- and UD2 specifically is a
// pattern real compilers emit as a deliberate "unreachable" marker, not just a theoretical case).
// RSM and XSETBV are the same shape too, hand-verified against their handler source alongside the
// others, though both are privileged instructions unlikely to appear in normal user-mode code.
// This is not a claim that every handler in seven_core has been audited for this -- most of the
// rest that can return a non-none result do so only through a memory-fault path can_fault()
// already excludes -- just that these specific ones are confirmed and closed.
bool terminates_outside_memory_fault(iced_x86::Code code) {
  using Code = iced_x86::Code;
  switch (code) {
    case Code::HLT:
    case Code::UD0:
    case Code::UD0_R16_RM16:
    case Code::UD0_R32_RM32:
    case Code::UD0_R64_RM64:
    case Code::UD1_R16_RM16:
    case Code::UD1_R32_RM32:
    case Code::UD1_R64_RM64:
    case Code::UD2:
    case Code::RSM:
    case Code::XSETBV:
      return true;
    default:
      return false;
  }
}

// Eligible for the callout bridge below: no control-flow change (rules out CALL/RET/JMP/Jcc/LOOP/
// JECXZ/INT/IRET -- all their next-rip semantics, which this bridge doesn't replicate), not a
// trap-kind instruction (SYSCALL/CPUID/RDTSC/RDTSCP/INT* -- those need trap-hook dispatch, not
// this), no legacy MMX register operand (see touches_mmx_register), allowed under the compiled-in
// AVX/AVX-512/max-vector-width profile (seven::Executor::simd_profile_allows -- the exact gate
// step_impl() applies before calling dispatch_handler() for a SIMD instruction; a no-op true for
// any non-SIMD instruction, so it's safe to call unconditionally here), can't fault, and can't
// terminate through some other, non-fault path either (see terminates_outside_memory_fault). The
// can't-fault check is what actually matters for flag-liveness soundness: can_fault() is the same
// classifier compute_flag_liveness uses to force an earlier flag write to stay live across
// anything that might fault before its "cover" runs -- an instruction this bridge routes through
// dispatch_handler() is no different from one BlockCompiler compiles directly, so it needs the
// exact same treatment, not a separately-maintained guess.
// flow_control() above is a hand-rolled stub (see instruction_info.cpp) that only recognizes
// Jcc/JMP/CALL/RET/INT3. LOOP and JCXZ/JECXZ/JRCXZ report NEXT through it too, but classify_branch
// runs first and claims those, so they end a block correctly. IRET and the fast-syscall returns
// have no branch codegen here at all, so they reached the callout bridge instead: none is
// trap-kind (only SYSCALL is), none carries an OpKind::MEMORY operand so can_fault() is false, and
// none is in terminates_outside_memory_fault. Their handlers set ctx.control_flow_taken and rewrite
// rip, which seven_jit_callout stores while still reporting success -- so the block would carry on
// executing the instructions that followed, with rip already redirected to a target the guest
// controls (IRET pops it straight off the guest stack). A block has to end at any of these.
// The 16- and 32-bit LOOP/JECXZ/JRCXZ forms are here for the same reason. classify_branch claims
// only the 64-bit ones, on the assumption that nothing else decodes in this compiler -- but the
// guest picks the bitness itself with a far jmp/call/retf or sysexit/sysret, and compile_at is
// long64-only now precisely so that assumption holds. Listing them anyway means the bridge can
// never inline one even if some other path ever reaches this compiler at another bitness.
[[nodiscard]] bool redirects_control_flow(iced_x86::Code code) noexcept {
  switch (code) {
    case iced_x86::Code::IRETW: case iced_x86::Code::IRETD: case iced_x86::Code::IRETQ:
    case iced_x86::Code::SYSENTER:
    case iced_x86::Code::SYSEXITD: case iced_x86::Code::SYSEXITQ:
    case iced_x86::Code::SYSRETD: case iced_x86::Code::SYSRETQ:
    case iced_x86::Code::LOOP_REL8_16_CX: case iced_x86::Code::LOOP_REL8_32_CX:
    case iced_x86::Code::LOOP_REL8_16_ECX: case iced_x86::Code::LOOP_REL8_32_ECX:
    case iced_x86::Code::LOOP_REL8_16_RCX:
    case iced_x86::Code::LOOPE_REL8_16_CX: case iced_x86::Code::LOOPE_REL8_32_CX:
    case iced_x86::Code::LOOPE_REL8_16_ECX: case iced_x86::Code::LOOPE_REL8_32_ECX:
    case iced_x86::Code::LOOPE_REL8_16_RCX:
    case iced_x86::Code::LOOPNE_REL8_16_CX: case iced_x86::Code::LOOPNE_REL8_32_CX:
    case iced_x86::Code::LOOPNE_REL8_16_ECX: case iced_x86::Code::LOOPNE_REL8_32_ECX:
    case iced_x86::Code::LOOPNE_REL8_16_RCX:
    case iced_x86::Code::JECXZ_REL8_16: case iced_x86::Code::JECXZ_REL8_32:
    case iced_x86::Code::JRCXZ_REL8_16:
      return true;
    default:
      return false;
  }
}

bool classify_callout(const iced_x86::Instruction& instr) {
  if (iced_x86::InstructionExtensions::flow_control(instr) != iced_x86::FlowControl::NEXT) return false;
  if (redirects_control_flow(instr.code())) return false;
  if (seven::Executor::is_trap_instruction(instr.code())) return false;
  // Not covered by is_trap_instruction, and it has to be. An invalid opcode carries
  // TrapKind::invalid_opcode, but step_impl dispatches that one from its own branch rather than
  // through trap_kind_for_code, so the check above says no and the bridge used to inline it --
  // calling the handler directly, which never runs the trap hooks. An embedder's hook is allowed to
  // answer "handled" there and have execution carry on, so skipping it does not merely mislabel the
  // stop, it discards the embedder's answer. Trap hooks deliberately do not disable the JIT
  // (block_liveness_eligible), on the grounds that trap-kind instructions are always block-terminal,
  // which is exactly the invariant this restores.
  if (instr.code() == iced_x86::Code::INVALID) return false;
  if (touches_mmx_register(instr)) return false;
  if (!seven::Executor::simd_profile_allows(instr)) return false;
  if (seven::can_fault(instr)) return false;
  if (terminates_outside_memory_fault(instr.code())) return false;
  return true;
}

// Runs ONE instruction through the exact same per-opcode handler the interpreter uses
// (Executor::dispatch_handler), for an instruction BlockCompiler doesn't compile natively itself.
// `instr` points into CompiledBlock's own copy (see callout_instrs below), not the transient span
// compile() was called with -- it has to stay valid for as long as the compiled block does, not
// just for this compile() call.
//
// Reports a device dispatch like the memory trampolines do. Should be unreachable, since
// classify_callout only takes instructions can_fault() calls false, but that list has been wrong before.
std::uint8_t seven_jit_callout(seven::CpuState* state, seven::Memory* memory, const iced_x86::Instruction* instr,
                                std::uint64_t next_rip) {
  seven::detail::set_dead_flags_mask(0);
  const auto devices_before = memory->device_dispatch_count();
  seven::ExecutionContext ctx{*state, *memory, *instr, next_rip, false};
  const auto result = seven::Executor::dispatch_handler(ctx, instr->code());
  if (result.reason != seven::StopReason::none) {
    // terminates_outside_memory_fault above is an allowlist of confirmed cases, not a proof that
    // nothing else here can stop. A register-form DIV by zero is the obvious one it misses, and an
    // opcode that simply isn't in handled_codes.def is another. Hand the real reason back rather
    // than let the caller assume a memory fault.
    detail::callout_stop_reason() = result.reason;
    return 0;
  }
  state->rip = ctx.control_flow_taken ? seven::mask_instruction_pointer(*state, state->rip) : ctx.next_rip;
  state->gpr[4] = seven::mask_stack_pointer(*state, state->gpr[4]);
  return static_cast<std::uint8_t>(
      kAccessOk | (memory->device_dispatch_count() != devices_before ? kAccessDeviceRan : 0));
}

// Growable-function-table declarations. Present in <winnt.h> on recent SDKs but guarded behind
// version checks that don't reliably match the toolchain this builds with -- declared explicitly
// and resolved against ntdll.lib instead, same approach the verification diagnostics used.
extern "C" {
NTSYSAPI DWORD NTAPI RtlAddGrowableFunctionTable(PVOID* dynamic_table, PRUNTIME_FUNCTION function_table,
                                                  DWORD entry_count, DWORD maximum_entry_count,
                                                  ULONG_PTR range_base, ULONG_PTR range_end);
NTSYSAPI VOID NTAPI RtlGrowFunctionTable(PVOID dynamic_table, DWORD new_entry_count);
NTSYSAPI VOID NTAPI RtlDeleteGrowableFunctionTable(PVOID dynamic_table);
}

// Windows x64 SEH unwind info for BlockCompiler's compiled functions. Every compiled function emits
// the exact same fixed prologue/epilogue (push rbx; push rsi; push rdi; push r12; sub rsp,56 ...
// add rsp,56; pop r12; pop rdi; pop rsi; pop rbx; ret -- see the prologue/epilogue emission just
// below this namespace), so one 16-byte UNWIND_INFO blob describes every one of them; only each
// function's own RUNTIME_FUNCTION entry (BeginAddress/EndAddress/UnwindInfoAddress, all RVAs) is
// specific to that function.
//
// Registered via RtlAddGrowableFunctionTable/RtlGrowFunctionTable (Win8+) rather than one
// RtlAddFunctionTable call per compiled function. Both AddFunctionTable and its Delete counterpart
// take a process-wide EXCLUSIVE lock, and every stack walk takes it shared -- calling that per
// function would mean taking it on every single fuzzer iteration, which lands directly on top of
// this project's own watchdog thread (run_watchdog in seven-fuzzer's main.cpp), which suspends a
// hung worker and walks its stack to write a minidump. A thread suspended while holding that lock,
// with another thread blocked on it via a stack walk, is a real, previously-reported deadlock shape
// (Mozilla bug 1263595), not a hypothetical one. RtlGrowFunctionTable takes no such lock per call in
// practice (measured at a small fraction of a microsecond), so growing an existing table's entry
// count on every compile is cheap; only opening a NEW table takes the expensive, lock-holding path,
// and that only happens once per chunk (see below), not once per function.
//
// asmjit's JitAllocator doesn't expose its own underlying block boundaries (VirtualAlloc'd regions),
// so this deliberately doesn't try to track them. Instead each "chunk" is an address-space window
// THIS class picks for itself the first time a compiled function doesn't fit in the current chunk
// (out of range, or the entry-count cap reached), sized generously relative to how small a compiled
// function actually is. Every RUNTIME_FUNCTION entry only ever describes an address range asmjit
// itself returned from add() -- a chunk window ending up larger than what's actually used, or a real
// asmjit block spanning more than one chunk, is harmless; it just means more chunks than strictly
// necessary, never an incorrectly-described one.
//
// Verified end to end before landing this (not just reasoned about): a standalone repro matching
// this exact prologue/epilogue, with no unwind info registered, reliably crashes the WHOLE PROCESS
// past every layer of exception handling -- including an outer SEH __except that should catch
// almost anything -- when a real hardware fault occurs three frames under the compiled code, with
// the same _set_se_translator + try/catch shape seven-fuzzer's workers use. With this exact
// registration scheme in place, the same repro catches cleanly and runs the intervening frame's own
// destructor every time, deterministically, across repeated runs.
//
// kRegistrationEnabled is false. The mechanism above is correct in isolation -- proven, not assumed
// -- but actually registering it measurably made seven-fuzzer's --jit lane WORSE, not better, on a
// real 300-seed sweep (5000 iterations/seed, seed 0xC0FFEE): crash rate rose from a ~69-71% baseline
// (two runs, pre-fix) to ~75-77% (two runs, registration enabled), and the watchdog-hang rate rose
// from a steady ~0.3% to 2% then 3.7% across successive runs -- a growing trend, not noise. Isolated
// by re-running with the wrapper class fully in place but register_unwind() never called: crash rate
// dropped back to 63%, hang rate back to 0.3%, matching the pre-fix baseline (if anything slightly
// better). That rules out the extra function-call layer or the extra CodeHolder/Assembler use as the
// cause -- it's specifically calling RtlAddGrowableFunctionTable/RtlGrowFunctionTable, or the extra
// rt_.add() this class does for each chunk's unwind-info blob, that hurts. Most likely explanation,
// consistent with everything else this project has already found about this machine: seven-fuzzer's
// --jit lane already depends on a fragile ordering between Unicorn's per-iteration fresh-engine TCG
// codegen and asmjit's JitRuntime allocator (see the thread-clamp comment in seven-fuzzer's main.cpp
// and the "reachable executable-memory region" note on run_worker's lane ordering) -- this class adds
// MORE asmjit allocator activity (an extra tiny allocation per chunk, an OS call on every compile),
// and it's plausible that's perturbing that same fragile interaction rather than fixing anything it
// touches. Not confirmed further; would need to be root-caused properly (varying kChunkAddressSpan,
// moving the unwind-info blob off the shared JitAllocator, or instrumenting exactly what asmjit's
// allocator is doing around the calls that regress) before flipping this back on. The class stays in
// the codebase specifically so that work has verified encoding, a verified registration mechanism,
// and a verified isolation test to start from, instead of re-deriving all three from scratch.
class UnwindAwareJitRuntime {
 public:
  // asmjit maps its JIT pool RWX by default and only switches to dual mapping where the OS
  // forbids RWX outright, which Windows does not. That leaves one permanently writable and
  // executable region for the life of the process, holding code whose shape (and baked-in
  // immediates) the guest chose. Dual mapping puts the writable alias at a different address from
  // the executable one, so nothing that manages to write can reach what runs.
  //
  // Probed rather than assumed: some hardening policies and endpoint products refuse an executable
  // section mapping while still allowing RWX. Falling through to a failed add() would silently cost
  // the JIT for the whole run, so ask once, here, before any block exists to be invalidated.
  UnwindAwareJitRuntime() {
    asmjit::JitAllocator::CreateParams dual{};
    dual.options = asmjit::JitAllocatorOptions::kUseDualMapping;
    rt_ = std::make_unique<asmjit::JitRuntime>(&dual);

    asmjit::CodeHolder probe;
    probe.init(rt_->environment());
    asmjit::x86::Assembler probe_asm(&probe);
    probe_asm.ret();
    void* probe_fn = nullptr;
    if (rt_->add(&probe_fn, &probe) != asmjit::Error::kOk || probe_fn == nullptr) {
      rt_ = std::make_unique<asmjit::JitRuntime>();
      return;
    }
    rt_->release(probe_fn);
  }

  ~UnwindAwareJitRuntime() {
    // Every OS registration must be torn down BEFORE rt_'s own destructor (implicit, right after
    // this body runs) frees the underlying JIT memory each chunk's entries describe -- a table
    // outliving its memory is exactly the process-wide-corruption case this exists to prevent.
    for (auto& chunk : chunks_) {
      if (chunk.dynamic_table != nullptr) RtlDeleteGrowableFunctionTable(chunk.dynamic_table);
    }
  }

  UnwindAwareJitRuntime(const UnwindAwareJitRuntime&) = delete;
  UnwindAwareJitRuntime& operator=(const UnwindAwareJitRuntime&) = delete;

  template <typename Func>
  asmjit::Error add(Func* dst, asmjit::CodeHolder* code) noexcept {
    Func fn = nullptr;
    const asmjit::Error err = rt_->add(&fn, code);
    if (kRegistrationEnabled && err == asmjit::Error::kOk && fn != nullptr) {
      register_unwind(reinterpret_cast<std::uintptr_t>(fn), code->code_size());
    }
    *dst = fn;
    return err;
  }

  [[nodiscard]] const asmjit::Environment& environment() const noexcept { return rt_->environment(); }

 private:
  // See the class comment above -- correct in isolation, measurably worse for seven-fuzzer's --jit
  // lane in aggregate. Flip to true only alongside a fresh before/after sweep, not on faith that the
  // isolated proof generalizes.
  static constexpr bool kRegistrationEnabled = false;

  // Verified against block_compiler's exact prologue by an independent research pass and
  // cross-checked against a real MSVC-emitted .xdata blob for an equivalent push/sub sequence:
  //   offset 0x00: 01 09 05 00              Version=1 Flags=0 | SizeOfProlog=9 | CountOfCodes=5 | no frame reg
  //   offset 0x04: 09 62                    [0] CodeOffset=0x09 UWOP_ALLOC_SMALL   info=6 -> 6*8+8=56 (sub rsp,56)
  //   offset 0x06: 05 C0                    [1] CodeOffset=0x05 UWOP_PUSH_NONVOL   info=12 (R12)
  //   offset 0x08: 03 70                    [2] CodeOffset=0x03 UWOP_PUSH_NONVOL   info=7  (RDI)
  //   offset 0x0A: 02 60                    [3] CodeOffset=0x02 UWOP_PUSH_NONVOL   info=6  (RSI)
  //   offset 0x0C: 01 30                    [4] CodeOffset=0x01 UWOP_PUSH_NONVOL   info=3  (RBX)
  //   offset 0x0E: 00 00                    unused padding slot -- array must have an even count
  // The unwind-code array is stored in DECREASING CodeOffset order (Microsoft's own documented
  // rule): index 0 describes the LAST prologue instruction, pushes come last in reverse push order.
  // If BlockCompiler's prologue/epilogue shape ever changes, this blob (and SizeOfProlog above) must
  // change with it -- nothing here derives it from the actual emitted bytes.
  static constexpr std::uint8_t kUnwindInfoBytes[16] = {0x01, 0x09, 0x05, 0x00, 0x09, 0x62, 0x05, 0xC0,
                                                         0x03, 0x70, 0x02, 0x60, 0x01, 0x30, 0x00, 0x00};

  // Generous relative to actual compiled-function sizes (typically well under 1KB) -- this is a
  // self-chosen address-space window, not a claim about asmjit's real block size.
  static constexpr std::uintptr_t kChunkAddressSpan = 2ull * 1024 * 1024;
  static constexpr DWORD kMaxEntriesPerChunk = 4096;

  struct Chunk {
    PVOID dynamic_table = nullptr;
    std::uintptr_t range_base = 0;
    std::uintptr_t range_end = 0;
    std::uintptr_t last_end = 0;
    std::uintptr_t unwind_info_addr = 0;
    std::unique_ptr<RUNTIME_FUNCTION[]> entries;
    DWORD published_count = 0;
  };

  void register_unwind(std::uintptr_t fn_addr, std::size_t code_size) noexcept {
    const std::uintptr_t fn_end = fn_addr + code_size;

    if (!chunks_.empty()) {
      Chunk& c = chunks_.back();
      if (c.dynamic_table != nullptr && fn_addr >= c.last_end && fn_addr >= c.range_base && fn_end <= c.range_end &&
          c.published_count < kMaxEntriesPerChunk) {
        RUNTIME_FUNCTION& e = c.entries[c.published_count];
        e.BeginAddress = static_cast<DWORD>(fn_addr - c.range_base);
        e.EndAddress = static_cast<DWORD>(fn_end - c.range_base);
        e.UnwindInfoAddress = static_cast<DWORD>(c.unwind_info_addr - c.range_base);
        ++c.published_count;
        c.last_end = fn_end;
        RtlGrowFunctionTable(c.dynamic_table, c.published_count);
        return;
      }
    }

    open_new_chunk(fn_addr, fn_end);
  }

  // Registration failing anywhere in here (an unexpected asmjit layout, an OS call failing) just
  // leaves this one function without unwind info -- exactly as unprotected as every function was
  // before this class existed. Never fails compile() itself over a diagnostics-only capability.
  void open_new_chunk(std::uintptr_t fn_addr, std::uintptr_t fn_end) noexcept {
    Chunk c;
    c.entries = std::make_unique<RUNTIME_FUNCTION[]>(kMaxEntriesPerChunk);

    // The shared UNWIND_INFO blob is allocated through the SAME JitAllocator as the compiled
    // functions themselves specifically so its address is guaranteed to land in the same memory
    // pool -- a static/global variable's address has no such guarantee relative to wherever the JIT
    // heap ends up, and UnwindInfoAddress is only a 32-bit RVA.
    asmjit::CodeHolder uw_code;
    uw_code.init(rt_->environment());
    asmjit::x86::Assembler uw_a(&uw_code);
    uw_a.embed(kUnwindInfoBytes, sizeof(kUnwindInfoBytes));
    void* uw_ptr = nullptr;
    if (rt_->add(&uw_ptr, &uw_code) != asmjit::Error::kOk || uw_ptr == nullptr) return;

    c.unwind_info_addr = reinterpret_cast<std::uintptr_t>(uw_ptr);
    c.range_base = (std::min)(c.unwind_info_addr, fn_addr);
    c.range_end = c.range_base + kChunkAddressSpan;
    if (fn_end > c.range_end) return;

    RUNTIME_FUNCTION& e = c.entries[0];
    e.BeginAddress = static_cast<DWORD>(fn_addr - c.range_base);
    e.EndAddress = static_cast<DWORD>(fn_end - c.range_base);
    e.UnwindInfoAddress = static_cast<DWORD>(c.unwind_info_addr - c.range_base);
    c.published_count = 1;
    c.last_end = fn_end;

    const DWORD status = RtlAddGrowableFunctionTable(&c.dynamic_table, c.entries.get(), 1, kMaxEntriesPerChunk,
                                                       c.range_base, c.range_end);
    if (status != 0) return;

    chunks_.push_back(std::move(c));
  }

  // Dual mapping instead of asmjit's default. Without it the JIT arena is one RWX region for the
  // life of the process, and its contents are shaped by whatever the guest asked to be compiled,
  // immediates included. Dual mapping keeps the writable alias at a different address from the
  // executable one, so nothing that gets a write can reach the code that runs. asmjit only turns
  // this on by itself where the OS forbids RWX outright, which Windows does not.
  static asmjit::JitAllocator::CreateParams jit_params() noexcept {
    asmjit::JitAllocator::CreateParams params{};
    params.options = asmjit::JitAllocatorOptions::kUseDualMapping;
    return params;
  }

  std::vector<Chunk> chunks_;
  std::unique_ptr<asmjit::JitRuntime> rt_;
};

// A callout call bakes a pointer to its own Instruction copy directly into the compiled code as an
// immediate, so that copy has to outlive the compile() call the same way the JitRuntime itself
// does -- bundled into one keepalive object rather than adding a second shared_ptr field to
// CompiledBlock.
//
// This still does NOT call rt->release() on the compiled function when the keepalive is destroyed
// (a cache eviction, or a discarded compile_at() probe), even though every compile() call --
// including the throwaway zero-mask probe compile_at() does before every full-span real compile --
// otherwise permanently leaks its executable memory for the JitRuntime's whole lifetime. That
// release() call WAS added and verified correct in isolation once already (seven-jit's own 104+14
// test suite and benchmark suite both pass with it enabled, and a 100k-iteration standalone stress
// diagnostic hammering compile+release never reproduced any corruption), then reverted after
// seven-fuzzer's --jit lane hit fatal heap corruption that only appeared with release() enabled.
//
// Root cause: asmjit does not call RtlAddFunctionTable (or any equivalent) for the executable memory
// it hands out, so none of BlockCompiler's compiled functions had Windows SEH unwind info registered
// -- a hardware fault while compiled code was on the call stack made Windows treat it as a leaf
// function (the wrong assumption for a function with a real prologue), corrupting the unwind and
// surfacing as heap corruption somewhere downstream, unrelated-looking and much later. UnwindAwareJitRuntime
// above closes that specific gap -- verified via the standalone repro described on its own comment,
// not just reasoned about. What ISN'T yet re-verified is release() specifically: whether re-enabling
// it now that the unwind gap is closed is actually safe needs its own dedicated stress run under the
// exact conditions that caused the original corruption (seven-fuzzer's --jit lane, sustained random
// guest state, recompiling the same address repeatedly) before flipping it back on -- fixing the
// unwind gap removes the one confirmed root cause, but "confirmed root cause of the one crash we
// caught" is not the same claim as "the only thing release() could ever expose." Leaving release()
// disabled costs nothing beyond the leak JitExecutor::recycle() already bounds; re-enabling it
// prematurely costs a repeat of the exact fatal corruption this whole investigation was chasing. A
// caller that needs to bound the leak should keep using JitExecutor::recycle() (drops every cache
// entry and replaces the whole JitRuntime in one call, so the old runtime frees via ordinary C++
// destruction once its last CompiledBlock reference goes away, never via releasing memory a
// still-executing frame might be using) rather than waiting on this.
struct RuntimeKeepalive {
  std::shared_ptr<UnwindAwareJitRuntime> rt;
  std::vector<iced_x86::Instruction> callout_instrs;
};

// asmjit reports a refused encoding by returning an Error, and compile() below makes several
// hundred emit calls without checking a single one. A refusal leaves the code buffer exactly as it
// was and the instruction simply absent, so the block still assembles and still runs -- with
// whatever followed the hole reading registers and flags that nothing set. That is not a failure
// mode to leave detected only by whichever test happens to notice the behavior change, so latch it
// and decline the block; the interpreter covers anything this could not emit.
class EmitFailureLatch final : public asmjit::ErrorHandler {
 public:
  void handle_error(asmjit::Error, const char*, asmjit::BaseEmitter*) override { failed_ = true; }
  [[nodiscard]] bool failed() const noexcept { return failed_; }

 private:
  bool failed_ = false;
};

}  // namespace

struct BlockCompiler::Impl {
  std::shared_ptr<UnwindAwareJitRuntime> rt = std::make_shared<UnwindAwareJitRuntime>();
  std::size_t blocks_emitted = 0;
};

BlockCompiler::BlockCompiler() : impl_(std::make_unique<Impl>()) {}
BlockCompiler::~BlockCompiler() = default;

void BlockCompiler::reset() { impl_ = std::make_unique<Impl>(); }

std::size_t BlockCompiler::blocks_emitted() const noexcept { return impl_->blocks_emitted; }

std::optional<CompiledBlock> BlockCompiler::compile(std::span<const iced_x86::Instruction* const> instrs,
                                                      std::span<const std::uint64_t> dead_flags_masks) {
  if (instrs.empty() || instrs.size() != dead_flags_masks.size()) return std::nullopt;

  // Declared ahead of the CodeHolder that points at it, so it is still alive when that unwinds.
  EmitFailureLatch emit_failures;
  asmjit::CodeHolder code;
  code.init(impl_->rt->environment());
  code.set_error_handler(&emit_failures);
  asmjit::x86::Assembler a(&code);

  // Windows x64 ABI: EntryFn(state, memory, fault_address_out) arrive in rcx/rdx/r8. A memory
  // operand needs to call out to seven_jit_mem_read/write, and a `call` may clobber every volatile
  // register (rax/rcx/rdx/r8/r9/r10/r11) -- so anything that has to survive a call moves into a
  // non-volatile register up front, which in turn means this function now needs a real
  // prologue/epilogue (the register-only/immediate-only v1 never needed one at all, since it never
  // called anything). Applied uniformly to every compiled block, memory operands or not, rather
  // than maintaining two different EntryFn calling shapes.
  const auto state = asmjit::x86::rbx;          // seven::CpuState*
  const auto memory_reg = asmjit::x86::rsi;      // seven::Memory*
  const auto fault_out = asmjit::x86::rdi;       // uint64_t* fault_address_out
  const auto mem_addr = asmjit::x86::r12;        // this instruction's computed guest address, if any

  const auto scratch_dst = asmjit::x86::rax;
  const auto scratch_src = asmjit::x86::rdx;
  const auto scratch_flags = asmjit::x86::r8;
  const auto scratch_rflags = asmjit::x86::r9;
  const auto scratch_of = asmjit::x86::r10;  // shift/rotate OF staging only; unused by the ALU path.
  const auto call_target = asmjit::x86::r11;

  // [rsp+0, rsp+32) is shadow space for any call this function makes (required by the Windows x64
  // ABI regardless of whether the callee uses it); [rsp+32, rsp+40) is this function's own 8-byte
  // scratch slot for marshalling a memory operand's value across a read/write call; [rsp+40,
  // rsp+48) is a second slot, used only by indirect CALL to hold its already-resolved target
  // across the return-address push's own call (which reuses the first slot) -- the target can't
  // just be reloaded from its source register/memory after the push, since the push may have just
  // changed rsp itself (a target operand that reads through rsp, e.g. `call qword ptr [rsp]`,
  // would otherwise read the wrong address). [rsp+48, rsp+56) is unused padding, needed purely for
  // alignment: entry rsp is 8 mod 16 (the standard convention right after a `call` has pushed its
  // 8-byte return address), the 4 pushes above are 32 bytes (a multiple of 16, so they don't change
  // that remainder), and only a `sub rsp,N` with N itself 8 mod 16 brings rsp back to a real 16
  // boundary -- 48 is 0 mod 16 and silently leaves rsp still 8 mod 16 at every call site this
  // function makes, which is exactly wrong for `call`. This was a real, previously-unnoticed bug:
  // found via seven-fuzzer's seven-jit lane hitting a genuine misaligned-stack crash several frames
  // deep inside the callout bridge's interpreter call chain (a `movaps` local store in
  // math::wide_integer::operator<<, itself several calls under seven_jit_callout ->
  // handle_code_ORPD_XMM_XMMM128), not caught by this project's own tests because none of their
  // memory-operand/callout call sites happened to route into code sensitive enough to visibly crash
  // on a misaligned stack.
  constexpr std::int32_t kScratchSlotOffset = 32;
  constexpr std::int32_t kTargetSlotOffset = 40;
  // Sticky flag, set by the write path below whenever a store lands on an executable page. The
  // block has to stop at the end of that instruction: the bytes of any instruction after it may
  // have just changed, and staleness is only rechecked when the caller picks a block, never while
  // one is running. Lives in the frame's alignment padding, which nothing else uses.
  constexpr std::int32_t kMustStopOffset = 48;
  constexpr std::int32_t kFrameSize = 56;

  a.push(asmjit::x86::rbx);
  a.push(asmjit::x86::rsi);
  a.push(asmjit::x86::rdi);
  a.push(asmjit::x86::r12);
  a.sub(asmjit::x86::rsp, asmjit::imm(kFrameSize));
  a.mov(asmjit::x86::byte_ptr(asmjit::x86::rsp, kMustStopOffset), asmjit::imm(0));
  a.mov(state, asmjit::x86::rcx);
  a.mov(memory_reg, asmjit::x86::rdx);
  a.mov(fault_out, asmjit::x86::r8);

  const auto epilogue = a.new_label();
  const auto cleanup_and_return = [&] {
    a.add(asmjit::x86::rsp, asmjit::imm(kFrameSize));
    a.pop(asmjit::x86::r12);
    a.pop(asmjit::x86::rdi);
    a.pop(asmjit::x86::rsi);
    a.pop(asmjit::x86::rbx);
    a.ret();
  };

  const auto gpr_off = static_cast<int32_t>(offsetof(seven::CpuState, gpr));
  const auto rflags_off = static_cast<int32_t>(offsetof(seven::CpuState, rflags));
  const auto rip_off = static_cast<int32_t>(offsetof(seven::CpuState, rip));
  const auto rsp_off = gpr_off + 4 * 8;  // state->gpr[4] == RSP

  // Computes mem_addr for any of the three MemOperand kinds this compiler resolves. kAbsolute
  // (RIP-relative) needs no register reads at all -- iced's decoder already folded the
  // displacement against next_ip into a fixed absolute address at decode time, so it's just as
  // much a compile-time constant as a direct branch target. kBaseIndexDisp uses scratch_flags (r8)
  // as a throwaway temp for the index value -- safe because load_address always runs before
  // anything else touches r8 for this instruction (its real job, holding the flag-merge result,
  // starts later).
  const auto load_address = [&](const MemOperand& mem) {
    switch (mem.kind) {
      case MemOperand::Kind::kAbsolute:
        a.mov(mem_addr, asmjit::imm(mem.abs_target));
        break;
      case MemOperand::Kind::kBaseDisp:
        a.mov(mem_addr, asmjit::x86::qword_ptr(state, gpr_off + static_cast<int32_t>(mem.base_index) * 8));
        if (mem.disp != 0) a.add(mem_addr, asmjit::imm(mem.disp));
        break;
      case MemOperand::Kind::kBaseIndexDisp:
        a.mov(mem_addr, asmjit::x86::qword_ptr(state, gpr_off + static_cast<int32_t>(mem.base_index) * 8));
        a.mov(scratch_flags, asmjit::x86::qword_ptr(state, gpr_off + static_cast<int32_t>(mem.index_reg) * 8));
        a.lea(mem_addr, asmjit::x86::ptr(mem_addr, scratch_flags, mem.scale_shift, mem.disp));
        break;
    }
  };

  // JIT-visible fast-path memory TLB: mirrors seven::Memory's public JitTlbSlot layout via offsetof,
  // the same way gpr_off/rflags_off/rip_off above mirror CpuState's layout. See JitTlbSlot's own
  // doc comment (memory.hpp) for the invalidation contract this leans on -- Memory clears/gates it
  // on every operation that could make a cached host_data pointer or permissions byte stale; this
  // file only ever reads it (fast path) or repopulates one slot at a time (slow path, in the
  // trampolines below), never invents its own coherence rule.
  using JitTlbSlot = seven::Memory::JitTlbSlot;
  const auto jit_blocked_off = static_cast<std::int32_t>(offsetof(seven::Memory, jit_fast_path_blocked));
  const auto jit_hits_off = static_cast<std::int32_t>(offsetof(seven::Memory, jit_fast_path_hits));
  const auto jit_tlb_off = static_cast<std::int32_t>(offsetof(seven::Memory, jit_tlb));
  const auto slot_page_off = static_cast<std::int32_t>(offsetof(JitTlbSlot, guest_page));
  const auto slot_data_off = static_cast<std::int32_t>(offsetof(JitTlbSlot, host_data));
  const auto slot_perm_off = static_cast<std::int32_t>(offsetof(JitTlbSlot, permissions));
  const auto slot_size = static_cast<std::int32_t>(sizeof(JitTlbSlot));
  constexpr std::uint64_t kJitTlbMask = seven::Memory::kJitTlbSize - 1;
  constexpr std::uint8_t kWritePermBit = static_cast<std::uint8_t>(seven::MemoryPermission::write);
  constexpr std::uint8_t kExecutePermBit = static_cast<std::uint8_t>(seven::MemoryPermission::execute);

  // Calls seven_jit_mem_read/write(memory_reg, mem_addr, &scratch_slot, width) on a miss. On
  // failure (AL==0), records `fault_index` and mem_addr as this call's return value /
  // *fault_address_out and jumps straight to the shared epilogue -- every earlier instruction's
  // effects (including this one's own flag write, if the fault is on a destination write-back) are
  // already committed by that point, matching how seven_core's own handlers set flags before
  // attempting the write-back (see add.cpp's handle_code_ADD_RM8_R8 -- set_add_flags runs before
  // write_operand's fault check).
  //
  // Before ever making that call, tries a fast path: a single-page access whose page has a valid
  // entry in Memory::jit_tlb, with the right permission bit set for this access's direction, is
  // read/written directly against the cached host pointer -- no call, no argument marshalling, no
  // callee prologue/epilogue. Falls through to the exact same slow path on ANY doubt at all
  // (globally blocked by a hook/MMIO/passthrough, crosses a page boundary, this page isn't cached,
  // or the cached permission bit doesn't allow this access) -- correctness never depends on the
  // fast path firing, only throughput does. The slow-path trampolines populate/refresh the
  // relevant slot on every call, so a miss now warms the cache for next time.
  // The guest page range this block's own bytes occupy. instrs may be longer than what ends up
  // compiling, which only makes the range wider than it needs to be -- erring towards stopping the
  // block one time too many is free, erring the other way is the bug this guards.
  const auto block_first_page = instrs.front()->ip() / seven::Memory::kPageSize;
  const auto block_last_byte = instrs.back()->ip() + (instrs.back()->length() - 1);
  const auto block_last_page = block_last_byte < instrs.front()->ip()
                                   ? ~std::uint64_t{0} / seven::Memory::kPageSize
                                   : block_last_byte / seven::Memory::kPageSize;

  // Set by emit_mem_call whenever the instruction being compiled stores to guest memory, cleared at
  // the top of each iteration. Decides, at compile time, which instructions need the runtime
  // code-changed check emitted after them -- see emit_stop_if_must_stop.
  bool touched_memory = false;
  const auto emit_mem_call = [&](void* trampoline, int width, std::size_t fault_index) {
    const bool is_write = trampoline == reinterpret_cast<void*>(&seven_jit_mem_write);
    // Reads count too, not just writes: a read can reach a device just as a write can, and the
    // stop check below is what turns that dispatch into an actual stop.
    touched_memory = true;
    const auto slow_path = a.new_label();
    const auto fast_done = a.new_label();

    // The fast path below can only perform a 4- or 8-byte access, and its single-page check is
    // written in terms of `width`. Those two agree today because classify() never produces any
    // other width, but nothing enforces that: a 1- or 2-byte form would pass a bounds check that
    // leaves room for 1 byte and then store 4, and three bytes past the end of PageEntry::data is
    // that page's own permissions byte. Anything it cannot do exactly, it does not do at all -- the
    // trampoline handles every width correctly.
    const bool fast_path_handles_width = (width == 4 || width == 8);
    if (fast_path_handles_width) {
      a.cmp(asmjit::x86::byte_ptr(memory_reg, jit_blocked_off), asmjit::imm(0));
      a.j(asmjit::x86::CondCode::kNZ, slow_path);

      // Single-page check: (mem_addr & 0xFFF) must leave room for `width` more bytes before the page
      // ends. An access straddling two pages is never cached by the slow path below either, so it
      // would never hit this way anyway -- this just avoids computing a wrong host pointer for one.
      a.mov(asmjit::x86::rax, mem_addr);
      a.and_(asmjit::x86::rax, asmjit::imm(0xFFF));
      a.cmp(asmjit::x86::rax, asmjit::imm(0x1000 - width));
      a.j(asmjit::x86::CondCode::kA, slow_path);

      a.mov(asmjit::x86::rdx, mem_addr);
      a.shr(asmjit::x86::rdx, 12);  // guest page index

      a.mov(asmjit::x86::r8, asmjit::x86::rdx);
      a.and_(asmjit::x86::r8, asmjit::imm(kJitTlbMask));
      a.imul(asmjit::x86::r8, asmjit::x86::r8, asmjit::imm(slot_size));
      a.lea(asmjit::x86::r8, asmjit::x86::ptr(memory_reg, asmjit::x86::r8, 0, jit_tlb_off));  // r8 = &slot

      a.cmp(asmjit::x86::qword_ptr(asmjit::x86::r8, slot_page_off), asmjit::x86::rdx);
      a.j(asmjit::x86::CondCode::kNE, slow_path);

      const std::uint8_t required_perm = is_write ? kWritePermBit : seven::kMemoryPermissionAll;
      a.test(asmjit::x86::byte_ptr(asmjit::x86::r8, slot_perm_off), asmjit::imm(required_perm));
      a.j(asmjit::x86::CondCode::kZ, slow_path);

      if (is_write) {
        // Memory::write() bumps code_epoch_ (and the page's own entry->code_epoch) whenever the
        // written page is also executable -- that's the only signal cache_entry_stale() has to
        // invalidate a CompiledBlock after self-modifying code. This fast path stores straight into
        // host_data and never calls write(), so an RWX page must always fall through to the slow-path
        // trampoline instead, or a write here would silently never invalidate a stale cached block.
        a.test(asmjit::x86::byte_ptr(asmjit::x86::r8, slot_perm_off), asmjit::imm(kExecutePermBit));
        a.j(asmjit::x86::CondCode::kNZ, slow_path);
      }

      a.mov(asmjit::x86::r10, asmjit::x86::qword_ptr(asmjit::x86::r8, slot_data_off));
      a.add(asmjit::x86::r10, asmjit::x86::rax);  // rax still holds the page offset from above

      if (is_write) {
        if (width == 8) {
          a.mov(asmjit::x86::rax, asmjit::x86::qword_ptr(asmjit::x86::rsp, kScratchSlotOffset));
          a.mov(asmjit::x86::qword_ptr(asmjit::x86::r10), asmjit::x86::rax);
        } else {
          a.mov(asmjit::x86::eax, asmjit::x86::dword_ptr(asmjit::x86::rsp, kScratchSlotOffset));
          a.mov(asmjit::x86::dword_ptr(asmjit::x86::r10), asmjit::x86::eax);
        }
      } else {
        if (width == 8) {
          a.mov(asmjit::x86::rax, asmjit::x86::qword_ptr(asmjit::x86::r10));
          a.mov(asmjit::x86::qword_ptr(asmjit::x86::rsp, kScratchSlotOffset), asmjit::x86::rax);
        } else {
          a.mov(asmjit::x86::eax, asmjit::x86::dword_ptr(asmjit::x86::r10));
          a.mov(asmjit::x86::dword_ptr(asmjit::x86::rsp, kScratchSlotOffset), asmjit::x86::eax);
        }
      }
      a.inc(asmjit::x86::qword_ptr(memory_reg, jit_hits_off));
      a.jmp(fast_done);
    }

    a.bind(slow_path);
    a.mov(asmjit::x86::rcx, memory_reg);
    a.mov(asmjit::x86::rdx, mem_addr);
    a.lea(asmjit::x86::r8, asmjit::x86::qword_ptr(asmjit::x86::rsp, kScratchSlotOffset));
    a.mov(asmjit::x86::r9, asmjit::imm(width));
    a.mov(call_target, asmjit::imm(reinterpret_cast<std::uint64_t>(trampoline)));
    a.call(call_target);
    const auto ok = a.new_label();
    a.test(asmjit::x86::al, asmjit::x86::al);
    a.j(asmjit::x86::CondCode::kNZ, ok);
    a.mov(asmjit::x86::rax, asmjit::imm(fault_index));
    a.mov(asmjit::x86::qword_ptr(fault_out), mem_addr);
    a.jmp(epilogue);
    a.bind(ok);
    if (is_write) {
      // The write moved the code epoch, i.e. it landed on an executable page and may have
      // invalidated some compiled block. Only this block's own pages matter here -- a store that
      // rewrites some other block is caught when that one is next resolved -- and both bounds are
      // compile-time constants. r10 and call_target are both dead at this point and this is the
      // slow path only; a write to an executable page never takes the fast path (see the
      // execute-bit test above).
      //
      // The bounds go through call_target rather than being compared as immediates: cmp has no
      // 64-bit immediate form, and a page index stops fitting a 32-bit one above 8TB, which is
      // where an ordinary image gets loaded. asmjit refuses that encoding and emits nothing at all,
      // which left both jumps below reading whatever flags the shr had set.
      const auto unchanged = a.new_label();
      a.test(asmjit::x86::al, asmjit::imm(kAccessCodeEpochMoved));
      a.j(asmjit::x86::CondCode::kZ, unchanged);
      a.mov(asmjit::x86::r10, mem_addr);
      a.shr(asmjit::x86::r10, 12);
      a.mov(call_target, asmjit::imm(block_first_page));
      a.cmp(asmjit::x86::r10, call_target);
      a.j(asmjit::x86::CondCode::kB, unchanged);
      a.mov(call_target, asmjit::imm(block_last_page));
      a.cmp(asmjit::x86::r10, call_target);
      a.j(asmjit::x86::CondCode::kA, unchanged);
      a.mov(asmjit::x86::byte_ptr(asmjit::x86::rsp, kMustStopOffset), asmjit::imm(1));
      a.bind(unchanged);
    }
    // A device ran underneath this access. Nothing to filter on: what it may have changed is the
    // executor's configuration, not a page. al survives the block above, which only touches r10.
    {
      const auto no_device = a.new_label();
      a.test(asmjit::x86::al, asmjit::imm(kAccessDeviceRan));
      a.j(asmjit::x86::CondCode::kZ, no_device);
      a.mov(asmjit::x86::byte_ptr(asmjit::x86::rsp, kMustStopOffset), asmjit::imm(1));
      a.bind(no_device);
    }

    a.bind(fast_done);
  };

  // Emitted at the end of any instruction that stored to memory: if that store landed on an
  // executable page, the instructions after it in this block may no longer be the ones it was
  // compiled from, so stop here and let the caller re-resolve rip from scratch. The high bit marks
  // this as a clean stop rather than the fault an early return normally means.
  // A guest-supplied branch target that is not canonical is a #GP at the branch itself, with rip
  // and rsp both left alone -- branch_target_fault in the interpreter's control_flow_internal.hpp.
  // Reporting it down emit_mem_call's fault channel gets the right reason for free, since
  // JitExecutor derives general_protection from a non-canonical fault address. sar by 47 leaves
  // bits 63:47 sign-replicated, so a canonical target lands on 0 or -1 and nothing else does.
  const auto emit_canonical_target_check = [&](std::size_t fault_index) {
    const auto ok = a.new_label();
    a.mov(call_target, scratch_dst);
    a.sar(call_target, asmjit::imm(47));
    a.inc(call_target);
    a.cmp(call_target, asmjit::imm(1));
    a.j(asmjit::x86::CondCode::kBE, ok);
    a.mov(asmjit::x86::qword_ptr(fault_out), scratch_dst);
    a.mov(asmjit::x86::rax, asmjit::imm(fault_index));
    a.jmp(epilogue);
    a.bind(ok);
  };

  const auto emit_stop_if_must_stop = [&](std::size_t completed) {
    const auto keep_going = a.new_label();
    a.cmp(asmjit::x86::byte_ptr(asmjit::x86::rsp, kMustStopOffset), asmjit::imm(0));
    a.j(asmjit::x86::CondCode::kE, keep_going);
    a.mov(asmjit::x86::rax, asmjit::imm(static_cast<std::uint64_t>(completed) | CompiledBlock::kCleanStopBit));
    a.jmp(epilogue);
    a.bind(keep_going);
  };

  // Calls seven_jit_callout(state, memory_reg, instr_ptr, next_rip). instr_ptr and next_rip are
  // both compile-time constants (the callout'd instruction's own address/length never change), so
  // they're baked in as immediates rather than computed. On failure, reports the instruction's own
  // address as the fault location -- matches what Executor::unsupported() itself reports for the
  // same StopReason::unsupported_instruction case, since there's no guest memory address to point
  // at here.
  const auto emit_callout_call = [&](const iced_x86::Instruction* instr_ptr, std::uint64_t instr_ip,
                                      std::uint64_t next_rip, std::size_t fault_index) {
    a.mov(asmjit::x86::rcx, state);
    a.mov(asmjit::x86::rdx, memory_reg);
    a.mov(asmjit::x86::r8, asmjit::imm(reinterpret_cast<std::uint64_t>(instr_ptr)));
    a.mov(asmjit::x86::r9, asmjit::imm(next_rip));
    a.mov(call_target, asmjit::imm(reinterpret_cast<std::uint64_t>(&seven_jit_callout)));
    a.call(call_target);
    const auto ok = a.new_label();
    a.test(asmjit::x86::al, asmjit::x86::al);
    a.j(asmjit::x86::CondCode::kNZ, ok);
    a.mov(scratch_src, asmjit::imm(instr_ip));
    a.mov(asmjit::x86::qword_ptr(fault_out), scratch_src);
    a.mov(asmjit::x86::rax, asmjit::imm(fault_index));
    a.jmp(epilogue);
    a.bind(ok);
    // Same reasoning as the memory trampolines': a device callback that ran under this handler is
    // free to have installed a hook, and the rest of the block would not see it.
    touched_memory = true;
    const auto no_device = a.new_label();
    a.test(asmjit::x86::al, asmjit::imm(kAccessDeviceRan));
    a.j(asmjit::x86::CondCode::kZ, no_device);
    a.mov(asmjit::x86::byte_ptr(asmjit::x86::rsp, kMustStopOffset), asmjit::imm(1));
    a.bind(no_device);
  };

  // Storage for callout'd instructions' own copies -- see RuntimeKeepalive. Reserved up front so
  // push_back never reallocates mid-loop and invalidates a pointer already baked into earlier
  // codegen.
  std::vector<iced_x86::Instruction> callout_instrs;
  callout_instrs.reserve(instrs.size());

  std::size_t compiled = 0;
  bool ends_in_branch = false;
  for (std::size_t i = 0; i < instrs.size(); ++i) {
    touched_memory = false;
    DescribedInstr instr;
    if (describe(*instrs[i], instr)) {
      const bool is_64 = instr.width == 8;
      const auto dst_reg = is_64 ? scratch_dst : scratch_dst.r32();
      const auto src_reg = is_64 ? scratch_src : scratch_src.r32();

      // Load the operands. Whichever one is memory (at most one can be -- see DescribedInstr) has
      // to be loaded FIRST, via its call. A call clobbers every volatile register, including
      // scratch_dst/scratch_src themselves (rax/rdx) -- loading the other, always-a-plain-register
      // operand before that call would have it stomped the moment the call's argument marshalling
      // (or the callee) touched the same register. Loading it after the call is safe since nothing
      // past that point makes another call for this instruction.
      if (instr.dst_is_memory) {
        load_address(instr.dst_mem);
        emit_mem_call(reinterpret_cast<void*>(&seven_jit_mem_read), instr.width, i);
        if (is_64) a.mov(scratch_dst, asmjit::x86::qword_ptr(asmjit::x86::rsp, kScratchSlotOffset));
        else a.mov(scratch_dst.r32(), asmjit::x86::dword_ptr(asmjit::x86::rsp, kScratchSlotOffset));

        if (instr.src_is_register) {
          const auto src_off = gpr_off + static_cast<int32_t>(instr.src_reg_index) * 8;
          if (is_64) a.mov(scratch_src, asmjit::x86::qword_ptr(state, src_off));
          else a.mov(scratch_src.r32(), asmjit::x86::dword_ptr(state, src_off));
        }
      } else if (instr.src_is_memory) {
        load_address(instr.src_mem);
        emit_mem_call(reinterpret_cast<void*>(&seven_jit_mem_read), instr.width, i);
        if (is_64) a.mov(scratch_src, asmjit::x86::qword_ptr(asmjit::x86::rsp, kScratchSlotOffset));
        else a.mov(scratch_src.r32(), asmjit::x86::dword_ptr(asmjit::x86::rsp, kScratchSlotOffset));

        const auto dst_off = gpr_off + static_cast<int32_t>(instr.dst_index) * 8;
        if (is_64) a.mov(scratch_dst, asmjit::x86::qword_ptr(state, dst_off));
        else a.mov(scratch_dst.r32(), asmjit::x86::dword_ptr(state, dst_off));
      } else {
        const auto dst_off = gpr_off + static_cast<int32_t>(instr.dst_index) * 8;
        if (is_64) a.mov(scratch_dst, asmjit::x86::qword_ptr(state, dst_off));
        else a.mov(scratch_dst.r32(), asmjit::x86::dword_ptr(state, dst_off));

        if (instr.src_is_register) {
          const auto src_off = gpr_off + static_cast<int32_t>(instr.src_reg_index) * 8;
          if (is_64) a.mov(scratch_src, asmjit::x86::qword_ptr(state, src_off));
          else a.mov(scratch_src.r32(), asmjit::x86::dword_ptr(state, src_off));
        }
      }

      // ADC/SBB read the carry flag as an input, not just write one -- native EFLAGS.CF is
      // whatever the host last left it as (and, now, whatever a memory call above left it as
      // too), so it has to be seeded from the guest's CF right before the op, after every operand
      // load (including any calls) is done. `bt` sets CF to the tested bit without touching any
      // GPR, so this doesn't disturb anything the op itself needs. kFlagCF is bit 0 of rflags by
      // construction (see types.hpp), the same bit `bt reg, 0` tests.
      if (instr.op == AluOp::kAdc || instr.op == AluOp::kSbb) {
        a.mov(scratch_rflags, asmjit::x86::qword_ptr(state, rflags_off));
        a.bt(scratch_rflags, 0);
      }

      if (instr.src_is_register || instr.src_is_memory) {
        switch (instr.op) {
          case AluOp::kAdd: a.add(dst_reg, src_reg); break;
          case AluOp::kSub: a.sub(dst_reg, src_reg); break;
          case AluOp::kAnd: a.and_(dst_reg, src_reg); break;
          case AluOp::kOr: a.or_(dst_reg, src_reg); break;
          case AluOp::kXor: a.xor_(dst_reg, src_reg); break;
          case AluOp::kCmp: a.cmp(dst_reg, src_reg); break;
          case AluOp::kAdc: a.adc(dst_reg, src_reg); break;
          case AluOp::kSbb: a.sbb(dst_reg, src_reg); break;
        }
      } else {
        const auto imm = asmjit::imm(instr.src_imm);
        switch (instr.op) {
          case AluOp::kAdd: a.add(dst_reg, imm); break;
          case AluOp::kSub: a.sub(dst_reg, imm); break;
          case AluOp::kAnd: a.and_(dst_reg, imm); break;
          case AluOp::kOr: a.or_(dst_reg, imm); break;
          case AluOp::kXor: a.xor_(dst_reg, imm); break;
          case AluOp::kCmp: a.cmp(dst_reg, imm); break;
          case AluOp::kAdc: a.adc(dst_reg, imm); break;
          case AluOp::kSbb: a.sbb(dst_reg, imm); break;
        }
      }

      const std::uint64_t dead = dead_flags_masks[i] & kAluStatusFlagsMask;
      const std::uint64_t live = kAluStatusFlagsMask & ~dead;
      if (live != 0) {
        a.pushfq();
        a.pop(scratch_flags);
        a.and_(scratch_flags, asmjit::imm(live));
        a.mov(scratch_rflags, asmjit::x86::qword_ptr(state, rflags_off));
        a.and_(scratch_rflags, asmjit::imm(~live));
        a.or_(scratch_rflags, scratch_flags);
        a.mov(asmjit::x86::qword_ptr(state, rflags_off), scratch_rflags);
      }

      // Write back, matching seven_core's own ordering: flags are already committed above
      // regardless of whether this write succeeds (see emit_mem_call's comment).
      if (instr.op != AluOp::kCmp) {
        if (instr.dst_is_memory) {
          if (is_64) a.mov(asmjit::x86::qword_ptr(asmjit::x86::rsp, kScratchSlotOffset), scratch_dst);
          else a.mov(asmjit::x86::dword_ptr(asmjit::x86::rsp, kScratchSlotOffset), scratch_dst.r32());
          emit_mem_call(reinterpret_cast<void*>(&seven_jit_mem_write), instr.width, i);
        } else {
          const auto dst_off = gpr_off + static_cast<int32_t>(instr.dst_index) * 8;
          // A 32-bit destination write zero-extends into the full 64-bit register on real
          // hardware -- storing the full 64-bit scratch_dst here after a 32-bit op reproduces
          // that for free.
          a.mov(asmjit::x86::qword_ptr(state, dst_off), scratch_dst);
        }
      }

      ++compiled;
      if (touched_memory) emit_stop_if_must_stop(compiled);
      continue;
    }

    DescribedShift shift;
    if (describe_shift(*instrs[i], shift)) {
      const auto dst_off = gpr_off + static_cast<int32_t>(shift.dst_index) * 8;
      const auto working = (shift.width == 8) ? scratch_dst : scratch_dst.r32();

      // Load the pre-shift value first -- OF (and, for ROL/ROR, the software CF/OF edge bits) need
      // specific bits of the ORIGINAL operand, and the native shift/rotate below destroys it in
      // place. Using the full 64-bit view for the bt/set sequence (rather than switching to r32 for
      // the 32-bit-width case) is safe because a 32-bit load already zero-extends the upper half,
      // so bit indices 0..(width*8-1) read the same value either way.
      if (shift.width == 8) {
        a.mov(scratch_dst, asmjit::x86::qword_ptr(state, dst_off));
      } else {
        a.mov(scratch_dst.r32(), asmjit::x86::dword_ptr(state, dst_off));
      }

      const auto msb_bit = asmjit::imm(shift.width * 8 - 1);
      const auto next_msb_bit = asmjit::imm(shift.width * 8 - 2);

      // Computes the OF bit seven's interpreter would write, straight from the pre-shift operand's
      // edge bits -- never from native hardware, since OF here is either genuinely undefined
      // (ROL/ROR at masked count > 1, outside the one case real silicon happens to define) or a
      // libLISA-measured quirk (SHL/SHR/SAR at any count) that this project isn't willing to bet on
      // matching whatever CPU actually runs the compiled code. See DescribedShift's comment.
      switch (shift.op) {
        case ShiftRotateOp::kShl:
          a.bt(scratch_dst, msb_bit);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::r10b);
          a.bt(scratch_dst, next_msb_bit);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::dl);
          a.xor_(asmjit::x86::r10b, asmjit::x86::dl);
          break;
        case ShiftRotateOp::kShr:
          a.bt(scratch_dst, msb_bit);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::r10b);
          break;
        case ShiftRotateOp::kSar:
          // Always 0 -- clear the full register rather than special-casing the merge step below.
          a.xor_(scratch_of, scratch_of);
          break;
        case ShiftRotateOp::kRol:
          if (shift.writes_of) {
            a.bt(scratch_dst, msb_bit);
            a.set(asmjit::x86::CondCode::kC, asmjit::x86::r10b);
            a.bt(scratch_dst, next_msb_bit);
            a.set(asmjit::x86::CondCode::kC, asmjit::x86::dl);
            a.xor_(asmjit::x86::r10b, asmjit::x86::dl);
          }
          break;
        case ShiftRotateOp::kRor:
          if (shift.writes_of) {
            a.bt(scratch_dst, asmjit::imm(0));
            a.set(asmjit::x86::CondCode::kC, asmjit::x86::r10b);
            a.bt(scratch_dst, msb_bit);
            a.set(asmjit::x86::CondCode::kC, asmjit::x86::dl);
            a.xor_(asmjit::x86::r10b, asmjit::x86::dl);
          }
          break;
        // RCL's OF formula is identical in shape to ROL's (old_msb ^ old_next_msb) -- it's just
        // unconditional here since describe_shift only ever reaches kRcl with writes_of == true.
        case ShiftRotateOp::kRcl:
          a.bt(scratch_dst, msb_bit);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::r10b);
          a.bt(scratch_dst, next_msb_bit);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::dl);
          a.xor_(asmjit::x86::r10b, asmjit::x86::dl);
          break;
        // RCR's OF formula uses the pre-rotation MSB XORed against the INPUT carry (guest CF
        // before this rotation), not another operand bit like every other case above -- see
        // rotate_carry_right in shift.cpp. Just a plain read into dl here, same shape as RCL's
        // case above -- native CF gets (re-)seeded for the actual rotate in the unconditional
        // block right below regardless, so there's no reason to try to make this bt double as
        // that seed (the xor_ that follows would clobber it anyway -- see that block's comment).
        case ShiftRotateOp::kRcr:
          a.bt(scratch_dst, msb_bit);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::r10b);
          a.mov(scratch_rflags, asmjit::x86::qword_ptr(state, rflags_off));
          a.bt(scratch_rflags, 0);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::dl);
          a.xor_(asmjit::x86::r10b, asmjit::x86::dl);
          break;
      }

      // Both RCL and RCR need native CF seeded from guest CF right before the native rotate --
      // the OF computation above always ends in an xor_ to combine two bt/set results, and XOR
      // unconditionally clears CF as an ordinary side effect (real x86 semantics, not a quirk),
      // so CF can never be trusted to already hold the right value coming out of that switch,
      // regardless of which op it was or what either case tried to do with `bt` along the way.
      // Same bt-only idiom ADC/SBB use (see above): sets native CF to the tested bit without
      // disturbing any GPR, and nothing emitted between here and the native op below touches
      // flags again.
      if (shift.op == ShiftRotateOp::kRcl || shift.op == ShiftRotateOp::kRcr) {
        a.mov(scratch_rflags, asmjit::x86::qword_ptr(state, rflags_off));
        a.bt(scratch_rflags, 0);
      }

      const auto count = asmjit::imm(shift.masked_count);
      switch (shift.op) {
        case ShiftRotateOp::kShl: a.shl(working, count); break;
        case ShiftRotateOp::kShr: a.shr(working, count); break;
        case ShiftRotateOp::kSar: a.sar(working, count); break;
        case ShiftRotateOp::kRol: a.rol(working, count); break;
        case ShiftRotateOp::kRor: a.ror(working, count); break;
        case ShiftRotateOp::kRcl: a.rcl(working, count); break;
        case ShiftRotateOp::kRcr: a.rcr(working, count); break;
      }

      // Same zero-extension-for-free trick as the ALU path: storing the full 64-bit scratch_dst
      // after a 32-bit-width op reproduces real hardware's implicit upper-32-bit clear.
      a.mov(asmjit::x86::qword_ptr(state, dst_off), scratch_dst);

      const std::uint64_t dead = dead_flags_masks[i] & kAluStatusFlagsMask;
      const std::uint64_t live = shift.writable_flags_mask & ~dead;
      // CF/PF/ZF/SF are architecturally well-defined for every masked count this compiler ever
      // emits (masked count is always in [1, width*8-1], so shift_rm/rotate_left/rotate_right's
      // "count < bits" branch is the only one that can ever apply) and match native hardware
      // exactly -- safe to trust from the real pushfq. Same reasoning covers RCL/RCR's CF (which is
      // all `hw_trusted` ever picks up for those two, since writable_flags_mask excludes PF/ZF/SF
      // for them already) -- rotate_carry_left/right's own carry-out is architecturally well-defined
      // and matches a real native rcl/rcr bit for bit. AF is deliberately excluded even though
      // it's part of writable_flags_mask for SHL/SHR/SAR: seven always writes it false, but real
      // hardware leaves it as whatever it already was, so it's handled the same way as OF -- never
      // read off native EFLAGS, and simply left as 0 by omission (see below).
      const std::uint64_t hw_trusted = live & (seven::kFlagCF | seven::kFlagPF | seven::kFlagZF | seven::kFlagSF);
      const bool of_live = shift.writes_of && (live & seven::kFlagOF) != 0;

      if (hw_trusted != 0) {
        a.pushfq();
        a.pop(scratch_flags);
        a.and_(scratch_flags, asmjit::imm(hw_trusted));
      }
      // Guarded on `live`, not on the two sources above, the way the ALU path is: a live flag this
      // instruction writes but neither source produces -- AF, which seven always writes false -- is
      // cleared by the mask below and by nothing else, so skipping the merge would leave it alone.
      if (live != 0) {
        a.mov(scratch_rflags, asmjit::x86::qword_ptr(state, rflags_off));
        a.and_(scratch_rflags, asmjit::imm(~live));
        if (hw_trusted != 0) a.or_(scratch_rflags, scratch_flags);
        if (of_live) {
          a.and_(scratch_of, asmjit::imm(1));
          a.shl(scratch_of, asmjit::imm(11));  // kFlagOF's bit position, same as real EFLAGS.
          a.or_(scratch_rflags, scratch_of);
        }
        a.mov(asmjit::x86::qword_ptr(state, rflags_off), scratch_rflags);
      }

      ++compiled;
      if (touched_memory) emit_stop_if_must_stop(compiled);
      continue;
    }

    DescribedShiftCl shift_cl;
    if (describe_shift_cl(*instrs[i], shift_cl)) {
      const auto dst_off = gpr_off + static_cast<int32_t>(shift_cl.dst_index) * 8;
      const auto working = (shift_cl.width == 8) ? scratch_dst : scratch_dst.r32();

      // Load the pre-shift value first, same reason as the compile-time-count path above: the
      // native shift/rotate destroys it in place, and OF (plus RCL/RCR's carry-seed read) needs
      // the ORIGINAL bits.
      if (shift_cl.width == 8) {
        a.mov(scratch_dst, asmjit::x86::qword_ptr(state, dst_off));
      } else {
        a.mov(scratch_dst.r32(), asmjit::x86::dword_ptr(state, dst_off));
      }

      // Guest CL is the low byte of guest RCX -- load it straight into native cl, UNMASKED. It
      // stays unmasked all the way to the native op below: real hardware masks a cl-sourced shift
      // count by the exact same rule as shift_count_mask (0x1F for 32-bit operands, 0x3F for
      // 64-bit), so there's no need to pre-mask it ourselves for the native op to be correct --
      // only the runtime zero-check just below needs a masked copy, computed separately into
      // scratch_flags so cl itself is never touched.
      a.mov(asmjit::x86::cl, asmjit::x86::byte_ptr(state, gpr_off + 8));
      a.movzx(scratch_flags.r32(), asmjit::x86::cl);
      a.and_(scratch_flags.r32(), asmjit::imm(shift_cl.width == 8 ? 0x3Fu : 0x1Fu));

      // masked count == 0: same "value and flags both unaffected, but the destination write-back
      // still architecturally happens" rule as describe_shift's declined-at-compile-time case --
      // except CL's count isn't known until now, so this has to be a real runtime branch instead
      // of simply not compiling the instruction at all.
      const auto skip_flags = a.new_label();
      a.test(scratch_flags.r32(), scratch_flags.r32());
      a.jz(skip_flags);

      const auto msb_bit = asmjit::imm(shift_cl.width * 8 - 1);
      const auto next_msb_bit = asmjit::imm(shift_cl.width * 8 - 2);

      // OF pre-bits, same formulas as the compile-time-count path -- but ROL/ROR write OF
      // UNCONDITIONALLY here whenever masked != 0 (we're already inside that branch), unlike the
      // masked-count-== 1-only gate the imm8/by-1 path uses for them; see rotate_left/rotate_right's
      // count_is_cl parameter in shift.cpp for the exact rule this reproduces.
      switch (shift_cl.op) {
        case ShiftRotateOp::kShl:
        case ShiftRotateOp::kRol:
          a.bt(scratch_dst, msb_bit);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::r10b);
          a.bt(scratch_dst, next_msb_bit);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::dl);
          a.xor_(asmjit::x86::r10b, asmjit::x86::dl);
          break;
        case ShiftRotateOp::kShr:
          a.bt(scratch_dst, msb_bit);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::r10b);
          break;
        case ShiftRotateOp::kSar:
          a.xor_(scratch_of, scratch_of);
          break;
        case ShiftRotateOp::kRor:
          a.bt(scratch_dst, asmjit::imm(0));
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::r10b);
          a.bt(scratch_dst, msb_bit);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::dl);
          a.xor_(asmjit::x86::r10b, asmjit::x86::dl);
          break;
        case ShiftRotateOp::kRcl:
          a.bt(scratch_dst, msb_bit);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::r10b);
          a.bt(scratch_dst, next_msb_bit);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::dl);
          a.xor_(asmjit::x86::r10b, asmjit::x86::dl);
          break;
        // RCR's OF formula uses the pre-rotation MSB XORed against the INPUT carry (guest CF) --
        // just a plain read into dl here, same shape as kRcl's case above. Native CF gets
        // (re-)seeded for the actual rotate in the unconditional block right below regardless of
        // which op this is (the xor_ that follows would clobber a seed attempted here anyway --
        // see that block's comment).
        case ShiftRotateOp::kRcr:
          a.bt(scratch_dst, msb_bit);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::r10b);
          a.mov(scratch_rflags, asmjit::x86::qword_ptr(state, rflags_off));
          a.bt(scratch_rflags, 0);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::dl);
          a.xor_(asmjit::x86::r10b, asmjit::x86::dl);
          break;
      }

      // Both RCL and RCR need native CF seeded from guest CF right before the native rotate -- the
      // OF computation above always ends in an xor_ to combine two bt/set results, and XOR
      // unconditionally clears CF as an ordinary side effect, so CF can never be trusted to
      // already hold the right value coming out of that switch.
      if (shift_cl.op == ShiftRotateOp::kRcl || shift_cl.op == ShiftRotateOp::kRcr) {
        a.mov(scratch_rflags, asmjit::x86::qword_ptr(state, rflags_off));
        a.bt(scratch_rflags, 0);
      }

      switch (shift_cl.op) {
        case ShiftRotateOp::kShl: a.shl(working, asmjit::x86::cl); break;
        case ShiftRotateOp::kShr: a.shr(working, asmjit::x86::cl); break;
        case ShiftRotateOp::kSar: a.sar(working, asmjit::x86::cl); break;
        case ShiftRotateOp::kRol: a.rol(working, asmjit::x86::cl); break;
        case ShiftRotateOp::kRor: a.ror(working, asmjit::x86::cl); break;
        case ShiftRotateOp::kRcl: a.rcl(working, asmjit::x86::cl); break;
        case ShiftRotateOp::kRcr: a.rcr(working, asmjit::x86::cl); break;
      }

      // Per-op writable-flags/OF-write rule, matching describe_shift's compile-time-path table
      // exactly except for ROL/ROR's writes_of, which is unconditionally true here (masked != 0 is
      // already guaranteed by the branch above).
      std::uint64_t writable_flags_mask = 0;
      bool writes_of = false;
      switch (shift_cl.op) {
        case ShiftRotateOp::kShl:
        case ShiftRotateOp::kShr:
        case ShiftRotateOp::kSar:
          writable_flags_mask = kAluStatusFlagsMask;
          writes_of = true;
          break;
        case ShiftRotateOp::kRol:
        case ShiftRotateOp::kRor:
        case ShiftRotateOp::kRcl:
        case ShiftRotateOp::kRcr:
          writable_flags_mask = seven::kFlagCF | seven::kFlagOF;
          writes_of = true;
          break;
      }

      const std::uint64_t dead = dead_flags_masks[i] & kAluStatusFlagsMask;
      const std::uint64_t live = writable_flags_mask & ~dead;
      const std::uint64_t hw_trusted = live & (seven::kFlagCF | seven::kFlagPF | seven::kFlagZF | seven::kFlagSF);
      const bool of_live = writes_of && (live & seven::kFlagOF) != 0;

      if (hw_trusted != 0) {
        a.pushfq();
        a.pop(scratch_flags);
        a.and_(scratch_flags, asmjit::imm(hw_trusted));
      }
      // Guarded on `live`, not on the two sources above, the way the ALU path is: a live flag this
      // instruction writes but neither source produces -- AF, which seven always writes false -- is
      // cleared by the mask below and by nothing else, so skipping the merge would leave it alone.
      if (live != 0) {
        a.mov(scratch_rflags, asmjit::x86::qword_ptr(state, rflags_off));
        a.and_(scratch_rflags, asmjit::imm(~live));
        if (hw_trusted != 0) a.or_(scratch_rflags, scratch_flags);
        if (of_live) {
          a.and_(scratch_of, asmjit::imm(1));
          a.shl(scratch_of, asmjit::imm(11));  // kFlagOF's bit position, same as real EFLAGS.
          a.or_(scratch_rflags, scratch_of);
        }
        a.mov(asmjit::x86::qword_ptr(state, rflags_off), scratch_rflags);
      }

      a.bind(skip_flags);
      // Write-back happens on both paths -- covers the masked-to-zero case's own
      // architecturally-required write-back (shift_rm's comment) as well as the ordinary case, and
      // the same zero-extension-for-free trick applies (storing the full 64-bit scratch_dst after
      // a 32-bit-width op reproduces real hardware's implicit upper-32-bit clear).
      a.mov(asmjit::x86::qword_ptr(state, dst_off), scratch_dst);

      ++compiled;
      if (touched_memory) emit_stop_if_must_stop(compiled);
      continue;
    }

    DescribedPushPop push_pop;
    if (describe_push_pop(*instrs[i], push_pop)) {
      if (push_pop.kind == PushPopKind::kPop || push_pop.kind == PushPopKind::kPopMem) {
        // Matches pop_width's exact ordering: read at the CURRENT rsp first -- a fault here leaves
        // rsp untouched, exactly like Executor's pop_width returning early before ever touching
        // gpr[4]. The destination write happens strictly AFTER rsp has already been advanced, same
        // order as pop_operand_width's own read-then-advance-then-write_operand sequence -- this
        // matters both for `pop rsp` (aliasing, see below) and for a memory destination that
        // itself addresses through rsp (e.g. `pop [rsp+8]`): load_address for the destination
        // below runs after rsp is already advanced in state, so it sees the same post-pop rsp
        // write_operand_checked would.
        a.mov(mem_addr, asmjit::x86::qword_ptr(state, rsp_off));
        emit_mem_call(reinterpret_cast<void*>(&seven_jit_mem_read), 8, i);
        a.add(mem_addr, asmjit::imm(8));
        if (push_pop.kind == PushPopKind::kPop) {
          a.mov(asmjit::x86::qword_ptr(state, rsp_off), mem_addr);
          // The popped VALUE ends up as the new rsp for `pop rsp` specifically, overwriting the
          // just-advanced one, because the interpreter's destination write runs last and
          // unconditionally. Writing dst_off after rsp_off here reproduces that aliasing for free
          // rather than needing a special case for reg_index == 4.
          a.mov(scratch_dst, asmjit::x86::qword_ptr(asmjit::x86::rsp, kScratchSlotOffset));
          const auto dst_off = gpr_off + static_cast<int32_t>(push_pop.reg_index) * 8;
          a.mov(asmjit::x86::qword_ptr(state, dst_off), scratch_dst);
        } else {
          // Two orderings have to hold at once here. The destination addresses through the
          // ALREADY-advanced rsp (`pop [rsp+8]` means 8 above the new one), so rsp has to be
          // committed before load_address reads it back out of state. But pop_operand_width puts
          // rsp back when the destination store faults, so it must be the OLD value again by the
          // time the store runs. Stash the advanced one, commit it for the address computation,
          // wind it back for the store, and commit it again only once the store has succeeded.
          a.mov(asmjit::x86::qword_ptr(asmjit::x86::rsp, kTargetSlotOffset), mem_addr);
          a.mov(asmjit::x86::qword_ptr(state, rsp_off), mem_addr);
          // The popped value is still sitting in the scratch slot from the read call above --
          // emit_mem_call's write path reads from that exact same slot, so it round-trips straight
          // to the memory destination with no intermediate register move.
          load_address(push_pop.mem);
          a.mov(call_target, asmjit::x86::qword_ptr(asmjit::x86::rsp, kTargetSlotOffset));
          a.sub(call_target, asmjit::imm(8));
          a.mov(asmjit::x86::qword_ptr(state, rsp_off), call_target);
          emit_mem_call(reinterpret_cast<void*>(&seven_jit_mem_write), 8, i);
          a.mov(scratch_dst, asmjit::x86::qword_ptr(asmjit::x86::rsp, kTargetSlotOffset));
          a.mov(asmjit::x86::qword_ptr(state, rsp_off), scratch_dst);
        }
      } else if (push_pop.kind == PushPopKind::kPushMem) {
        // Matches push_operand_width's ordering (reads the source operand first, then calls
        // push_width) the same way the register/immediate cases below do -- a source operand that
        // itself addresses through rsp (e.g. `push [rsp+8]`) resolves against the OLD rsp, since
        // load_address runs here before rsp is ever touched.
        load_address(push_pop.mem);
        emit_mem_call(reinterpret_cast<void*>(&seven_jit_mem_read), 8, i);
        a.mov(mem_addr, asmjit::x86::qword_ptr(state, rsp_off));
        a.sub(mem_addr, asmjit::imm(8));
        // The value read above is still sitting in the scratch slot -- the write call below reads
        // from that exact same slot, so it round-trips with no intermediate register move.
        emit_mem_call(reinterpret_cast<void*>(&seven_jit_mem_write), 8, i);
        a.mov(asmjit::x86::qword_ptr(state, rsp_off), mem_addr);
      } else {
        // Load the value to push BEFORE touching rsp -- matches push_operand_width's own ordering
        // (reads the source operand first, then calls push_width), which matters for `push rsp`
        // specifically: the OLD rsp is what gets pushed, not the post-decrement one, because the
        // interpreter reads gpr[4] before push_width ever decrements it.
        if (push_pop.kind == PushPopKind::kPushReg) {
          const auto src_off = gpr_off + static_cast<int32_t>(push_pop.reg_index) * 8;
          a.mov(scratch_dst, asmjit::x86::qword_ptr(state, src_off));
        } else {
          a.mov(scratch_dst, asmjit::imm(push_pop.imm));
        }
        // Matches push_width's ordering: rsp only moves once the slot is actually written, so an
        // aborted push leaves it exactly where it was -- same as CALL above.
        a.mov(mem_addr, asmjit::x86::qword_ptr(state, rsp_off));
        a.sub(mem_addr, asmjit::imm(8));
        a.mov(asmjit::x86::qword_ptr(asmjit::x86::rsp, kScratchSlotOffset), scratch_dst);
        emit_mem_call(reinterpret_cast<void*>(&seven_jit_mem_write), 8, i);
        a.mov(asmjit::x86::qword_ptr(state, rsp_off), mem_addr);
      }
      ++compiled;
      if (touched_memory) emit_stop_if_must_stop(compiled);
      continue;
    }

    DescribedBranch branch;
    if (classify_branch(*instrs[i], branch)) {
      switch (branch.kind) {
        case BranchKind::kJmp: {
          a.mov(scratch_dst, asmjit::imm(branch.target));
          a.mov(asmjit::x86::qword_ptr(state, rip_off), scratch_dst);
          break;
        }
        case BranchKind::kJcc: {
          // Same "hardware is the reference" trick this compiler already leans on for ALU flag
          // WRITES, applied here to a branch DECISION instead: restore guest rflags into native
          // EFLAGS and let the real hardware Jcc evaluate the SAME condition the interpreter's
          // handle_code_Jxx_* functions test directly against ctx.state.rflags. Popping guest
          // rflags into native EFLAGS means every bit of it is guest-controlled for the duration,
          // so only the bits the condition actually reads get popped: CF/PF/AF/ZF/SF/OF, plus the
          // reserved bit 1 that is architecturally always set. Everything else is masked off.
          //
          // This used to push guest rflags bit-for-bit, on the argument that TF cannot be set while
          // compiled code runs because JitExecutor checks jit_bypass_eligible() first. That check is
          // made once at block ENTRY and never re-evaluated, and POPFQ turned out to be eligible for
          // the callout bridge -- so `popfq` inlined mid-block could set guest TF, and this popfq
          // then loaded it into the REAL host EFLAGS, raising #DB inside generated code that has no
          // unwind information registered. Three guest instructions killed the host process. POPFQ
          // is no longer callout-eligible (it is in can_fault now), but an invariant this codegen
          // cannot check for itself is the wrong thing to depend on, so the mask stands on its own.
          // DF is masked out for the reason the cld below was added: left set it reverses every
          // rep movs/stos the host runs afterward, CRT internals included. The cld stays as belt and
          // braces now that the mask already clears it.
          constexpr std::uint32_t kBranchReadableFlags =
              0x001u /*CF*/ | 0x002u /*reserved, always 1*/ | 0x004u /*PF*/ | 0x010u /*AF*/ |
              0x040u /*ZF*/ | 0x080u /*SF*/ | 0x800u /*OF*/;
          a.mov(scratch_rflags, asmjit::x86::qword_ptr(state, rflags_off));
          a.and_(scratch_rflags, asmjit::imm(kBranchReadableFlags));
          a.push(scratch_rflags);
          a.popfq();
          a.cld();
          const auto taken = a.new_label();
          const auto done = a.new_label();
          a.j(branch.cond, taken);
          a.mov(scratch_dst, asmjit::imm(branch.fallthrough));
          a.mov(asmjit::x86::qword_ptr(state, rip_off), scratch_dst);
          a.jmp(done);
          a.bind(taken);
          a.mov(scratch_dst, asmjit::imm(branch.target));
          a.mov(asmjit::x86::qword_ptr(state, rip_off), scratch_dst);
          a.bind(done);
          break;
        }
        case BranchKind::kCall: {
          // Matches push_width's exact ordering (control_flow_internal.hpp): rsp only moves once
          // the slot is actually written, so a failed push leaves it where it was. mem_addr is
          // non-volatile across the trampoline call, so it still holds the slot afterward.
          a.mov(mem_addr, asmjit::x86::qword_ptr(state, rsp_off));
          a.sub(mem_addr, asmjit::imm(8));
          a.mov(scratch_dst, asmjit::imm(branch.fallthrough));
          a.mov(asmjit::x86::qword_ptr(asmjit::x86::rsp, kScratchSlotOffset), scratch_dst);
          emit_mem_call(reinterpret_cast<void*>(&seven_jit_mem_write), 8, i);
          a.mov(asmjit::x86::qword_ptr(state, rsp_off), mem_addr);
          a.mov(scratch_dst, asmjit::imm(branch.target));
          a.mov(asmjit::x86::qword_ptr(state, rip_off), scratch_dst);
          break;
        }
        case BranchKind::kRet: {
          // Matches pop_width's exact ordering: the read happens against the CURRENT rsp, and rsp
          // only advances after that read succeeds -- a failed pop leaves rsp untouched on the
          // fault path below, exactly like the interpreter's pop_width returning early before
          // ever touching gpr[4].
          a.mov(mem_addr, asmjit::x86::qword_ptr(state, rsp_off));
          emit_mem_call(reinterpret_cast<void*>(&seven_jit_mem_read), 8, i);
          a.mov(scratch_dst, asmjit::x86::qword_ptr(asmjit::x86::rsp, kScratchSlotOffset));
          // ret_width restores the entry rsp before faulting, which here just means checking
          // before either commit below rather than undoing them after.
          emit_canonical_target_check(i);
          a.mov(asmjit::x86::qword_ptr(state, rip_off), scratch_dst);
          a.add(mem_addr, asmjit::imm(8 + branch.ret_imm16));
          a.mov(asmjit::x86::qword_ptr(state, rsp_off), mem_addr);
          break;
        }
        case BranchKind::kJmpIndirect: {
          // Resolve the target, then just write it -- no push, nothing else to order around.
          if (branch.target_is_memory) {
            load_address(branch.target_mem);
            emit_mem_call(reinterpret_cast<void*>(&seven_jit_mem_read), 8, i);
            a.mov(scratch_dst, asmjit::x86::qword_ptr(asmjit::x86::rsp, kScratchSlotOffset));
          } else {
            const auto reg_off = gpr_off + static_cast<int32_t>(branch.target_reg_index) * 8;
            a.mov(scratch_dst, asmjit::x86::qword_ptr(state, reg_off));
          }
          emit_canonical_target_check(i);
          a.mov(asmjit::x86::qword_ptr(state, rip_off), scratch_dst);
          break;
        }
        case BranchKind::kCallIndirect: {
          // Matches call_rm_width's exact ordering (control_flow_internal.hpp): the target is
          // read FIRST -- if that faults (a memory-operand target), the stack is never touched at
          // all, matching read_near_target_width failing before push_width ever runs. Only once
          // the target is resolved does rsp get decremented and the return address pushed, same
          // ordering and same fault semantics as the direct-CALL case above.
          if (branch.target_is_memory) {
            load_address(branch.target_mem);
            emit_mem_call(reinterpret_cast<void*>(&seven_jit_mem_read), 8, i);
            a.mov(scratch_dst, asmjit::x86::qword_ptr(asmjit::x86::rsp, kScratchSlotOffset));
          } else {
            const auto reg_off = gpr_off + static_cast<int32_t>(branch.target_reg_index) * 8;
            a.mov(scratch_dst, asmjit::x86::qword_ptr(state, reg_off));
          }
          // Ahead of the push, matching call_rm_width and the SDM's order: a call to a
          // non-canonical target faults with the return address still unwritten.
          emit_canonical_target_check(i);
          // Stash the resolved target across the push's own call -- can't just reload it from
          // source afterward, since the target operand might itself read through rsp (`call
          // qword ptr [rsp]`), which the push is about to change.
          a.mov(asmjit::x86::qword_ptr(asmjit::x86::rsp, kTargetSlotOffset), scratch_dst);

          a.mov(mem_addr, asmjit::x86::qword_ptr(state, rsp_off));
          a.sub(mem_addr, asmjit::imm(8));
          a.mov(scratch_dst, asmjit::imm(branch.fallthrough));
          a.mov(asmjit::x86::qword_ptr(asmjit::x86::rsp, kScratchSlotOffset), scratch_dst);
          emit_mem_call(reinterpret_cast<void*>(&seven_jit_mem_write), 8, i);
          a.mov(asmjit::x86::qword_ptr(state, rsp_off), mem_addr);

          a.mov(scratch_dst, asmjit::x86::qword_ptr(asmjit::x86::rsp, kTargetSlotOffset));
          a.mov(asmjit::x86::qword_ptr(state, rip_off), scratch_dst);
          break;
        }
        case BranchKind::kLoopFamily: {
          // Matches loop.cpp's decrement_counter/loop_common/jcxz_common exactly: LOOP/LOOPE/LOOPNE
          // decrement the counter FIRST (write-back happens regardless of whether the branch ends
          // up taken), then check for zero; only LOOPE/LOOPNE additionally check guest rflags' ZF
          // -- a value some EARLIER instruction set, unrelated to this decrement's own result, so
          // it's read from state->rflags rather than trusted from native flags. JECXZ/JRCXZ never
          // decrement at all, and branch on the OPPOSITE polarity (taken when already zero).
          const auto taken = a.new_label();
          const auto not_taken = a.new_label();
          const auto done = a.new_label();
          const auto counter_off = gpr_off + static_cast<int32_t>(branch.counter_reg_index) * 8;
          const bool is_64 = branch.counter_width == 8;

          if (branch.loop_kind == LoopFamilyKind::kJecxz) {
            if (is_64) {
              a.mov(scratch_dst, asmjit::x86::qword_ptr(state, counter_off));
              a.test(scratch_dst, scratch_dst);
            } else {
              a.mov(scratch_dst.r32(), asmjit::x86::dword_ptr(state, counter_off));
              a.test(scratch_dst.r32(), scratch_dst.r32());
            }
            a.j(asmjit::x86::CondCode::kZ, taken);
            a.jmp(not_taken);
          } else {
            // A native 32-bit dec zero-extends into the full 64-bit register on write, same as
            // every other 32-bit destination write this compiler already relies on -- storing the
            // full 64-bit scratch_dst back either way reproduces write_register's own masking for
            // free, no separate AND needed.
            if (is_64) {
              a.mov(scratch_dst, asmjit::x86::qword_ptr(state, counter_off));
              a.dec(scratch_dst);
              a.mov(asmjit::x86::qword_ptr(state, counter_off), scratch_dst);
            } else {
              a.mov(scratch_dst.r32(), asmjit::x86::dword_ptr(state, counter_off));
              a.dec(scratch_dst.r32());
              a.mov(asmjit::x86::qword_ptr(state, counter_off), scratch_dst);
            }
            a.j(asmjit::x86::CondCode::kZ, not_taken);
            if (branch.loop_kind != LoopFamilyKind::kLoop) {
              a.test(asmjit::x86::qword_ptr(state, rflags_off), asmjit::imm(seven::kFlagZF));
              const bool want_zf = branch.loop_kind == LoopFamilyKind::kLoope;
              a.j(want_zf ? asmjit::x86::CondCode::kZ : asmjit::x86::CondCode::kNZ, not_taken);
            }
            a.jmp(taken);
          }

          a.bind(taken);
          a.mov(scratch_dst, asmjit::imm(branch.target));
          a.mov(asmjit::x86::qword_ptr(state, rip_off), scratch_dst);
          a.jmp(done);
          a.bind(not_taken);
          a.mov(scratch_dst, asmjit::imm(branch.fallthrough));
          a.mov(asmjit::x86::qword_ptr(state, rip_off), scratch_dst);
          a.bind(done);
          break;
        }
      }

      // A branch is always the last instruction this compile() call emits -- this compiler has no
      // notion of stitching what comes after it (the fallthrough, the taken target, the return
      // address) into the SAME native function; see classify_branch's doc comment. state->rip is
      // already correct at this point (set above on every path that reaches here), so the trailer
      // below just needs to report full completion and fall into the ordinary epilogue -- no
      // rip recomputation from instruction lengths, unlike a pure straight-line block.
      ++compiled;
      ends_in_branch = true;
      break;
    }

    if (classify_callout(*instrs[i])) {
      callout_instrs.push_back(*instrs[i]);
      const auto instr_ip = instrs[i]->ip();
      const auto next_rip = instr_ip + instrs[i]->length();
      emit_callout_call(&callout_instrs.back(), instr_ip, next_rip, i);
      ++compiled;
      if (touched_memory) emit_stop_if_must_stop(compiled);
      continue;
    }

    break;
  }

  if (compiled == 0) return std::nullopt;

  a.mov(asmjit::x86::rax, asmjit::imm(compiled));
  a.bind(epilogue);
  cleanup_and_return();

  if (emit_failures.failed()) return std::nullopt;

  CompiledBlock::EntryFn fn = nullptr;
  const asmjit::Error err = impl_->rt->add(&fn, &code);
  if (err != asmjit::kErrorOk || fn == nullptr) return std::nullopt;

  ++impl_->blocks_emitted;
  auto keepalive = std::make_shared<RuntimeKeepalive>();
  keepalive->rt = impl_->rt;
  keepalive->callout_instrs = std::move(callout_instrs);
  return CompiledBlock(fn, compiled, ends_in_branch, std::shared_ptr<void>(std::move(keepalive)));
}

}  // namespace seven_jit
