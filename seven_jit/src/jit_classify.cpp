#include "jit_classify.hpp"

#include <algorithm>

#include <iced_x86/flow_control.hpp>
#include <iced_x86/instruction_info.hpp>

#include "seven/executor.hpp"
#include "seven/flag_liveness.hpp"
#include "seven/handler_helpers.hpp"

namespace seven_jit::detail {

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

}  // namespace seven_jit::detail
