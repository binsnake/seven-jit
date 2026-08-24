#include "seven_jit/block_compiler.hpp"

#include <cstddef>

#include <asmjit/x86.h>

#include "seven/memory.hpp"

namespace seven_jit {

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

// A base-register-plus-disp32 guest memory operand -- the only addressing form this compiler
// supports. base_index indexes state->gpr[], the same way a register operand's index does.
struct MemOperand {
  unsigned base_index = 0;
  std::int32_t disp = 0;
};

// SIB (index*scale), RIP-relative, and absolute (no-base) addressing are all out of scope --
// declining them here just means "stop compiling here," the same as any other unsupported form.
bool resolve_memory_operand(const iced_x86::Instruction& instr, MemOperand& out) {
  if (instr.is_ip_rel_memory_operand()) return false;
  if (instr.memory_index() != Register::NONE) return false;
  unsigned base_index = 0;
  if (!gpr64_index(instr.memory_base(), base_index)) return false;
  out.base_index = base_index;
  out.disp = static_cast<std::int32_t>(instr.memory_displacement32());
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

// Shift-by-CL is deliberately out of scope: the masked count isn't known until runtime, which
// would need a branch (skip the flag write entirely when it masks to 0) that nothing else in this
// compiler emits yet, and ROL/ROR's OF-write rule for CL-form differs from the immediate-form rule
// below (see the note above classify_shift). Shift-by-1 and shift-by-imm8 only, register operand
// only -- memory forms of shift/rotate are a separate extension, not added here.
enum class ShiftRotateOp { kShl, kShr, kSar, kRol, kRor };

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
  // call set_flag for those four at all). Getting this wrong in either direction is a real
  // correctness bug, not a style choice: excluding a flag this instruction DOES write would leave
  // a stale value in place; including one it DOESN'T write would stomp a value some other
  // instruction (or the caller) still needs.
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
  }
  return true;
}

// Thin trampolines around seven::Memory::read/write, called from compiled code. Their entire
// purpose is presenting a plain 4-argument C-style ABI (memory, address, buffer, size) that raw
// asmjit codegen can call directly -- Memory::read/write are non-static member functions with a
// defaulted 5th (MemoryAccessKind) parameter, neither of which is something compiled code can call
// through cleanly. Resolving that default here (data_read/data_write, matching what an ALU
// operand's memory access always means) happens once, at C++ compile time.
bool seven_jit_mem_read(seven::Memory* memory, std::uint64_t address, void* dst, std::size_t size) {
  return memory->read(address, dst, size);
}

bool seven_jit_mem_write(seven::Memory* memory, std::uint64_t address, const void* src, std::size_t size) {
  return memory->write(address, src, size);
}

}  // namespace

struct BlockCompiler::Impl {
  std::shared_ptr<asmjit::JitRuntime> rt = std::make_shared<asmjit::JitRuntime>();
};

BlockCompiler::BlockCompiler() : impl_(std::make_unique<Impl>()) {}
BlockCompiler::~BlockCompiler() = default;

std::optional<CompiledBlock> BlockCompiler::compile(std::span<const iced_x86::Instruction* const> instrs,
                                                      std::span<const std::uint64_t> dead_flags_masks) {
  if (instrs.empty() || instrs.size() != dead_flags_masks.size()) return std::nullopt;

  asmjit::CodeHolder code;
  code.init(impl_->rt->environment());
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
  // scratch slot for marshalling a memory operand's value across a read/write call. 4 pushes (32
  // bytes) + sub rsp,40 keeps rsp 16-aligned at every `call` site (entry rsp is 8 mod 16, per the
  // standard convention of a `call` having just pushed an 8-byte return address).
  constexpr std::int32_t kScratchSlotOffset = 32;
  constexpr std::int32_t kFrameSize = 40;

  a.push(asmjit::x86::rbx);
  a.push(asmjit::x86::rsi);
  a.push(asmjit::x86::rdi);
  a.push(asmjit::x86::r12);
  a.sub(asmjit::x86::rsp, asmjit::imm(kFrameSize));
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

  // Computes mem_addr = state->gpr[base_index] + disp.
  const auto load_address = [&](const MemOperand& mem) {
    a.mov(mem_addr, asmjit::x86::qword_ptr(state, gpr_off + static_cast<int32_t>(mem.base_index) * 8));
    if (mem.disp != 0) a.add(mem_addr, asmjit::imm(mem.disp));
  };

  // Calls seven_jit_mem_read/write(memory_reg, mem_addr, &scratch_slot, width). On failure (AL==0),
  // records `fault_index` and mem_addr as this call's return value / *fault_address_out and jumps
  // straight to the shared epilogue -- every earlier instruction's effects (including this one's
  // own flag write, if the fault is on a destination write-back) are already committed by that
  // point, matching how seven_core's own handlers set flags before attempting the write-back (see
  // add.cpp's handle_code_ADD_RM8_R8 -- set_add_flags runs before write_operand's fault check).
  const auto emit_mem_call = [&](void* trampoline, int width, std::size_t fault_index) {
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
  };

  std::size_t compiled = 0;
  for (std::size_t i = 0; i < instrs.size(); ++i) {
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
      }

      const auto count = asmjit::imm(shift.masked_count);
      switch (shift.op) {
        case ShiftRotateOp::kShl: a.shl(working, count); break;
        case ShiftRotateOp::kShr: a.shr(working, count); break;
        case ShiftRotateOp::kSar: a.sar(working, count); break;
        case ShiftRotateOp::kRol: a.rol(working, count); break;
        case ShiftRotateOp::kRor: a.ror(working, count); break;
      }

      // Same zero-extension-for-free trick as the ALU path: storing the full 64-bit scratch_dst
      // after a 32-bit-width op reproduces real hardware's implicit upper-32-bit clear.
      a.mov(asmjit::x86::qword_ptr(state, dst_off), scratch_dst);

      const std::uint64_t dead = dead_flags_masks[i] & kAluStatusFlagsMask;
      const std::uint64_t live = shift.writable_flags_mask & ~dead;
      // CF/PF/ZF/SF are architecturally well-defined for every masked count this compiler ever
      // emits (masked count is always in [1, width*8-1], so shift_rm/rotate_left/rotate_right's
      // "count < bits" branch is the only one that can ever apply) and match native hardware
      // exactly -- safe to trust from the real pushfq. AF is deliberately excluded even though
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
      if (hw_trusted != 0 || of_live) {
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
      continue;
    }

    break;
  }

  if (compiled == 0) return std::nullopt;

  a.mov(asmjit::x86::rax, asmjit::imm(compiled));
  a.bind(epilogue);
  cleanup_and_return();

  CompiledBlock::EntryFn fn = nullptr;
  const asmjit::Error err = impl_->rt->add(&fn, &code);
  if (err != asmjit::kErrorOk || fn == nullptr) return std::nullopt;

  return CompiledBlock(fn, compiled, std::shared_ptr<void>(impl_->rt));
}

}  // namespace seven_jit
