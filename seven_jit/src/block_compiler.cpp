#include "seven_jit/block_compiler.hpp"

#include <cstddef>

#include <asmjit/x86.h>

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

// kAdc/kSbb read the guest's carry flag as an input in addition to writing one -- see the carry-in
// seeding in the compile loop below, which only fires for these two ops.
enum class AluOp { kAdd, kSub, kAnd, kOr, kXor, kCmp, kAdc, kSbb };
enum class SrcKind { kRegister, kImmediate8, kImmediate32 };

struct FormInfo {
  AluOp op = AluOp::kAdd;
  int width = 0;
  // Only meaningful when src_kind == kRegister: true means iced operand 0 is the destination and
  // operand 1 is the source (the RM32_R32/RM64_R64 encodings); false means operand 0 is the
  // destination register and operand 1 is the source RM operand for the R32_RM32/R64_RM64
  // encodings. Either way both operands are plain registers here (memory RM forms are rejected
  // below). Immediate forms are unambiguous -- operand 0 is always the destination register.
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
  unsigned dst_index = 0;
  bool src_is_register = false;
  unsigned src_reg_index = 0;
  // Already sign-extended to 64 bits regardless of the encoded immediate size (8 or 32 bits) --
  // matches seven_core's own handlers (e.g. handle_code_ADD_RM64_IMM8), which read the raw
  // immediate and sign-extend by hand rather than trusting iced's per-op-kind accessor. For a
  // 32-bit destination the extra high bits are simply unused by the emitted 32-bit ALU op.
  std::int64_t src_imm = 0;
};

// Attempts to describe one instruction as a supported ALU op: register-to-register or
// register-to-immediate, 32- or 64-bit GPR destination. Returns false for anything with a memory
// operand or any operand outside the supported set -- callers treat that as "stop compiling
// here", not an error.
bool describe(const iced_x86::Instruction& instr, DescribedInstr& out) {
  FormInfo form;
  if (!classify(instr.code(), form)) return false;
  if (instr.op0_kind() != iced_x86::OpKind::REGISTER) return false;

  int w0 = 0;
  unsigned i0 = 0;
  if (!resolve_gpr(instr.op_register(0), w0, i0)) return false;
  if (w0 != form.width) return false;

  out.op = form.op;
  out.width = form.width;

  if (form.src_kind == SrcKind::kRegister) {
    if (instr.op1_kind() != iced_x86::OpKind::REGISTER) return false;
    int w1 = 0;
    unsigned i1 = 0;
    if (!resolve_gpr(instr.op_register(1), w1, i1)) return false;
    if (w1 != form.width) return false;

    out.src_is_register = true;
    if (form.dst_is_op0) {
      out.dst_index = i0;
      out.src_reg_index = i1;
    } else {
      out.dst_index = i1;
      out.src_reg_index = i0;
    }
    return true;
  }

  out.dst_index = i0;
  out.src_is_register = false;
  out.src_imm = (form.src_kind == SrcKind::kImmediate8)
                    ? static_cast<std::int64_t>(static_cast<std::int8_t>(instr.immediate8()))
                    : static_cast<std::int64_t>(static_cast<std::int32_t>(instr.immediate32()));
  return true;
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

  const auto state = asmjit::x86::rcx;  // Windows x64 ABI: first integer arg.
  const auto scratch_dst = asmjit::x86::rax;
  const auto scratch_src = asmjit::x86::rdx;
  const auto scratch_flags = asmjit::x86::r8;
  const auto scratch_rflags = asmjit::x86::r9;

  const auto gpr_off = static_cast<int32_t>(offsetof(seven::CpuState, gpr));
  const auto rflags_off = static_cast<int32_t>(offsetof(seven::CpuState, rflags));

  std::size_t compiled = 0;
  for (std::size_t i = 0; i < instrs.size(); ++i) {
    DescribedInstr instr;
    if (!describe(*instrs[i], instr)) break;

    const auto dst_off = gpr_off + static_cast<int32_t>(instr.dst_index) * 8;

    if (instr.op == AluOp::kAdc || instr.op == AluOp::kSbb) {
      // ADC/SBB read the carry flag as an input, not just write one -- native EFLAGS.CF is
      // whatever the host last left it as, so it has to be seeded from the guest's CF before the
      // op. `bt` sets CF to the tested bit without touching any GPR, so this doesn't disturb
      // anything the op itself needs. kFlagCF is bit 0 of rflags by construction (see types.hpp),
      // the same bit `bt reg, 0` tests.
      a.mov(scratch_rflags, asmjit::x86::qword_ptr(state, rflags_off));
      a.bt(scratch_rflags, 0);
    }

    if (instr.width == 8) {
      a.mov(scratch_dst, asmjit::x86::qword_ptr(state, dst_off));
      if (instr.src_is_register) {
        const auto src_off = gpr_off + static_cast<int32_t>(instr.src_reg_index) * 8;
        a.mov(scratch_src, asmjit::x86::qword_ptr(state, src_off));
        switch (instr.op) {
          case AluOp::kAdd: a.add(scratch_dst, scratch_src); break;
          case AluOp::kSub: a.sub(scratch_dst, scratch_src); break;
          case AluOp::kAnd: a.and_(scratch_dst, scratch_src); break;
          case AluOp::kOr: a.or_(scratch_dst, scratch_src); break;
          case AluOp::kXor: a.xor_(scratch_dst, scratch_src); break;
          case AluOp::kCmp: a.cmp(scratch_dst, scratch_src); break;
          case AluOp::kAdc: a.adc(scratch_dst, scratch_src); break;
          case AluOp::kSbb: a.sbb(scratch_dst, scratch_src); break;
        }
      } else {
        const auto imm = asmjit::imm(instr.src_imm);
        switch (instr.op) {
          case AluOp::kAdd: a.add(scratch_dst, imm); break;
          case AluOp::kSub: a.sub(scratch_dst, imm); break;
          case AluOp::kAnd: a.and_(scratch_dst, imm); break;
          case AluOp::kOr: a.or_(scratch_dst, imm); break;
          case AluOp::kXor: a.xor_(scratch_dst, imm); break;
          case AluOp::kCmp: a.cmp(scratch_dst, imm); break;
          case AluOp::kAdc: a.adc(scratch_dst, imm); break;
          case AluOp::kSbb: a.sbb(scratch_dst, imm); break;
        }
      }
      if (instr.op != AluOp::kCmp) a.mov(asmjit::x86::qword_ptr(state, dst_off), scratch_dst);
    } else {
      const auto dst32 = scratch_dst.r32();
      a.mov(dst32, asmjit::x86::dword_ptr(state, dst_off));
      if (instr.src_is_register) {
        const auto src_off = gpr_off + static_cast<int32_t>(instr.src_reg_index) * 8;
        const auto src32 = scratch_src.r32();
        a.mov(src32, asmjit::x86::dword_ptr(state, src_off));
        switch (instr.op) {
          case AluOp::kAdd: a.add(dst32, src32); break;
          case AluOp::kSub: a.sub(dst32, src32); break;
          case AluOp::kAnd: a.and_(dst32, src32); break;
          case AluOp::kOr: a.or_(dst32, src32); break;
          case AluOp::kXor: a.xor_(dst32, src32); break;
          case AluOp::kCmp: a.cmp(dst32, src32); break;
          case AluOp::kAdc: a.adc(dst32, src32); break;
          case AluOp::kSbb: a.sbb(dst32, src32); break;
        }
      } else {
        const auto imm = asmjit::imm(instr.src_imm);
        switch (instr.op) {
          case AluOp::kAdd: a.add(dst32, imm); break;
          case AluOp::kSub: a.sub(dst32, imm); break;
          case AluOp::kAnd: a.and_(dst32, imm); break;
          case AluOp::kOr: a.or_(dst32, imm); break;
          case AluOp::kXor: a.xor_(dst32, imm); break;
          case AluOp::kCmp: a.cmp(dst32, imm); break;
          case AluOp::kAdc: a.adc(dst32, imm); break;
          case AluOp::kSbb: a.sbb(dst32, imm); break;
        }
      }
      // A 32-bit destination write zero-extends into the full 64-bit register on real hardware --
      // storing the full 64-bit scratch_dst here after a 32-bit op reproduces that for free.
      if (instr.op != AluOp::kCmp) a.mov(asmjit::x86::qword_ptr(state, dst_off), scratch_dst);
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

    ++compiled;
  }

  if (compiled == 0) return std::nullopt;

  a.ret();

  CompiledBlock::EntryFn fn = nullptr;
  const asmjit::Error err = impl_->rt->add(&fn, &code);
  if (err != asmjit::kErrorOk || fn == nullptr) return std::nullopt;

  return CompiledBlock(fn, compiled, std::shared_ptr<void>(impl_->rt));
}

}  // namespace seven_jit
