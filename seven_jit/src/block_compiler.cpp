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

enum class AluOp { kAdd, kSub, kAnd, kOr, kXor, kCmp };

struct FormInfo {
  AluOp op = AluOp::kAdd;
  int width = 0;
  // true: iced operand 0 is the destination, operand 1 is the source (the RM32_R32/RM64_R64
  // encodings). false: operand 0 is the source... no -- operand 0 is the destination register
  // operand and operand 1 is the source RM operand for the R32_RM32/R64_RM64 encodings. Either
  // way both operands are plain registers here (memory RM forms are rejected below), so this flag
  // only decides which iced operand index maps to guest dst vs src.
  bool dst_is_op0 = true;
};

bool classify(iced_x86::Code code, FormInfo& form) {
  using Code = iced_x86::Code;
  switch (code) {
    case Code::ADD_RM32_R32: form = {AluOp::kAdd, 4, true}; return true;
    case Code::ADD_RM64_R64: form = {AluOp::kAdd, 8, true}; return true;
    case Code::ADD_R32_RM32: form = {AluOp::kAdd, 4, false}; return true;
    case Code::ADD_R64_RM64: form = {AluOp::kAdd, 8, false}; return true;

    case Code::SUB_RM32_R32: form = {AluOp::kSub, 4, true}; return true;
    case Code::SUB_RM64_R64: form = {AluOp::kSub, 8, true}; return true;
    case Code::SUB_R32_RM32: form = {AluOp::kSub, 4, false}; return true;
    case Code::SUB_R64_RM64: form = {AluOp::kSub, 8, false}; return true;

    case Code::AND_RM32_R32: form = {AluOp::kAnd, 4, true}; return true;
    case Code::AND_RM64_R64: form = {AluOp::kAnd, 8, true}; return true;
    case Code::AND_R32_RM32: form = {AluOp::kAnd, 4, false}; return true;
    case Code::AND_R64_RM64: form = {AluOp::kAnd, 8, false}; return true;

    case Code::OR_RM32_R32: form = {AluOp::kOr, 4, true}; return true;
    case Code::OR_RM64_R64: form = {AluOp::kOr, 8, true}; return true;
    case Code::OR_R32_RM32: form = {AluOp::kOr, 4, false}; return true;
    case Code::OR_R64_RM64: form = {AluOp::kOr, 8, false}; return true;

    case Code::XOR_RM32_R32: form = {AluOp::kXor, 4, true}; return true;
    case Code::XOR_RM64_R64: form = {AluOp::kXor, 8, true}; return true;
    case Code::XOR_R32_RM32: form = {AluOp::kXor, 4, false}; return true;
    case Code::XOR_R64_RM64: form = {AluOp::kXor, 8, false}; return true;

    case Code::CMP_RM32_R32: form = {AluOp::kCmp, 4, true}; return true;
    case Code::CMP_RM64_R64: form = {AluOp::kCmp, 8, true}; return true;
    case Code::CMP_R32_RM32: form = {AluOp::kCmp, 4, false}; return true;
    case Code::CMP_R64_RM64: form = {AluOp::kCmp, 8, false}; return true;

    default: return false;
  }
}

constexpr std::uint64_t kAluStatusFlagsMask = seven::kFlagCF | seven::kFlagPF | seven::kFlagAF |
                                               seven::kFlagZF | seven::kFlagSF | seven::kFlagOF;

// Attempts to describe one instruction as a supported register-to-register ALU op. Returns false
// for anything with a memory operand, an immediate operand, or any operand outside the 32/64-bit
// GPR set -- callers treat that as "stop compiling here", not an error.
bool describe(const iced_x86::Instruction& instr, AluOp& op, int& width, unsigned& dst_index,
              unsigned& src_index) {
  FormInfo form;
  if (!classify(instr.code(), form)) return false;
  if (instr.op0_kind() != iced_x86::OpKind::REGISTER || instr.op1_kind() != iced_x86::OpKind::REGISTER) {
    return false;
  }

  int w0 = 0;
  int w1 = 0;
  unsigned i0 = 0;
  unsigned i1 = 0;
  if (!resolve_gpr(instr.op_register(0), w0, i0)) return false;
  if (!resolve_gpr(instr.op_register(1), w1, i1)) return false;
  if (w0 != form.width || w1 != form.width) return false;

  op = form.op;
  width = form.width;
  if (form.dst_is_op0) {
    dst_index = i0;
    src_index = i1;
  } else {
    dst_index = i1;
    src_index = i0;
  }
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
    AluOp op = AluOp::kAdd;
    int width = 0;
    unsigned dst_index = 0;
    unsigned src_index = 0;
    if (!describe(*instrs[i], op, width, dst_index, src_index)) break;

    const auto dst_off = gpr_off + static_cast<int32_t>(dst_index) * 8;
    const auto src_off = gpr_off + static_cast<int32_t>(src_index) * 8;

    if (width == 8) {
      a.mov(scratch_dst, asmjit::x86::qword_ptr(state, dst_off));
      a.mov(scratch_src, asmjit::x86::qword_ptr(state, src_off));
      switch (op) {
        case AluOp::kAdd: a.add(scratch_dst, scratch_src); break;
        case AluOp::kSub: a.sub(scratch_dst, scratch_src); break;
        case AluOp::kAnd: a.and_(scratch_dst, scratch_src); break;
        case AluOp::kOr: a.or_(scratch_dst, scratch_src); break;
        case AluOp::kXor: a.xor_(scratch_dst, scratch_src); break;
        case AluOp::kCmp: a.cmp(scratch_dst, scratch_src); break;
      }
      if (op != AluOp::kCmp) a.mov(asmjit::x86::qword_ptr(state, dst_off), scratch_dst);
    } else {
      const auto dst32 = scratch_dst.r32();
      const auto src32 = scratch_src.r32();
      a.mov(dst32, asmjit::x86::dword_ptr(state, dst_off));
      a.mov(src32, asmjit::x86::dword_ptr(state, src_off));
      switch (op) {
        case AluOp::kAdd: a.add(dst32, src32); break;
        case AluOp::kSub: a.sub(dst32, src32); break;
        case AluOp::kAnd: a.and_(dst32, src32); break;
        case AluOp::kOr: a.or_(dst32, src32); break;
        case AluOp::kXor: a.xor_(dst32, src32); break;
        case AluOp::kCmp: a.cmp(dst32, src32); break;
      }
      // A 32-bit destination write zero-extends into the full 64-bit register on real hardware --
      // storing the full 64-bit scratch_dst here after a 32-bit op reproduces that for free.
      if (op != AluOp::kCmp) a.mov(asmjit::x86::qword_ptr(state, dst_off), scratch_dst);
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
