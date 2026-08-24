#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>

#include <iced_x86/instruction.hpp>

#include "seven/types.hpp"

namespace seven_jit {

// Native-code-compiled prefix of a lifted basic block. Running `entry` executes the effects of
// the first `instructions_compiled()` instructions of whatever span was passed to
// BlockCompiler::compile, in program order, directly against the CpuState passed in -- register
// values and rflags only. Nothing else (memory, rip, control flow, traps) is touched; the caller
// advances rip by the compiled instructions' total byte length and falls back to the interpreter
// for anything the compiler didn't cover (which may be the whole rest of the block).
class CompiledBlock {
 public:
  using EntryFn = void (*)(seven::CpuState*);

  CompiledBlock() noexcept = default;
  CompiledBlock(EntryFn entry, std::size_t instructions_compiled, std::shared_ptr<void> runtime_keepalive) noexcept
      : entry_(entry), instructions_compiled_(instructions_compiled), runtime_keepalive_(std::move(runtime_keepalive)) {}

  [[nodiscard]] bool valid() const noexcept { return entry_ != nullptr; }
  [[nodiscard]] std::size_t instructions_compiled() const noexcept { return instructions_compiled_; }

  void run(seven::CpuState& state) const noexcept { entry_(&state); }

 private:
  EntryFn entry_ = nullptr;
  std::size_t instructions_compiled_ = 0;
  // Keeps the owning BlockCompiler's asmjit::JitRuntime (and thus this block's executable memory)
  // alive for as long as any CompiledBlock referencing it exists, without seven_jit's public
  // headers needing to include asmjit's.
  std::shared_ptr<void> runtime_keepalive_;
};

// Compiles a supported PREFIX of a lifted, already-decoded basic block into native x86-64 code.
// Scope (deliberately small for the first cut -- see Phase 2 notes): ADD/SUB/AND/OR/XOR/CMP/ADC/SBB
// with a register or immediate source; SHL/SHR/SAR/ROL/ROR by 1 or an imm8 count (CL-form and
// RCL/RCR are out of scope); register destination only, 32-bit and 64-bit widths only. No memory
// operands, no CL-form shifts, no control flow -- all of that is future work, not a soundness gap
// in what IS compiled.
//
// Correctness relies on seven::kFlag{CF,PF,AF,ZF,SF,OF} occupying the exact same bit positions as
// real x86-64 EFLAGS (they do, see types.hpp) -- compiled code executes the REAL native
// instruction and copies live flag bits out of the REAL hardware-computed EFLAGS after each op,
// rather than re-deriving flag semantics in codegen. `dead_flags_masks[i]` (from
// seven::compute_flag_liveness, same table Phase 1 built) lets the compiler skip emitting the
// flag-merge sequence entirely for an instruction whose flag write is provably dead -- a
// compile-time, zero-runtime-cost realization of the same optimization Phase 1's masking targets.
class BlockCompiler {
 public:
  BlockCompiler();
  ~BlockCompiler();
  BlockCompiler(const BlockCompiler&) = delete;
  BlockCompiler& operator=(const BlockCompiler&) = delete;

  // instrs and dead_flags_masks must be the same length, in program order. Returns std::nullopt
  // only if instrs.empty() or instrs[0] itself isn't a supported form -- otherwise always makes
  // forward progress, returning a block covering at least one instruction.
  [[nodiscard]] std::optional<CompiledBlock> compile(std::span<const iced_x86::Instruction* const> instrs,
                                                       std::span<const std::uint64_t> dead_flags_masks);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace seven_jit
