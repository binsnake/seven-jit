#pragma once

#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <span>

#include <iced_x86/instruction.hpp>

#include "seven/types.hpp"

namespace seven {
class Memory;
}

namespace seven_jit {

namespace detail {
// Where the callout bridge parks the stop reason of a handler that came back non-none, for
// CompiledBlock::run() to pick up. Without it every early stop looked like a memory fault to the
// caller, so a #DE out of a register-form DIV, or a genuinely unimplemented opcode, was reported
// as a page fault. Thread-local because a compiled block runs on the calling thread.
[[nodiscard]] seven::StopReason& callout_stop_reason() noexcept;

// Where a trampoline parks an exception thrown by an embedder callback (an MMIO device model, a
// passthrough) so JitExecutor::run() can rethrow it once no compiled block is on the stack any
// more. A compiled block carries no unwind info -- jit_unwind.hpp's registration is off -- so a C++
// exception propagating through its frame desynchronises the OS unwinder, which reads the frame as
// a leaf and walks a return address that isn't there. The result is an unrecoverable terminate the
// embedder cannot catch with try/catch or __except around run(). Catching at the C ABI boundary and
// returning failure instead lets the block leave through its own ret, so the exception travels only
// across ordinary C++ frames. Thread-local for the same reason callout_stop_reason() is.
[[nodiscard]] std::exception_ptr& pending_host_exception() noexcept;
}  // namespace detail

// Native-code-compiled prefix of a lifted basic block. Running `entry` executes the effects of up
// to `instructions_compiled()` instructions of whatever span was passed to BlockCompiler::compile,
// in program order, directly against the CpuState and Memory passed in. A memory-operand
// instruction can fault partway through, and a callout'd instruction (see BlockCompiler) can stop
// with StopReason::unsupported_instruction if it turns out not to actually be implemented -- run()
// reports exactly how many instructions actually completed and, on either kind of stop, an address
// for the caller to build an ExceptionInfo from (the guest address for a memory fault, the
// instruction's own address for a callout failure). Every earlier instruction's effects (including
// any flag write) are already committed to CpuState at that point, exactly as far as running the
// interpreter instruction-by-instruction would have gotten -- see BlockCompiler's doc comment for
// why that ordering matters. Nothing else (rip, control flow, traps) is touched; the caller
// advances rip by the completed instructions' byte length and falls back to the interpreter for
// the fault itself plus anything the compiler didn't cover.
class CompiledBlock {
 public:
  // Returns the number of instructions that fully completed (0..instructions_compiled()). If
  // that's less than instructions_compiled(), the instruction at that index stopped early (a
  // memory fault, or a callout that turned out unsupported) and *fault_address_out holds the
  // address to report for it.
  using EntryFn = std::uint64_t (*)(seven::CpuState* state, seven::Memory* memory, std::uint64_t* fault_address_out);

  struct RunResult {
    std::size_t instructions_completed = 0;
    std::optional<std::uint64_t> fault_address;
    // none for a memory fault in compiled code; otherwise the reason the callout'd handler gave.
    seven::StopReason stop_reason = seven::StopReason::none;
    // Set when the block stopped short of its full span without anything going wrong: a store it
    // performed landed on an executable page, so the instructions after it may no longer be the
    // ones it was compiled from. Everything up to and including that store is committed; the caller
    // just has to advance rip by what completed and resolve the next block afresh.
    bool code_changed = false;
  };

  // Marks the count the entry function returns as a clean early stop rather than a fault. The count
  // itself never exceeds the lifted span length, so the top bit is always free.
  static constexpr std::uint64_t kCleanStopBit = 1ull << 63;

  CompiledBlock() noexcept = default;
  CompiledBlock(EntryFn entry, std::size_t instructions_compiled, bool ends_in_branch,
                std::shared_ptr<void> runtime_keepalive) noexcept
      : entry_(entry),
        instructions_compiled_(instructions_compiled),
        ends_in_branch_(ends_in_branch),
        runtime_keepalive_(std::move(runtime_keepalive)) {}

  [[nodiscard]] bool valid() const noexcept { return entry_ != nullptr; }
  // The executable mapping this block runs from. Exposed so a test can ask the OS what protection
  // that page actually carries -- the compiler asks asmjit for a dual mapping so the writable alias
  // lives somewhere else, and that is the sort of property worth checking rather than assuming.
  [[nodiscard]] const void* entry_address() const noexcept { return reinterpret_cast<const void*>(entry_); }
  [[nodiscard]] std::size_t instructions_compiled() const noexcept { return instructions_compiled_; }
  // True if the last compiled instruction is a direct near JMP/Jcc/CALL/RET. When it is, and
  // run()'s RunResult reports full completion (no fault), the compiled code has already written
  // the correct next `state.rip` itself (the branch target, or the not-taken fallthrough) --
  // the caller must NOT also advance rip by summed instruction lengths the way it would for a
  // pure straight-line block.
  [[nodiscard]] bool ends_in_branch() const noexcept { return ends_in_branch_; }

  [[nodiscard]] RunResult run(seven::CpuState& state, seven::Memory& memory) const noexcept {
    std::uint64_t fault_address = 0;
    // Saved, not just cleared: a device callback reached from inside this block may run another
    // compiled block on the same thread, and its reason would otherwise be left parked here for this
    // frame to read back as its own. seven_core's DeadFlagsMaskScope guards the same shape.
    const auto outer_reason = detail::callout_stop_reason();
    detail::callout_stop_reason() = seven::StopReason::none;
    const std::uint64_t completed = entry_(&state, &memory, &fault_address);
    RunResult result;
    result.code_changed = (completed & kCleanStopBit) != 0;
    result.instructions_completed = static_cast<std::size_t>(completed & ~kCleanStopBit);
    if (!result.code_changed && result.instructions_completed < instructions_compiled_) {
      result.fault_address = fault_address;
      result.stop_reason = detail::callout_stop_reason();
    }
    detail::callout_stop_reason() = outer_reason;
    return result;
  }

 private:
  EntryFn entry_ = nullptr;
  std::size_t instructions_compiled_ = 0;
  bool ends_in_branch_ = false;
  // Keeps the owning BlockCompiler's asmjit::JitRuntime (and thus this block's executable memory)
  // alive for as long as any CompiledBlock referencing it exists, without seven_jit's public
  // headers needing to include asmjit's.
  std::shared_ptr<void> runtime_keepalive_;
};

// Compiles a supported PREFIX of a lifted, already-decoded basic block into native x86-64 code.
// Scope (deliberately small -- see Phase 2 notes): ADD/SUB/AND/OR/XOR/CMP/ADC/SBB with a register,
// immediate, or memory operand; SHL/SHR/SAR/ROL/ROR/RCL/RCR by 1, an imm8 count, or CL, register
// operand only (memory forms of shifts/rotates are still out of scope). CL-form always compiles
// and branches internally at runtime on whether the masked count is zero (the 1/imm8 forms decide
// that at compile time instead and simply decline when it does); ROL/ROR's OF-write rule differs
// between the two paths (masked-count-== 1-only for 1/imm8, unconditional for CL) -- see
// classify_shift/classify_shift_cl in block_compiler.cpp. RCL/RCR trust native hardware for CF
// (architecturally well-defined, matches the interpreter bit for bit) but always compute OF in
// software, never from native EFLAGS (genuinely undefined there past count 1). 32-bit and 64-bit
// widths only. Memory operands cover base-register-plus-disp32, SIB (base+index*scale+disp32), and
// RIP-relative addressing -- no absolute (no-base, non-RIP) addressing, no FS/GS segment overrides
// (this compiler doesn't apply a segment base, so those decline rather than silently compute the
// wrong address), no 32-bit address size. At most one operand per instruction can be memory
// (matches the actual x86 encodings: these forms never have two memory operands). Near control
// flow: JMP/Jcc (all 16 conditions) and CALL/RET, rel8/rel32 direct forms; JMP/CALL RM64/RM32
// indirect forms (register or memory target, same addressing rules as above -- RM32 is included
// because that's how a real `jmp reg`/`call [mem]` decodes without a redundant REX.W, even though
// it's architecturally a 64-bit indirect branch in long mode); LOOP/LOOPE/LOOPNE and JECXZ/JRCXZ
// (ECX/RCX only -- the register tested/decremented is never touched by any flag, so unlike Jcc
// this doesn't need the popfq/native-Jcc trick, just a plain register test/dec and, for LOOPE/
// LOOPNE, a direct read of guest rflags' ZF bit) -- no far forms.
// A branch is always the LAST instruction a compile() call emits; see
// ends_in_branch() below for how the caller has to treat a branch-terminated block differently
// from a straight-line one. PUSH/POP -- register, immediate, and memory-operand forms, same
// addressing rules as every other memory operand above -- neither touches a flag, so unlike
// everything else above they need no flag-liveness interaction at all.
//
// Anything else the compiler doesn't have codegen for gets a callout instead, IF it can't change
// control flow, isn't a trap-kind instruction, and can't fault (seven::can_fault()) -- it calls out
// to Executor::dispatch_handler(), the real interpreter handler, and compilation keeps going
// natively afterward rather than dropping the rest of the block to the interpreter.
//
// Correctness relies on seven::kFlag{CF,PF,AF,ZF,SF,OF} occupying the exact same bit positions as
// real x86-64 EFLAGS (they do, see types.hpp) -- compiled code executes the REAL native
// instruction and copies live flag bits out of the REAL hardware-computed EFLAGS after each op,
// rather than re-deriving flag semantics in codegen. `dead_flags_masks[i]` (from
// seven::compute_flag_liveness, same table Phase 1 built) lets the compiler skip emitting the
// flag-merge sequence entirely for an instruction whose flag write is provably dead -- a
// compile-time, zero-runtime-cost realization of the same optimization Phase 1's masking targets.
// That same liveness pass already treats any fault-capable (memory-operand) instruction as reading
// every flag, which is what keeps flag elision sound now that a compiled block can stop partway
// through -- see compute_flag_liveness's can_fault() classifier, unchanged by this compiler.
class BlockCompiler {
 public:
  BlockCompiler();
  ~BlockCompiler();
  BlockCompiler(const BlockCompiler&) = delete;
  BlockCompiler& operator=(const BlockCompiler&) = delete;

  // Replaces the underlying asmjit JitRuntime with a fresh one. Any CompiledBlock created before
  // this call keeps its own executable memory alive regardless (RuntimeKeepalive holds its own
  // shared_ptr<asmjit::JitRuntime> reference, independent of this BlockCompiler), so this is safe
  // to call with outstanding CompiledBlocks still around -- it just means no *new* compile() call
  // shares the old runtime or its allocator state. A caller doing bulk reclamation (dropping every
  // cached CompiledBlock at once, see JitExecutor::recycle()) should call this at the same time it
  // drops its own last references, so the old runtime's refcount actually reaches zero and its
  // memory is freed via ordinary C++ destruction -- not via JitRuntime::release() on individual
  // functions, which is deliberately not used here (see the comment on RuntimeKeepalive).
  void reset();

  // instrs and dead_flags_masks must be the same length, in program order. Returns std::nullopt
  // only if instrs.empty() or instrs[0] itself isn't a supported form -- otherwise always makes
  // forward progress, returning a block covering at least one instruction.
  [[nodiscard]] std::optional<CompiledBlock> compile(std::span<const iced_x86::Instruction* const> instrs,
                                                       std::span<const std::uint64_t> dead_flags_masks);

  // Blocks this compiler has emitted since the last reset(), which is the same thing as how many
  // separate allocations the current JitRuntime is holding. A caller bounding executable-memory
  // growth wants this rather than its own count of compile requests: one request can (and on the
  // full-span path does) end up calling compile() more than once.
  [[nodiscard]] std::size_t blocks_emitted() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace seven_jit
