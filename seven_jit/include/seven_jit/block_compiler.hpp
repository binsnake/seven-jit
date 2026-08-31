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

// A compiled prefix of a lifted block, run directly against the given CpuState and Memory. It can
// stop early on a memory fault or an unimplemented callout, reporting how many instructions
// completed plus an address to build an ExceptionInfo from. Earlier effects are already committed,
// exactly as far as the interpreter would have got. rip and traps are left to the caller.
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

// Compiles a supported prefix of a lifted block to native code; classify_* in jit_classify.cpp
// decides what is accepted, and anything else either calls out to the interpreter's handler or ends
// the block. A branch is always the last instruction emitted. Unsupported addressing declines rather
// than computing a wrong address, since no segment base is ever applied.
//
// Flag elision relies on seven::kFlag* sharing real EFLAGS bit positions (types.hpp): compiled code
// runs the real instruction and copies live flag bits out of hardware.
class BlockCompiler {
 public:
  BlockCompiler();
  ~BlockCompiler();
  BlockCompiler(const BlockCompiler&) = delete;
  BlockCompiler& operator=(const BlockCompiler&) = delete;

  // Swaps in a fresh JitRuntime. Outstanding CompiledBlocks keep the old one alive through their
  // own keepalive reference, so this is safe to call with blocks still around; it just means no new
  // compile shares it. A caller reclaiming in bulk should drop its last references at the same time
  // so the old runtime's refcount reaches zero and it frees by ordinary destruction.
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
