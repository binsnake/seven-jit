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
// Where the callout bridge parks a handler's non-none stop reason for CompiledBlock::run(). Without
// it every early stop looked like a memory fault, so a register-form #DE reported a page fault.
[[nodiscard]] seven::StopReason& callout_stop_reason() noexcept;

// Where a trampoline parks an exception thrown by an embedder callback, so run() can rethrow it once
// no compiled block is on the stack. A compiled block carries no unwind info, so an exception
// propagating through its frame desynchronises the OS unwinder into an uncatchable terminate.
// Catching at the C ABI boundary lets the block leave through its own ret instead.
[[nodiscard]] std::exception_ptr& pending_host_exception() noexcept;
}  // namespace detail

// A compiled prefix of a lifted block, run against the given CpuState and Memory. It can stop early
// on a fault or an unimplemented callout, reporting how many instructions completed and an address.
// Earlier effects are committed exactly as far as the interpreter would have got.
class CompiledBlock {
 public:
  // How many instructions fully completed. Below instructions_compiled() the one at that index
  // stopped early and *fault_address_out holds the address to report for it.
  using EntryFn = std::uint64_t (*)(seven::CpuState* state, seven::Memory* memory, std::uint64_t* fault_address_out);

  struct RunResult {
    std::size_t instructions_completed = 0;
    std::optional<std::uint64_t> fault_address;
    // none for a memory fault in compiled code; otherwise the reason the callout'd handler gave.
    seven::StopReason stop_reason = seven::StopReason::none;
    // Set when the block stopped short with nothing wrong: a store landed on an executable page, so
    // what follows may no longer be what was compiled. Everything up to that store is committed.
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
  // True if the last compiled instruction is a direct near JMP/Jcc/CALL/RET, in which case a fully
  // completed run has already written the next rip itself and the caller must not advance it again.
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

// Compiles a supported prefix of a lifted block to native code, with classify_* deciding what is
// accepted and anything else calling out or ending the block. A branch is always last, and
// unsupported addressing declines rather than computing a wrong address since no segment base is
// applied. Flag elision relies on seven::kFlag* sharing real EFLAGS bit positions.
class BlockCompiler {
 public:
  BlockCompiler();
  ~BlockCompiler();
  BlockCompiler(const BlockCompiler&) = delete;
  BlockCompiler& operator=(const BlockCompiler&) = delete;

  // Swaps in a fresh JitRuntime. Outstanding blocks keep the old one alive through their keepalive,
  // so a bulk reclaim should drop its last references at the same time to let it free.
  void reset();

  // instrs and dead_flags_masks must be the same length, in program order. Returns std::nullopt
  // only if instrs.empty() or instrs[0] itself isn't a supported form -- otherwise always makes
  // forward progress, returning a block covering at least one instruction.
  [[nodiscard]] std::optional<CompiledBlock> compile(std::span<const iced_x86::Instruction* const> instrs,
                                                       std::span<const std::uint64_t> dead_flags_masks);

  // Blocks emitted since the last reset(), which is how many allocations the current JitRuntime
  // holds. A caller bounding memory growth wants this, since one request can compile twice.
  [[nodiscard]] std::size_t blocks_emitted() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace seven_jit
