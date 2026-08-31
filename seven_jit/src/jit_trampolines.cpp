#include "jit_trampolines.hpp"

#include "seven_jit/block_compiler.hpp"

#include "seven/executor.hpp"
#include "seven/handler_helpers.hpp"

namespace seven_jit {

namespace detail {

seven::StopReason& callout_stop_reason() noexcept {
  thread_local seven::StopReason reason = seven::StopReason::none;
  return reason;
}

std::exception_ptr& pending_host_exception() noexcept {
  thread_local std::exception_ptr pending;
  return pending;
}

// After a successful slow-path access, refreshes this address's jit_tlb slot so a miss now warms the
// fast path for next time. Only for a single-page access, and only when nothing could need to
// intercept the address: filling a slot the fast path may not use is wasted work, not unsound.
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

// Trampolines giving Memory::read/write a plain C ABI compiled code can call, both refreshing the
// jit_tlb slot on success. 0 is failure; on success kAccessOk plus whichever reason the block must
// stop. The bits are separate since an epoch move only matters on this block's own pages.

// A device callback can install an embedder hook mid-block, and run() only checks
// jit_bypass_eligible on the way in, so the rest of the block would never fire it.
std::uint8_t seven_jit_mem_read(seven::Memory* memory, std::uint64_t address, void* dst, std::size_t size) noexcept {
  const auto devices_before = memory->device_dispatch_count();
  try {
    if (!memory->read(address, dst, size)) return 0;
  } catch (...) {
    // A device read callback threw. Park it and fail the access: the block leaves through its own
    // fault epilogue, and JitExecutor::run() rethrows once the JIT frame is gone. See
    // pending_host_exception.
    detail::pending_host_exception() = std::current_exception();
    return 0;
  }
  refresh_jit_tlb_slot(memory, address, size);
  return static_cast<std::uint8_t>(
      kAccessOk | (memory->device_dispatch_count() != devices_before ? kAccessDeviceRan : 0));
}

// kAccessCodeEpochMoved means Memory::write bumped the code epoch, i.e. the page was executable and
// some compiled block may have just been invalidated -- possibly this one. See kMustStopOffset.
std::uint8_t seven_jit_mem_write(seven::Memory* memory, std::uint64_t address, const void* src, std::size_t size) noexcept {
  const auto epoch_before = memory->code_epoch();
  const auto devices_before = memory->device_dispatch_count();
  try {
    if (!memory->write(address, src, size)) return 0;
  } catch (...) {
    // A device write callback threw. Same handling as the read path above.
    detail::pending_host_exception() = std::current_exception();
    return 0;
  }
  refresh_jit_tlb_slot(memory, address, size);
  return static_cast<std::uint8_t>(
      kAccessOk | (memory->code_epoch() != epoch_before ? kAccessCodeEpochMoved : 0) |
      (memory->device_dispatch_count() != devices_before ? kAccessDeviceRan : 0));
}


// Runs one instruction through the same per-opcode handler the interpreter uses, for anything
// BlockCompiler does not compile natively. `instr` points into CompiledBlock's own copy, not the
// transient span, since it has to outlive the compile() call. Reports a device dispatch like the
// memory trampolines: it should be unreachable, but that list has been wrong before.
std::uint8_t seven_jit_callout(seven::CpuState* state, seven::Memory* memory, const iced_x86::Instruction* instr,
                                std::uint64_t next_rip) noexcept {
  ::seven::detail::set_dead_flags_mask(0);
  const auto devices_before = memory->device_dispatch_count();
  seven::ExecutionContext ctx{*state, *memory, *instr, next_rip, false};
  seven::ExecutionResult result{};
  try {
    result = seven::Executor::dispatch_handler(ctx, instr->code());
  } catch (...) {
    // A handler dispatched here can reach a memory access and therefore an embedder callback that
    // throws. Same handling as the memory trampolines: park it, fail the access, let run() rethrow.
    detail::pending_host_exception() = std::current_exception();
    return 0;
  }
  if (result.reason != seven::StopReason::none) {
    // terminates_outside_memory_fault is an allowlist of confirmed cases, not a proof nothing else
    // stops here: a register-form DIV by zero misses it. Hand the real reason back.
    detail::callout_stop_reason() = result.reason;
    return 0;
  }
  state->rip = ctx.control_flow_taken ? seven::mask_instruction_pointer(*state, state->rip) : ctx.next_rip;
  state->gpr[4] = seven::mask_stack_pointer(*state, state->gpr[4]);
  return static_cast<std::uint8_t>(
      kAccessOk | (memory->device_dispatch_count() != devices_before ? kAccessDeviceRan : 0));
}

}  // namespace detail

}  // namespace seven_jit
