#include "seven_jit/jit_executor.hpp"

#include <array>
#include <span>
#include <vector>

#include <iced_x86/decoder.hpp>

#include "seven/flag_liveness.hpp"

namespace seven_jit {

namespace {

constexpr std::size_t kMaxLiftLength = 32;

}  // namespace

JitExecutor::JitExecutor() = default;

namespace {

// What the interpreter would have called this fault. seven_core decides between the two purely on
// whether the address is canonical (handler_helpers.cpp's memory_fault), so the compiled path can
// reach the same verdict from the address it already reports -- it used to call every memory fault
// a page fault, which is the wrong exception for a guest handler to be handed and disagreed with
// the interpreter on the same instruction.
//
// Canonical means bits 63:47 all equal bit 47, under the 48-bit virtual address space seven models.
[[nodiscard]] seven::StopReason memory_fault_reason(std::uint64_t address) noexcept {
  constexpr int kShift = 16;  // 64 - 48
  const bool canonical =
      (static_cast<std::int64_t>(address << kShift) >> kShift) == static_cast<std::int64_t>(address);
  return canonical ? seven::StopReason::page_fault : seven::StopReason::general_protection;
}

}  // namespace

JitExecutor::CacheEntry JitExecutor::compile_at(std::uint64_t rip, seven::Memory& memory,
                                                 seven::ExecutionMode mode) {
  CacheEntry entry;
  entry.mode = mode;

  // Sampled before the fetch, not after. The fetch can run embedder code (a passthrough serving
  // the read), and a write from there would otherwise land in the stamp, leaving the entry looking
  // fresh forever while the block replays bytes that are gone. step_impl samples early too.
  const auto first_page = rip / seven::Memory::kPageSize;
  std::array<std::pair<std::uint64_t, std::uint64_t>, CacheEntry::kMaxPages> sampled{};
  std::size_t sampled_count = 0;
  for (std::size_t i = 0; i < CacheEntry::kMaxPages; ++i) {
    const auto page = first_page + i;
    if (i != 0 && page < first_page) break;  // the address space wrapped
    sampled[sampled_count++] = {page, memory.page_code_epoch(page)};
  }

  // Stamps entry.page_epochs from whatever entry.byte_length ended up being (0 if we never got
  // past fetch/decode/probe -- still stamp rip's own page then, so a later write there triggers a
  // retry instead of leaving this "uncompilable" verdict cached forever).
  const auto stamp_pages = [&] {
    const auto span = entry.byte_length != 0 ? entry.byte_length : std::size_t{1};
    // rip + span - 1 wraps for a block sitting in the last few bytes of the address space, which
    // used to leave last_page below first_page so the loop stamped nothing at all -- and an entry
    // with no page epochs is never judged stale by anything, ever.
    const auto last_byte = rip + (span - 1);
    const auto last_page = last_byte < rip ? ~std::uint64_t{0} / seven::Memory::kPageSize
                                            : last_byte / seven::Memory::kPageSize;
    entry.page_epoch_count = 0;
    for (std::size_t i = 0; i < sampled_count && entry.page_epoch_count < CacheEntry::kMaxPages; ++i) {
      if (sampled[i].first > last_page) break;
      entry.page_epochs[entry.page_epoch_count++] = sampled[i];
    }
  };

  // BlockCompiler's codegen is long-mode only from end to end: 64-bit register widths, _64 branch
  // and push/pop Code values, no address-size prefix handling. It was never given a check for that,
  // and decoding here at seven::decoder_bitness(mode) means the guest chooses the bitness itself --
  // one far jmp/call/retf or sysexit/sysret sets state.mode. Most 32-bit forms decline on their own
  // (a 32-bit memory base isn't a gpr64_index, PUSH/POP only claim the _64 forms), but the 16/32-bit
  // LOOP/JECXZ/JRCXZ family passed every callout gate and got inlined, so a taken branch kept
  // executing the instructions after it. Decline the whole span instead and let the interpreter,
  // which handles every bitness, have it.
  if (mode != seven::ExecutionMode::long64) {
    stamp_pages();
    return entry;
  }

  // Never build a block out of device memory. The fetch below deliberately asks for far more bytes
  // than the block will end up using, and against an mmio region that turns into a single 256-byte
  // device read where the interpreter, fetching per instruction, asks for fifteen. A register that
  // changes when it is read cannot tell the difference between a real fetch and a speculative one,
  // so pointing rip at a device was enough to make the JIT perturb it in ways the guest's own
  // instructions never would. Declining hands the span to the interpreter, whose device traffic is
  // exactly what the executed instructions imply. The test is the whole fetch window rather than rip
  // alone, since a region starting a few bytes in still shadows bytes this block would compile.
  if (memory.mmio_overlaps(rip, 256)) {
    stamp_pages();
    return entry;
  }

  std::array<std::uint8_t, 256> buffer{};
  // A block is decoded out of this one buffer, so its whole byte span is at most buffer.size(). That
  // is what bounds how many pages stamp_pages/cache_entry_stale have to track: a span this size,
  // starting anywhere in a page, straddles at most one page boundary. kMaxPages has to cover that or
  // a block spanning an unstamped page would never see self-modifying code written to it. The two
  // move together; this keeps them honest if the buffer ever grows.
  static_assert((sizeof(buffer) - 1) / seven::Memory::kPageSize + 2 <= CacheEntry::kMaxPages,
                "the instruction-fetch buffer can span more pages than kMaxPages tracks for staleness");
  std::size_t usable = 0;
  for (const std::size_t size : {std::size_t{256}, std::size_t{128}, std::size_t{64}, std::size_t{32}, std::size_t{16}, std::size_t{8}}) {
    if (memory.read(rip, buffer.data(), size, seven::MemoryAccessKind::instruction_fetch)) {
      usable = size;
      break;
    }
  }
  if (usable == 0) {
    // The shrink above stops at 8, so a block starting in the last few bytes of a page never got
    // compiled at all when the next page was unmapped -- the interpreter fetches exactly this far
    // for the same reason, and the guest gets a compiled block either way or neither.
    const auto in_page = static_cast<std::size_t>(seven::Memory::kPageSize - (rip % seven::Memory::kPageSize));
    if (in_page < 8 && memory.read(rip, buffer.data(), in_page, seven::MemoryAccessKind::instruction_fetch)) {
      usable = in_page;
    }
  }
  if (usable == 0) {
    stamp_pages();
    return entry;  // fetch failed -- instructions_covered stays 0, step() will surface the fault
  }

  iced_x86::Decoder decoder(seven::decoder_bitness(mode), std::span<const std::uint8_t>(buffer.data(), usable), rip,
                             iced_x86::DecoderOptions::NO_INVALID_CHECK);
  std::vector<iced_x86::Instruction> instrs;
  for (std::size_t i = 0; i < kMaxLiftLength; ++i) {
    const auto decoded = decoder.decode();
    if (!decoded.has_value()) break;
    instrs.push_back(*decoded);
  }
  if (instrs.empty()) {
    stamp_pages();
    return entry;
  }

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  instr_ptrs.reserve(instrs.size());
  for (const auto& instr : instrs) instr_ptrs.push_back(&instr);

  // Pass 1: how much of this span is compilable at all, independent of any flag-elision decision
  // (all-zero masks -- compute every flag).
  const std::vector<std::uint64_t> zero_masks(instrs.size(), 0);
  auto probe = compiler_.compile(instr_ptrs, zero_masks);
  if (!probe.has_value()) {
    stamp_pages();
    return entry;
  }

  const std::size_t compiled_count = probe->instructions_compiled();

  const auto fill_lengths_and_codes = [&](std::size_t count) {
    entry.instr_lengths.clear();
    entry.instr_codes.clear();
    entry.instr_lengths.reserve(count);
    entry.instr_codes.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      entry.instr_lengths.push_back(static_cast<std::uint32_t>(instrs[i].length()));
      entry.instr_codes.push_back(instrs[i].code());
    }
  };

  const auto adopt_probe = [&] {
    entry.byte_length = 0;
    for (std::size_t i = 0; i < compiled_count; ++i) entry.byte_length += instrs[i].length();
    entry.instructions_covered = compiled_count;
    fill_lengths_and_codes(compiled_count);
    entry.block = std::move(*probe);
  };

  if (compiled_count < instrs.size()) {
    // Partial coverage -- something past the compiled prefix falls back to the interpreter.
    // Eliding a flag write inside the compiled part would only be sound if whatever "covers" it
    // is guaranteed to run first, and an interpreter-fallback instruction past this prefix isn't
    // guaranteed to get that chance (the caller's instruction budget could run out right after
    // this compiled span returns). Keep the all-flags-live probe -- still real native-code speed
    // for the covered instructions, just without the elision bonus.
    adopt_probe();
    stamp_pages();
    return entry;
  }

  // Full span compiled -- safe to elide, but not for the reason this comment used to give. It said
  // the span runs as one atomic native call with no memory operands and no faults, which stopped
  // being true once memory operands were compiled: a block can now fault partway and return with
  // some of its instructions never run, which is exactly the case the partial-coverage branch above
  // refuses to elide across.
  //
  // What makes it safe is compute_flag_liveness itself. It treats a fault-capable instruction as
  // reading every flag, so no write before a possible fault is ever masked across it, and it keeps
  // the faulting instruction's own write when the fault could land after the flags are set. The
  // guarantee needed here is that a masked write's covering instruction really runs, and liveness
  // only masks writes where that holds.
  std::vector<seven::FlagLivenessInstr> liveness_instrs;
  liveness_instrs.reserve(instrs.size());
  for (const auto& instr : instrs) liveness_instrs.push_back({&instr, 0});
  seven::compute_flag_liveness(liveness_instrs);

  std::vector<std::uint64_t> dead_masks;
  dead_masks.reserve(instrs.size());
  for (const auto& li : liveness_instrs) dead_masks.push_back(li.dead_flags_mask);

  auto compiled = compiler_.compile(instr_ptrs, dead_masks);
  if (!compiled.has_value() || compiled->instructions_compiled() != instrs.size()) {
    // Shouldn't happen -- which instructions are supported doesn't depend on the dead-flags
    // input -- but fall back to the always-safe probe rather than risk it if that ever breaks.
    adopt_probe();
    stamp_pages();
    return entry;
  }

  entry.byte_length = 0;
  for (const auto& instr : instrs) entry.byte_length += instr.length();
  entry.instructions_covered = instrs.size();
  fill_lengths_and_codes(instrs.size());
  entry.block = std::move(*compiled);
  stamp_pages();
  return entry;
}

bool JitExecutor::cache_entry_stale(const CacheEntry& entry, const seven::Memory& memory,
                                     seven::ExecutionMode mode) noexcept {
  if (entry.mode != mode) {
    return true;
  }
  for (std::size_t i = 0; i < entry.page_epoch_count; ++i) {
    const auto [page_index, epoch_at_compile] = entry.page_epochs[i];
    if (memory.page_code_epoch(page_index) != epoch_at_compile) {
      return true;
    }
  }
  return false;
}

seven::ExecutionResult JitExecutor::run(seven::CpuState& state, seven::Memory& memory, std::size_t max_instructions) {
  std::size_t retired = 0;
  std::size_t fault_retries = 0;
  std::size_t retired_at_last_fault = static_cast<std::size_t>(-1);
  ++run_depth_;
  const struct DepthGuard {
    std::size_t& depth;
    ~DepthGuard() { --depth; }
  } depth_guard{run_depth_};
  // Nothing here bounded this on its own. It was safe only because every nested run() is forced
  // onto interpreter_.step() below, and seven_core bounds that by how much host stack the re-entry
  // has actually eaten. That is a true invariant today, but it lives in the other module and rests
  // on there being no way to run guest code from a callout without going through step(), which is
  // exactly the kind of gap that has turned up here before. Keep a local bound so a future callout
  // path that skips step() still stops somewhere instead of running until the stack is gone.
  // Deliberately the same number of levels seven_core allows, since the two nest in lockstep.
  if (run_depth_ > seven::Executor::kMaxStepDepth) {
    return seven::ExecutionResult{seven::StopReason::execution_limit, 0};
  }
  // A compiled block can call out to a host callback -- an MMIO device model, a passthrough -- and
  // that callback is free to run guest code of its own by calling back in here. Neither of those is
  // an access hook, so jit_bypass_eligible (which only asks Memory::has_access_hooks) lets compiled
  // blocks run in exactly the configurations where it can happen.
  //
  // Everything this loop does to cache_ assumes it is the only frame doing so. recycle() is the
  // sharp one: it frees the JitRuntime that every compiled block's executable memory lives in, and
  // is only safe because it fires at the top of this loop where no block is executing. Re-entered,
  // that stops being true, and the nested call happily freed the memory the outer frame was about
  // to return into -- an access violation, reproduced in kubera_jit_executor_tests.cpp. The
  // memory-instance clear below and the raw CacheEntry pointers this loop holds have the same
  // problem in milder form.
  //
  // A nested call therefore stays out of the cache entirely and interprets. It is only reachable
  // through a host callback re-entering the guest, so there is nothing hot about it.
  const bool nested = run_depth_ > 1;
  if (!nested && cache_memory_instance_ != memory.instance_id()) {
    // Every block in the cache is judged fresh by comparing its recorded page epochs against this
    // Memory's, and those counters are per-Memory and all start near zero. Handed a different
    // Memory -- a second guest, or one rebuilt in a loop -- an entry compiled from the first one's
    // bytes matches on epoch and runs native code for instructions that are not there any more.
    cache_.clear();
    cache_memory_instance_ = memory.instance_id();
  }
  // Block chaining: the entry that ran on the PREVIOUS iteration, whose successor_hints might
  // already know where this iteration's rip leads -- see CacheEntry::successor_hints. Reset to
  // nullptr on any path that doesn't run a compiled block (interpreter fallback), since there's no
  // "block that just ran" for those to hang a prediction off of.
  CacheEntry* hint_source = nullptr;

  while (retired < max_instructions) {
    // interpreter_.stop_requested() has to be checked here too, not just relied on inside
    // interpreter_.step() below -- jit_bypass_eligible() deliberately doesn't consider it (it's an
    // external cooperative-cancellation signal, not an instruction-fidelity concern the way TF/DR7/
    // hooks are), so a fully-compiled, block-chained hot loop -- the exact self-modifying/self-
    // decrypting-loop shape this whole project targets -- could otherwise re-run cached native
    // blocks for the rest of max_instructions without ever routing back through step(), silently
    // breaking the cooperative-stop contract callers (e.g. a cross-thread timeslice yield) depend
    // on. Falling through to interpreter_.step() here reuses its existing stop_requested_ handling
    // (correct StopReason, stop-hook notification, retired=0 for this call) instead of duplicating
    // it.
    if (nested || interpreter_.stop_requested() || !interpreter_.jit_bypass_eligible(state, memory)) {
      hint_source = nullptr;
      const auto result = interpreter_.step(state, memory);
      if (result.reason != seven::StopReason::none) {
        // Executor::step()'s own retired count is 0/1 for this single call, same shape as
        // seven::Executor::run()'s own step_impl loop -- patch it to the count of instructions
        // that actually retired across this whole run() call before returning, the same way
        // Executor::run() does (`last.retired += i`), so JitExecutor::run() genuinely has "the
        // same contract as seven::Executor::run()" rather than just resembling it.
        auto patched = result;
        patched.retired = static_cast<std::uint64_t>(retired);
        return patched;
      }
      ++retired;
      continue;
    }

    // Safe recycle point: the previous iteration's compiled block has already returned and the next
    // has not been entered, so nothing from the current JitRuntime is on the call stack. Doing this
    // here rather than between run() calls is what makes the bound hold against a guest that never
    // leaves a single run() -- a self-modifying loop recompiles forever without the cache ever
    // growing, so cache_.size() never notices while executable memory keeps climbing.
    // cache_.size() counts too: compile_at caches a verdict even when it compiled nothing, so a
    // guest that keeps it declining grows the cache while blocks_emitted stands still.
    if (recycle_pending_ ||
        (recycle_threshold_ != 0 &&
         (compiler_.blocks_emitted() >= recycle_threshold_ || cache_.size() >= recycle_threshold_))) {
      hint_source = nullptr;  // points into cache_, which the recycle is about to clear
      recycle_now();
      ++auto_recycles_;
    }

    const auto rip = state.rip;
    CacheEntry* entry_ptr = nullptr;

    if (hint_source != nullptr) {
      for (auto& hint : hint_source->successor_hints) {
        if (!hint.valid || hint.rip != rip) continue;
        if (cache_entry_stale(*hint.entry, memory, state.mode)) {
          hint.valid = false;  // frees this slot for record_successor to reuse below
          continue;
        }
        entry_ptr = hint.entry;
        ++hint_hits_;
        break;
      }
    }

    if (entry_ptr == nullptr) {
      auto it = cache_.find(rip);
      if (it == cache_.end() || cache_entry_stale(it->second, memory, state.mode)) {
        ++compile_count_;
        it = cache_.insert_or_assign(rip, compile_at(rip, memory, state.mode)).first;
      }
      entry_ptr = &it->second;
      if (hint_source != nullptr) hint_source->record_successor(rip, entry_ptr);
    }

    CacheEntry& entry = *entry_ptr;

    if (entry.instructions_covered == 0 || retired + entry.instructions_covered > max_instructions) {
      hint_source = nullptr;
      const auto result = interpreter_.step(state, memory);
      if (result.reason != seven::StopReason::none) {
        auto patched = result;
        patched.retired = static_cast<std::uint64_t>(retired);
        return patched;
      }
      ++retired;
      continue;
    }

    ++blocks_run_;
    const auto run_result = entry.block.run(state, memory);
    // The block has returned, so no compiled frame is on the stack any more. If an embedder callback
    // reached from inside it threw, the trampoline parked the exception rather than let it unwind
    // through the JIT frame; rethrow it now, from ordinary C++, so the embedder's try/catch around
    // run() sees exactly the exception its callback raised. See detail::pending_host_exception.
    if (auto& pending = detail::pending_host_exception()) {
      auto to_rethrow = pending;
      pending = nullptr;
      // A parked exception is fault-shaped: the trampoline reported failure, so the block stopped
      // at that access with everything before it committed, exactly as a memory fault would. rip
      // therefore owes the same advance the fault path below makes, and both of run()'s other
      // rip writes sit past this rethrow. Without this the embedder catches with rip still at the
      // block start while the registers are already past it, so handling the device error and
      // resuming re-executes every instruction the block had already retired.
      std::uint64_t completed_bytes = 0;
      for (std::size_t i = 0; i < run_result.instructions_completed; ++i) completed_bytes += entry.instr_lengths[i];
      state.rip = rip + completed_bytes;
      std::rethrow_exception(to_rethrow);
    }
    retired += run_result.instructions_completed;

    if (run_result.code_changed) {
      // A store this block made landed on an executable page, so whatever follows it here may not
      // be the instructions it was compiled from any more. Everything through that store is
      // committed; advance past it and let the next pass re-resolve the block, which is where the
      // page epochs actually get rechecked. Dropping the hint matters -- it points at this entry,
      // which is exactly the one that may now be stale.
      std::uint64_t completed_bytes = 0;
      for (std::size_t i = 0; i < run_result.instructions_completed; ++i) completed_bytes += entry.instr_lengths[i];
      state.rip = rip + completed_bytes;
      hint_source = nullptr;
      continue;
    }

    if (run_result.instructions_completed < entry.instructions_covered) {
      // A memory operand -- including a CALL's push or a RET's pop -- faulted partway through.
      // rip is left at the faulting instruction (matches Executor::step_impl, which only advances
      // rip on the success path), and every earlier instruction's effects, including any flag
      // write, are already committed. True regardless of whether this block ends in a branch: a
      // fault here means the branch itself never got far enough to touch state.rip.
      std::uint64_t completed_bytes = 0;
      for (std::size_t i = 0; i < run_result.instructions_completed; ++i) completed_bytes += entry.instr_lengths[i];
      state.rip = rip + completed_bytes;
      const auto fault_index = run_result.instructions_completed;
      // Compiled code only ever stops on a memory fault, but a callout'd instruction stops with
      // whatever its handler returned -- a #DE out of a register-form DIV, or an opcode that isn't
      // implemented at all. Reporting all of those as a page fault would diverge from the
      // interpreter on the same instruction.
      const auto reason = run_result.stop_reason != seven::StopReason::none
                              ? run_result.stop_reason
                              : memory_fault_reason(run_result.fault_address.value_or(0));
      const seven::ExceptionInfo exception{reason, run_result.fault_address.value_or(0), 0};
      const seven::ExecutionResult fault{reason, static_cast<std::uint64_t>(retired), exception,
                                          entry.instr_codes[fault_index]};
      // The interpreter owns the fault path: its hooks are the embedder's chance to map a page in and
      // ask for the instruction again, and a demand-paging host that recovers transparently under
      // step() used to hard-fault the moment the same instruction ran compiled. It also records the
      // violation and notifies the stop hooks, neither of which happened here before.
      if (!interpreter_.report_external_fault(state, memory, fault, exception.address)) {
        return fault;
      }
      // Bounded the same way step() bounds its own retries: a hook that keeps asking for an
      // instruction that keeps faulting would otherwise spin here forever, since nothing retires.
      if (retired != retired_at_last_fault) {
        retired_at_last_fault = retired;
        fault_retries = 0;
      }
      if (++fault_retries >= seven::Executor::kMaxFaultRetries) {
        return seven::ExecutionResult{seven::StopReason::execution_limit,
                                       static_cast<std::uint64_t>(retired), std::nullopt, std::nullopt};
      }
      hint_source = nullptr;
      continue;
    }

    if (!entry.block.ends_in_branch()) {
      // Pure straight-line completion -- next rip is exactly the sum of every completed
      // instruction's length. A branch-terminated block instead already wrote the correct next rip
      // itself (the taken target, the return address for CALL/RET, or a not-taken Jcc's
      // fallthrough) as its very last action -- trusting that directly, rather than recomputing it
      // here, is what lets a hot loop's back-edge stay inside compiled code across repeated cache
      // hits instead of round-tripping through the interpreter every pass.
      std::uint64_t completed_bytes = 0;
      for (std::size_t i = 0; i < run_result.instructions_completed; ++i) completed_bytes += entry.instr_lengths[i];
      state.rip = rip + completed_bytes;
    }

    hint_source = &entry;
  }

  return seven::ExecutionResult{seven::StopReason::execution_limit, static_cast<std::uint64_t>(retired)};
}

}  // namespace seven_jit
