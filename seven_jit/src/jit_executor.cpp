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

// What the interpreter would have called this fault. seven_core decides purely on whether the
// address is canonical, so the compiled path reaches the same verdict from the address it already
// reports rather than calling every fault a page fault. Canonical means bits 63:47 all equal bit 47.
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

  // BlockCompiler's codegen is long-mode only end to end, and the guest picks the bitness itself:
  // one far jmp or sysret sets state.mode. Most 32-bit forms decline on their own, but the 16/32-bit
  // LOOP/JECXZ family passed every callout gate and got inlined, so a taken branch kept executing
  // what followed. Decline the whole span and let the interpreter, which handles every bitness.
  if (mode != seven::ExecutionMode::long64) {
    stamp_pages();
    return entry;
  }

  // Never build a block out of device memory. The fetch below asks for far more bytes than the block
  // uses, which against an mmio region is one 256-byte device read where the interpreter asks for
  // fifteen, and a clear-on-read register cannot tell a speculative fetch from a real one. The test
  // covers the whole fetch window, since a region starting a few bytes in still shadows the span.
  if (memory.mmio_overlaps(rip, 256)) {
    stamp_pages();
    return entry;
  }

  std::array<std::uint8_t, 256> buffer{};
  // A block decodes out of this one buffer, so its span is at most buffer.size() and straddles at
  // most one page boundary. kMaxPages has to cover that or a block over an unstamped page never sees
  // code written to it, so this keeps the two honest if the buffer grows.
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
    // Partial coverage, so something past the compiled prefix falls back to the interpreter and is
    // not guaranteed to run: the caller's budget could end right after this span returns. Keep the
    // all-flags-live probe, which is still native speed without the elision bonus.
    adopt_probe();
    stamp_pages();
    return entry;
  }

  // Full span compiled, so eliding is safe -- not because the block is atomic (it can fault partway
  // once memory operands are compiled) but because compute_flag_liveness treats fault-capable
  // instructions as reading every flag, so no masked write can lose its cover to a fault.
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
  // Nothing here bounded this on its own; it was safe only because every nested run() is forced onto
  // interpreter_.step(), which seven_core bounds by host stack used. That invariant lives in the
  // other module, so keep a local bound in case a future callout path skips step(). Deliberately the
  // same level count seven_core allows, since the two nest in lockstep.
  if (run_depth_ > seven::Executor::kMaxStepDepth) {
    return seven::ExecutionResult{seven::StopReason::execution_limit, 0};
  }
  // A host callback (MMIO, passthrough) can re-enter run(), and this loop assumes it is the only
  // frame touching cache_. recycle() is the sharp one: re-entered, it frees the executable memory
  // the outer frame is about to return into. Nested calls therefore skip the cache and interpret.
  const bool nested = run_depth_ > 1;
  if (!nested && cache_memory_instance_ != memory.instance_id()) {
    // Freshness compares recorded page epochs against this Memory's, and those counters are
    // per-Memory starting near zero, so a different Memory matches on epoch and runs native code for
    // instructions that are not there.
    cache_.clear();
    cache_memory_instance_ = memory.instance_id();
  }
  // The entry that ran on the previous iteration, whose successor_hints may already know where this
  // rip leads. Reset to nullptr on any path that does not run a compiled block.
  CacheEntry* hint_source = nullptr;

  while (retired < max_instructions) {
    // Checked here and not just inside step(), because eligibility deliberately ignores it: a
    // fully-compiled chained loop would otherwise never route back through step() and would run out
    // the whole budget ignoring a cooperative stop. Falling through reuses step()'s own handling.
    if (nested || interpreter_.stop_requested() || !interpreter_.jit_bypass_eligible(state, memory)) {
      hint_source = nullptr;
      const auto result = interpreter_.step(state, memory);
      if (result.reason != seven::StopReason::none) {
        // step()'s retired count is 0/1 for this one call, so patch it to the whole run()'s total the
        // same way Executor::run() does, to keep the two contracts genuinely identical.
        auto patched = result;
        patched.retired = static_cast<std::uint64_t>(retired);
        return patched;
      }
      ++retired;
      continue;
    }

    // Safe recycle point: the previous block has returned and the next has not been entered, so
    // nothing from the current JitRuntime is on the stack. Doing it here rather than between run()
    // calls is what bounds a guest that never leaves one run(). cache_.size() counts too, since
    // compile_at caches a verdict even when it compiled nothing.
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
    // The block has returned, so no compiled frame is on the stack. An embedder callback that threw
    // had its exception parked rather than unwound through the JIT frame; rethrow it from ordinary
    // C++ so the embedder's try/catch sees what its callback raised.
    if (auto& pending = detail::pending_host_exception()) {
      auto to_rethrow = pending;
      pending = nullptr;
      // A parked exception is fault-shaped: the block stopped at that access with everything before
      // it committed, so rip owes the same advance the fault path below makes and both of run()'s
      // other rip writes sit past this rethrow. Otherwise the embedder catches with rip at the block
      // start and registers past it, and resuming re-executes everything already retired.
      std::uint64_t completed_bytes = 0;
      for (std::size_t i = 0; i < run_result.instructions_completed; ++i) completed_bytes += entry.instr_lengths[i];
      state.rip = rip + completed_bytes;
      std::rethrow_exception(to_rethrow);
    }
    retired += run_result.instructions_completed;

    if (run_result.code_changed) {
      // A store landed on an executable page, so what follows may not be what was compiled.
      // Everything through that store is committed; advance past it and let the next pass re-resolve,
      // which is where the epochs get rechecked. The hint has to go, since it names this entry.
      std::uint64_t completed_bytes = 0;
      for (std::size_t i = 0; i < run_result.instructions_completed; ++i) completed_bytes += entry.instr_lengths[i];
      state.rip = rip + completed_bytes;
      hint_source = nullptr;
      continue;
    }

    if (run_result.instructions_completed < entry.instructions_covered) {
      // A memory operand, a CALL's push or a RET's pop faulted partway through. rip stays on the
      // faulting instruction as step_impl leaves it, with every earlier effect committed. A branch
      // at the end changes nothing: a fault means it never got far enough to touch state.rip.
      std::uint64_t completed_bytes = 0;
      for (std::size_t i = 0; i < run_result.instructions_completed; ++i) completed_bytes += entry.instr_lengths[i];
      state.rip = rip + completed_bytes;
      const auto fault_index = run_result.instructions_completed;
      // Compiled code only stops on a memory fault, but a callout stops with whatever its handler
      // returned, and reporting those as a page fault diverges from the interpreter.
      const auto reason = run_result.stop_reason != seven::StopReason::none
                              ? run_result.stop_reason
                              : memory_fault_reason(run_result.fault_address.value_or(0));
      const seven::ExceptionInfo exception{reason, run_result.fault_address.value_or(0), 0};
      const seven::ExecutionResult fault{reason, static_cast<std::uint64_t>(retired), exception,
                                          entry.instr_codes[fault_index]};
      // The interpreter owns the fault path: its hooks are the embedder's chance to map a page in and
      // retry, and it records the violation and notifies the stop hooks.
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
      // Straight-line completion, so the next rip is the sum of the completed lengths. A
      // branch-terminated block wrote the correct rip itself as its last action, and trusting that
      // is what keeps a hot loop's back-edge inside compiled code across cache hits.
      std::uint64_t completed_bytes = 0;
      for (std::size_t i = 0; i < run_result.instructions_completed; ++i) completed_bytes += entry.instr_lengths[i];
      state.rip = rip + completed_bytes;
    }

    hint_source = &entry;
  }

  return seven::ExecutionResult{seven::StopReason::execution_limit, static_cast<std::uint64_t>(retired)};
}

}  // namespace seven_jit
