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

JitExecutor::CacheEntry JitExecutor::compile_at(std::uint64_t rip, seven::Memory& memory,
                                                 seven::ExecutionMode mode) {
  CacheEntry entry;
  entry.generation = memory.code_epoch();

  std::array<std::uint8_t, 256> buffer{};
  std::size_t usable = 0;
  for (const std::size_t size : {std::size_t{256}, std::size_t{128}, std::size_t{64}, std::size_t{32}, std::size_t{16}, std::size_t{8}}) {
    if (memory.read(rip, buffer.data(), size, seven::MemoryAccessKind::instruction_fetch)) {
      usable = size;
      break;
    }
  }
  if (usable == 0) return entry;  // fetch failed -- instructions_covered stays 0, step() will surface the fault

  iced_x86::Decoder decoder(seven::decoder_bitness(mode), std::span<const std::uint8_t>(buffer.data(), usable), rip,
                             iced_x86::DecoderOptions::NO_INVALID_CHECK);
  std::vector<iced_x86::Instruction> instrs;
  for (std::size_t i = 0; i < kMaxLiftLength; ++i) {
    const auto decoded = decoder.decode();
    if (!decoded.has_value()) break;
    instrs.push_back(*decoded);
  }
  if (instrs.empty()) return entry;

  std::vector<const iced_x86::Instruction*> instr_ptrs;
  instr_ptrs.reserve(instrs.size());
  for (const auto& instr : instrs) instr_ptrs.push_back(&instr);

  // Pass 1: how much of this span is compilable at all, independent of any flag-elision decision
  // (all-zero masks -- compute every flag).
  const std::vector<std::uint64_t> zero_masks(instrs.size(), 0);
  auto probe = compiler_.compile(instr_ptrs, zero_masks);
  if (!probe.has_value()) return entry;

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
    return entry;
  }

  // Full span compiled -- safe to elide. The whole thing runs as one atomic native call (no
  // memory operands, no faults, nothing that can be interrupted mid-way in this instruction
  // subset), so a masked write's covering instruction is always part of the same call.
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
    return entry;
  }

  entry.byte_length = 0;
  for (const auto& instr : instrs) entry.byte_length += instr.length();
  entry.instructions_covered = instrs.size();
  fill_lengths_and_codes(instrs.size());
  entry.block = std::move(*compiled);
  return entry;
}

seven::ExecutionResult JitExecutor::run(seven::CpuState& state, seven::Memory& memory, std::size_t max_instructions) {
  std::size_t retired = 0;
  while (retired < max_instructions) {
    if (!interpreter_.jit_bypass_eligible(state, memory)) {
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

    const auto rip = state.rip;
    auto it = cache_.find(rip);
    if (it == cache_.end() || it->second.generation != memory.code_epoch()) {
      it = cache_.insert_or_assign(rip, compile_at(rip, memory, state.mode)).first;
    }

    if (it->second.instructions_covered == 0 || retired + it->second.instructions_covered > max_instructions) {
      const auto result = interpreter_.step(state, memory);
      if (result.reason != seven::StopReason::none) {
        auto patched = result;
        patched.retired = static_cast<std::uint64_t>(retired);
        return patched;
      }
      ++retired;
      continue;
    }

    const auto run_result = it->second.block.run(state, memory);
    retired += run_result.instructions_completed;

    if (run_result.instructions_completed < it->second.instructions_covered) {
      // A memory operand -- including a CALL's push or a RET's pop -- faulted partway through.
      // rip is left at the faulting instruction (matches Executor::step_impl, which only advances
      // rip on the success path), and every earlier instruction's effects, including any flag
      // write, are already committed. True regardless of whether this block ends in a branch: a
      // fault here means the branch itself never got far enough to touch state.rip.
      std::uint64_t completed_bytes = 0;
      for (std::size_t i = 0; i < run_result.instructions_completed; ++i) completed_bytes += it->second.instr_lengths[i];
      state.rip = rip + completed_bytes;
      const auto fault_index = run_result.instructions_completed;
      const seven::ExceptionInfo exception{seven::StopReason::page_fault, run_result.fault_address.value_or(0), 0};
      return seven::ExecutionResult{seven::StopReason::page_fault, static_cast<std::uint64_t>(retired), exception,
                                     it->second.instr_codes[fault_index]};
    }

    if (!it->second.block.ends_in_branch()) {
      // Pure straight-line completion -- next rip is exactly the sum of every completed
      // instruction's length. A branch-terminated block instead already wrote the correct next rip
      // itself (the taken target, the return address for CALL/RET, or a not-taken Jcc's
      // fallthrough) as its very last action -- trusting that directly, rather than recomputing it
      // here, is what lets a hot loop's back-edge stay inside compiled code across repeated cache
      // hits instead of round-tripping through the interpreter every pass.
      std::uint64_t completed_bytes = 0;
      for (std::size_t i = 0; i < run_result.instructions_completed; ++i) completed_bytes += it->second.instr_lengths[i];
      state.rip = rip + completed_bytes;
    }
  }

  return seven::ExecutionResult{seven::StopReason::execution_limit, static_cast<std::uint64_t>(retired)};
}

}  // namespace seven_jit
