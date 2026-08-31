#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

#include <iced_x86/instruction.hpp>

#include "seven/executor.hpp"
#include "seven/memory.hpp"
#include "seven/types.hpp"

#include "seven_jit/block_compiler.hpp"

namespace seven_jit {

// Wraps a seven::Executor with a native-codegen fast path, compiling once per rip. Anything not
// covered, plus hooks, the trap flag or a breakpoint, falls back to step(), so only throughput
// changes. Flag elision needs an entry to compile its entire span, since a prefix's cover could be
// a fallback instruction the budget never reaches.
//
// Threading: one JitExecutor, CpuState and Memory per thread. Nothing is synchronised and nothing
// checks; two threads in run() tears the cache and lets recycle() free memory the other is in.
class JitExecutor {
 public:
  JitExecutor();

  // Same contract as seven::Executor::run(): executes forward from state.rip until
  // max_instructions retire or a stop condition is hit, returning why it stopped.
  [[nodiscard]] seven::ExecutionResult run(seven::CpuState& state, seven::Memory& memory,
                                            std::size_t max_instructions);

  [[nodiscard]] seven::Executor& interpreter() noexcept { return interpreter_; }
  [[nodiscard]] const seven::Executor& interpreter() const noexcept { return interpreter_; }

  // Number of (rip-keyed) cache entries currently held -- diagnostics/tests only.
  [[nodiscard]] std::size_t cache_size() const noexcept { return cache_.size(); }
  // Number of compile_at() calls made so far -- diagnostics/tests only, for telling "cache reused"
  // apart from "recompiled but happened to produce the same behavior."
  [[nodiscard]] std::size_t compile_count() const noexcept { return compile_count_; }
  // How often run() resolved the next entry from a successor hint instead of cache_.find().
  // Diagnostics only: correct output cannot distinguish a hint hit from a hashmap lookup.
  [[nodiscard]] std::size_t hint_hit_count() const noexcept { return hint_hits_; }
  // How often a compiled block was actually entered. compile_count() cannot answer this, since run()
  // compiles before checking the block against the remaining budget and a declined block still
  // counts as a compile.
  [[nodiscard]] std::size_t blocks_run_count() const noexcept { return blocks_run_; }

  // Frees every compiled block at once by dropping the cache and the JitRuntime together. Requires
  // no compiled block from this executor on the call stack, which outside run() and the top of
  // run()'s own loop both satisfy.
  void recycle() {
    // Deferred rather than refused while a run() frame is live, since a device model calling this
    // from an MMIO callback would free the memory the calling block returns into. The outermost
    // dispatch loop picks the pending flag up where nothing is executing.
    if (run_depth_ != 0) {
      recycle_pending_ = true;
      return;
    }
    recycle_now();
  }

  // How many emitted blocks run() accumulates before recycling, since a guest rewriting its own code
  // would otherwise leak without bound. Costs recompilation, never correctness; 0 disables.
  void set_recycle_threshold(std::size_t compiles) noexcept { recycle_threshold_ = compiles; }
  [[nodiscard]] std::size_t recycle_threshold() const noexcept { return recycle_threshold_; }
  // Number of automatic recycles run() has performed -- diagnostics/tests only.
  [[nodiscard]] std::size_t auto_recycle_count() const noexcept { return auto_recycles_; }

 private:
  struct CacheEntry {
    // Page-granular replacement for one global generation counter: every page this span could depend
    // on, paired with its epoch at compile time. compile_at() fetches at most 256 bytes, so a span
    // straddles at most one boundary and 2 slots always suffice.
    static constexpr std::size_t kMaxPages = 2;
    std::array<std::pair<std::uint64_t, std::uint64_t>, kMaxPages> page_epochs{};
    std::size_t page_epoch_count = 0;

    // The bitness the span was decoded at. The cache is keyed on rip alone and the same bytes decode
    // differently per mode, which the page epochs above cannot notice since memory did not change.
    seven::ExecutionMode mode = seven::ExecutionMode::long64;

    std::size_t byte_length = 0;
    // 0 means "known uncompilable at this generation" -- skip straight to the interpreter without
    // re-attempting compilation until the generation changes (e.g. self-modifying code rewrites
    // this address into something compilable).
    std::size_t instructions_covered = 0;
    CompiledBlock block;
    // Parallel to instructions_covered: a fault partway through a block means rip advances by the
    // completed instructions' bytes only, and the report needs the failing instruction's own Code.
    std::vector<std::uint32_t> instr_lengths;
    std::vector<iced_x86::Code> instr_codes;

    // Block chaining: remembers recent successors so the loop can skip cache_.find() on a repeat
    // transition. 2 slots covers a deterministic successor and a Jcc's two. `entry` points into
    // cache_, which is safe because nothing erases and a recompile reassigns in place.
    struct SuccessorHint {
      std::uint64_t rip = 0;
      CacheEntry* entry = nullptr;
      bool valid = false;
    };
    std::array<SuccessorHint, 2> successor_hints{};

    void record_successor(std::uint64_t successor_rip, CacheEntry* successor_entry) {
      for (auto& hint : successor_hints) {
        if (hint.valid && hint.rip == successor_rip) {
          hint.entry = successor_entry;
          return;
        }
      }
      for (auto& hint : successor_hints) {
        if (!hint.valid) {
          hint = {successor_rip, successor_entry, true};
          return;
        }
      }
      successor_hints[0] = {successor_rip, successor_entry, true};
    }
  };

  [[nodiscard]] CacheEntry compile_at(std::uint64_t rip, seven::Memory& memory, seven::ExecutionMode mode);
  [[nodiscard]] static bool cache_entry_stale(const CacheEntry& entry, const seven::Memory& memory,
                                              seven::ExecutionMode mode) noexcept;

  seven::Executor interpreter_;
  BlockCompiler compiler_;
  std::unordered_map<std::uint64_t, CacheEntry> cache_;
  std::size_t compile_count_ = 0;
  std::size_t hint_hits_ = 0;
  std::size_t blocks_run_ = 0;
  // Sized so an ordinary working set never trips it, while a self-modifying loop recompiling the
  // same few addresses reaches it quickly and bounds its own executable-memory growth.
  static constexpr std::size_t kDefaultRecycleThreshold = 65536;
  std::size_t recycle_threshold_ = kDefaultRecycleThreshold;
  std::size_t auto_recycles_ = 0;
  // How many run() frames are on the stack. Only ever above one when a host callback invoked from
  // inside a compiled block calls back in -- see run().
  std::size_t run_depth_ = 0;
  bool recycle_pending_ = false;
  // The actual reclamation. run()'s dispatch loop calls this directly because the top of that loop
  // IS the safe point -- the public recycle() above cannot tell a caller sitting there apart from a
  // device callback several frames inside a compiled block, so it defers whenever run() is live.
  void recycle_now() {
    cache_.clear();
    compiler_.reset();
    recycle_pending_ = false;
  }
  // Which Memory the block cache was compiled from -- see run(). 0 is never a real instance id.
  std::uint64_t cache_memory_instance_ = 0;
};

}  // namespace seven_jit
