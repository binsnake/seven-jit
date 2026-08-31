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

// Wraps a seven::Executor with a native-codegen fast path, compiling once per rip and reusing the
// result. Anything not covered, plus hooks, the trap flag or an active breakpoint, falls back to
// step(), so only throughput changes. Flag elision needs an entry to compile its ENTIRE span, since
// a prefix's cover could be a fallback instruction the budget never reaches.
//
// THREADING: one JitExecutor, CpuState and Memory per thread; nothing is synchronised and nothing
// checks. Two threads in run() tears the cache and lets recycle() free memory the other is running
// out of. Sequential handoff is fine if the handoff itself is synchronised.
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
  // Number of times run()'s loop resolved the next entry via a linked-successor hint instead of a
  // fresh cache_.find() -- diagnostics/tests only, the same kind of behavioral oracle compile_count()
  // is: correct output alone can't distinguish "used the hint" from "fell back to the hashmap and
  // got the same answer anyway."
  [[nodiscard]] std::size_t hint_hit_count() const noexcept { return hint_hits_; }
  // Number of times a compiled block was actually entered -- diagnostics/tests only. compile_count()
  // cannot answer this: run() compiles before it checks whether the block fits the caller's
  // remaining budget, so a block that was built and then declined still counts as a compile. A
  // caller that wants to be sure it is exercising the JIT and not the interpreter has to watch this.
  [[nodiscard]] std::size_t blocks_run_count() const noexcept { return blocks_run_; }

  // Frees every compiled block at once by dropping the cache and the JitRuntime together, which is
  // the safe alternative to releasing individual functions (see RuntimeKeepalive). Precondition is
  // that no compiled block from this executor is on the call stack -- being outside run() satisfies
  // it, and so does the top of run()'s own loop, which is where the automatic recycle fires.
  void recycle() {
    // Deferred rather than refused when a run() frame is live: the precondition below is real, and
    // a host device model that calls this from an MMIO callback would otherwise free the executable
    // memory the compiled block making that call is going to return into. run()'s own automatic
    // recycle used to have exactly that bug via re-entrancy. The outermost dispatch loop picks the
    // pending flag up at the one point where nothing is executing.
    if (run_depth_ != 0) {
      recycle_pending_ = true;
      return;
    }
    recycle_now();
  }

  // How many emitted blocks run() accumulates before recycling itself, since a guest rewriting its
  // own code in a loop would otherwise leak without bound. Costs recompilation, never correctness;
  // 0 disables. Counted against blocks_emitted, not compile_at() calls, because a fully covered
  // span compiles twice.
  void set_recycle_threshold(std::size_t compiles) noexcept { recycle_threshold_ = compiles; }
  [[nodiscard]] std::size_t recycle_threshold() const noexcept { return recycle_threshold_; }
  // Number of automatic recycles run() has performed -- diagnostics/tests only.
  [[nodiscard]] std::size_t auto_recycle_count() const noexcept { return auto_recycles_; }

 private:
  struct CacheEntry {
    // Page-granular replacement for a single global generation counter: every page this entry's
    // compiled/probed span could depend on, paired with Memory::page_code_epoch() at compile time.
    // compile_at() only ever fetches up to 256 bytes into its decode buffer, and that's smaller
    // than a page, so a span can straddle at most one page boundary -- 2 slots is always enough.
    static constexpr std::size_t kMaxPages = 2;
    std::array<std::pair<std::uint64_t, std::uint64_t>, kMaxPages> page_epochs{};
    std::size_t page_epoch_count = 0;

    // The bitness the span was decoded at. The cache is keyed on rip alone, and the same bytes
    // decode to different instructions at different bitness, so an entry compiled in one mode
    // must not be reused in another -- nothing about the guest's memory changed, so the page
    // epochs above cannot notice on their own.
    seven::ExecutionMode mode = seven::ExecutionMode::long64;

    std::size_t byte_length = 0;
    // 0 means "known uncompilable at this generation" -- skip straight to the interpreter without
    // re-attempting compilation until the generation changes (e.g. self-modifying code rewrites
    // this address into something compilable).
    std::size_t instructions_covered = 0;
    CompiledBlock block;
    // Parallel to instructions_covered -- needed because a memory-operand instruction can now
    // fault partway through a compiled block, so rip has to advance by exactly the completed
    // instructions' bytes (not the whole block's), and a fault needs the failing instruction's own
    // Code for ExecutionResult.code, matching what the interpreter would report.
    std::vector<std::uint32_t> instr_lengths;
    std::vector<iced_x86::Code> instr_codes;

    // Block chaining: remembers this entry's recent successors so the loop can skip cache_.find()
    // on a repeat transition. 2 slots covers a deterministic successor and a Jcc's two; anything
    // with more targets just thrashes back to the slow path.
    //
    // `entry` points into cache_, which is safe because unordered_map only invalidates on erasure
    // and this never erases -- a recompile reassigns the same object in place.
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
  // Sized so an ordinary working set never trips it -- a program compiles each block once, and a
  // legitimate 64k-block working set is far past anything this runs -- while a self-modifying loop,
  // which recompiles the same handful of addresses without ever growing the cache, reaches it
  // quickly and bounds its own executable-memory growth.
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
