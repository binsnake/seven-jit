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

// Wraps a seven::Executor and adds a native-codegen fast path on top: for spans of instructions
// BlockCompiler can cover, lifts+compiles once per rip and reruns the compiled native code
// directly on later visits, instead of going back through the interpreter every time. A write to
// any page the compiled span covers (Memory::page_code_epoch(), not the whole-cache-global
// code_epoch()) invalidates just that entry -- a self-modifying write elsewhere in the program
// doesn't recompile blocks it never touched. Everything BlockCompiler can't cover -- unsupported
// instructions, hooks registered,
// the trap flag set, an active hardware breakpoint -- falls back to seven::Executor::step() one
// instruction at a time, so hook/trap fidelity and correctness always match the plain interpreter;
// only throughput on the covered subset changes.
//
// Flag-write elision (reusing Phase 1's compute_flag_liveness, see BlockCompiler) is only ever
// used for a cache entry that compiles its ENTIRE decoded/lifted span, never a partial one. A
// masked write is only sound if the later instruction that "covers" it is guaranteed to actually
// run before anything external observes rflags -- when the whole span compiles, that guarantee
// holds for anything that can't fault (register/immediate ALU and shift/rotate ops), because the
// compiled function runs those to completion atomically. A memory-operand instruction CAN fault
// partway through, but compute_flag_liveness already treats any fault-capable instruction as
// reading every flag (see its can_fault() classifier) -- that forces every earlier write in the
// same span to stay live across it, so a fault can never strand an elided write whose cover never
// ran. When only a PREFIX compiles (something later in the span isn't supported at all), the
// compiler is asked to compile that prefix again with no elision at all -- otherwise a masked
// write's cover could be an interpreter-fallback instruction that never gets a chance to run if
// the caller's instruction budget happens to run out right after the compiled prefix, the same
// soundness gap Phase 1 hit for the plain interpreter.
//
// A compiled block that ends in a direct near JMP/Jcc/CALL/RET (see BlockCompiler) writes the
// correct next state.rip itself as its last action -- run() trusts that directly instead of
// summing instruction lengths (CompiledBlock::ends_in_branch()) whenever the block fully
// completes. This is what lets a hot loop's back edge land back on an already-cached compiled
// block on the very next cache lookup, staying in native code across iterations instead of
// dropping to the interpreter for the branch every single pass.
// THREADING: one JitExecutor, one thread at a time, and the same goes for the CpuState and Memory
// handed to run(). Nothing here is synchronised and nothing checks -- run_depth_, recycle_pending_,
// cache_ and the compiler are plain members, and Memory's own lookup caches are mutable and written
// even on a const read. Two threads in run() on one executor is not a slow path, it is a torn
// unordered_map and a recycle() whose "is a block executing?" guard fails open, freeing the
// executable memory the other thread is running out of. Handing an executor between threads
// sequentially is fine as long as the handoff itself is synchronised; there is deliberately no
// owning-thread assertion, because that is a legitimate pattern.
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

  // Bulk-reclaims every previously compiled block's executable memory at once, by dropping every
  // cache entry (and therefore every CompiledBlock's reference to the current BlockCompiler's
  // JitRuntime) and replacing that JitRuntime with a fresh one in the same call -- once both drop
  // their references together, the old runtime is destroyed via ordinary C++ destruction and frees
  // all its memory in one shot. This exists as a safe alternative to releasing individual compiled
  // functions one at a time (see block_compiler.cpp's RuntimeKeepalive comment for why that path is
  // currently disabled): freeing a whole allocator between calls, when nothing from it is
  // executing, never risks a fault occurring while a frame from that allocator is on the call
  // stack, so it doesn't depend on JIT-generated code having proper unwind info at all. Only safe
  // to call between run() calls -- never while this JitExecutor might have a compiled block from it
  // still executing. The precise precondition is "no compiled block from this executor is anywhere
  // on the call stack"; being outside a run() call is the easy way to satisfy that, but so is the
  // top of run()'s own dispatch loop, where the previous iteration's block has already returned and
  // the next has not been entered. run()'s automatic recycle relies on exactly that.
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

  // How many emitted blocks run() may accumulate before recycling on its own. A guest that rewrites
  // its own code in a loop recompiles the same address forever, and every one of those compiles
  // keeps its executable memory for the JitRuntime's whole lifetime (releasing them individually is
  // disabled -- see block_compiler.cpp's RuntimeKeepalive comment), so without a policy here that
  // growth is unbounded and entirely guest-driven. Recycling costs recompilation, never
  // correctness. 0 disables it, which only makes sense if the caller bounds the leak another way.
  // Counted against BlockCompiler::blocks_emitted rather than against compile_at() calls: compiling
  // a fully covered span runs the compiler twice (a probe with no flags elided, then the real one),
  // so counting requests let through twice the executable memory the threshold names.
  // Also caps how many cache entries run() may hold, since compile_at caches a verdict even when
  // it compiled nothing.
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

    // Block chaining: a small direct-mapped cache of "the last rip(s) this entry transitioned to,
    // and which cache_ entry that resolved to" -- lets run()'s loop skip cache_.find() entirely on
    // a repeat transition (a hot loop's back edge, a hot call/return pair) instead of hashing rip
    // again every single pass. 2 slots covers the two shapes that matter: a straight-line/JMP/CALL
    // block always has exactly one deterministic successor (only ever fills one slot); a Jcc block
    // has exactly two (taken and not-taken). RET/indirect branches can have more than 2 distinct
    // targets over time -- this just thrashes gracefully back to the slow path for those, never
    // incorrectly.
    //
    // `entry` is a raw pointer into `cache_` itself. This is safe for the entry's full lifetime: a
    // std::unordered_map only invalidates pointers/references to an element on ERASURE (never on
    // insertion, rehashing, or reassigning an existing key's value), and JitExecutor never erases
    // from cache_ -- a recompile just reassigns the SAME object in place via insert_or_assign. So
    // `entry` always still points at "whatever is currently cached for that rip," and calling
    // cache_entry_stale() on it after following the hint is exactly as sound as looking it up fresh
    // -- the staleness check is identical either way, only the lookup itself is skipped.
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
