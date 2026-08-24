#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include <iced_x86/instruction.hpp>

#include "seven/executor.hpp"
#include "seven/memory.hpp"
#include "seven/types.hpp"

#include "seven_jit/block_compiler.hpp"

namespace seven_jit {

// Wraps a seven::Executor and adds a native-codegen fast path on top: for spans of instructions
// BlockCompiler can cover, lifts+compiles once per (rip, memory.code_epoch()) and reruns the
// compiled native code directly on later visits, instead of going back through the interpreter
// every time. Everything BlockCompiler can't cover -- unsupported instructions, hooks registered,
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

 private:
  struct CacheEntry {
    std::uint64_t generation = 0;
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
  };

  [[nodiscard]] CacheEntry compile_at(std::uint64_t rip, seven::Memory& memory, seven::ExecutionMode mode);

  seven::Executor interpreter_;
  BlockCompiler compiler_;
  std::unordered_map<std::uint64_t, CacheEntry> cache_;
};

}  // namespace seven_jit
