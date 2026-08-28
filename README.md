# seven-jit

A JIT execution engine built on top of [seven-emulator](https://github.com/binsnake/seven-emulator)'s `seven_core`. It lives in its own repository rather than as a build flag inside seven-emulator: there's no INTERPRET/JIT switch here, seven-jit is the JIT path, full stop. If you want the plain interpreter, use seven-emulator directly.

`seven_jit::BlockCompiler` compiles a supported run of decoded x86-64 instructions straight to native machine code via [asmjit](https://github.com/asmjit/asmjit), running the real hardware instruction and copying live EFLAGS bits out afterward instead of reimplementing flag semantics. `seven_jit::JitExecutor` wraps that in a `rip`-keyed, page-granular self-modifying-code-aware dispatch loop with full interpreter fallback for anything the compiler doesn't cover, so hook and trap fidelity never change, only throughput on the covered subset does.

## Building

**Requirements:**
- CMake 3.24+
- C++23 compiler (this has really only been exercised on MSVC)
- Ninja

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j4
```

`build.bat` does the same after loading the MSVC dev environment through `vcvars64.bat`. `CMAKE_BUILD_TYPE` doesn't reliably default the same way across reconfigures on every machine, so pass it explicitly rather than relying on a default.

**CMake options:**

| Option | Default | Description |
|-|-|-|
| `SEVEN_SIMD_PROFILE` | `AVX512` | SIMD register width for the underlying interpreter: `AVX` (128-bit), `AVX2` (256-bit), `AVX512` (512-bit) |
| `SEVEN_ENABLE_LTO` | `ON` | Enable link-time optimization |
| `SEVEN_ENABLE_WARNINGS_AS_ERRORS` | `OFF` | Treat warnings as errors for new targets |
| `SEVEN_GUARDED_PAGES` | `OFF` | End every guest page against an unmapped page, so an access that runs past the end of one faults instead of landing in live heap. For tests and fuzzing: it costs a page of address space and a `VirtualAlloc` per mapped guest page, and it's the one check that covers JIT-emitted accesses, which no sanitizer instruments. |

Dependencies (googletest, asmjit, berkeley-softfloat-3) are fetched automatically via CMake's `FetchContent`. `seven_core` and the vendored `iced_x86` decoder come from the `vendor/seven-emulator` git submodule, not a copy.

## Library API

The primary targets are:
- **`seven_jit`** -- `BlockCompiler` and `JitExecutor`, this repo's own code
- **`seven_core`** -- the interpreter and CPU/memory model, from the seven-emulator submodule
- **`iced_x86`** -- the bundled x86 decoder, linked transitively

### Quick start

```cpp
#include "seven/memory.hpp"
#include "seven/types.hpp"
#include "seven_jit/jit_executor.hpp"

// MOV RAX, 5 / ADD RAX, 1
std::vector<std::uint8_t> code = {
    0x48, 0xB8, 0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x48, 0x83, 0xC0, 0x01
};

seven::CpuState state{};
state.mode = seven::ExecutionMode::long64;
state.rip  = 0x1000;
state.gpr[4] = 0x2000; // RSP

seven::Memory memory;
memory.map(0x1000, code.size() + 0x100);
memory.map(0x2000, 0x1000); // stack
memory.write(0x1000, code.data(), code.size());

seven_jit::JitExecutor jit;
auto result = jit.run(state, memory, /*max_instructions=*/2);
// state.gpr[0] == 6 (RAX)
```

`JitExecutor::run` has the exact same signature and contract as `seven::Executor::run`, so it drops in wherever the plain interpreter was being called. In this example, `MOV RAX, 5` doesn't have native codegen (see below) but is safe to call out to the interpreter's own handler for, so the whole two-instruction block still ends up compiled and cached as a single native call; only a `mov`+`add` boundary in the middle actually goes through `dispatch_handler`.

### What actually gets compiled

| Category | Native codegen | Notes |
|-|-|-|
| ADD, OR, ADC, SBB, AND, SUB, XOR, CMP | Yes | register, immediate, or memory operand; 32- and 64-bit widths |
| SHL, SHR, SAR, ROL, ROR | Yes | shift-by-1 or shift-by-imm8, register destination only |
| Memory addressing | Yes | base+disp32, SIB (base+index\*scale+disp32), RIP-relative |
| JMP, Jcc, CALL, RET (direct) | Yes | rel8/rel32 near forms only, no far forms |
| JMP, CALL (indirect) | Yes | register or memory target |
| Anything else that's safe to call out | Routed through the interpreter's own handler, inline | not natively codegen'd, but doesn't stop the rest of the block from staying compiled -- excluded if it can fault, changes control flow, touches a vector register, or needs trap-hook dispatch |
| SIMD, JECXZ/LOOP, far/privileged instructions | No | falls back to the plain interpreter one instruction at a time |

`BlockCompiler` only targets long (64-bit) mode. Code running in compatibility or real mode always falls back to the interpreter; `seven::Executor` itself (reachable via `JitExecutor::interpreter()`) still handles all three modes exactly as seven-emulator does.

### Stop reasons, hooks, statistics, CPU state

Identical to seven-emulator, since seven-jit is built on the same `seven_core`, not a fork of it. `JitExecutor::interpreter()` returns the underlying `seven::Executor` for registering hooks, reading statistics, or anything else that operates below the JIT layer. When instruction, code, execution, or memory-access hooks are registered, or the trap flag is set, or a hardware breakpoint is active, `JitExecutor` skips native execution entirely for that step and falls back to the interpreter, so hook fidelity never silently changes just because a block happens to be cached.

See seven-emulator's own README for the full `StopReason` enum, hook registration API, and `CpuState` layout; none of it changed getting here.

## Benchmarks

```sh
build/seven_benchmarks.exe
```

`benchmarks/` has ten scenarios comparing `JitExecutor` against the plain interpreter: a register-only ALU chain, a shift/rotate chain, each of the three memory addressing modes, a direct branch loop, an indirect branch loop, a CALL/RET round trip, the callout bridge's payoff, and a mixed workload meant to be closer to a real function body than the other nine narrow ones. Every benchmark verifies its own correctness (JIT output checked bit-for-bit against the interpreter) before its timing numbers are printed -- a benchmark that doesn't match is reported as a failure, not a number.

## Testing

```sh
build/seven_tests.exe
build/seven_bmi2_tests.exe
```

Anything JIT-related is tested differentially: compile a byte sequence, run it through `JitExecutor`, run the same bytes through the plain interpreter, and check that general-purpose registers and rflags come out bit-identical. Hand-deriving expected values for raw machine code is asking for a mistake, so the tests don't do that.

## Repository layout

- `vendor/seven-emulator/` -- git submodule, the actual home of `seven_core` and the vendored `iced_x86` decoder. seven-jit carries zero diffs against it; anything that needs to change there goes through a branch and PR on seven-emulator first, then this pointer bumps.
- `seven_jit/include/seven_jit/`, `seven_jit/src/` -- `BlockCompiler` and `JitExecutor`.
- `benchmarks/` -- the ten interpreter-vs-JIT scenarios above.
- `tests/` -- `seven_tests` (interpreter + JIT correctness, differential) and `seven_bmi2_tests` (BMI2 handler coverage).
- `sogen_backend/` -- an adapter exposing the same `Executor`/`CpuState`/`Memory` shape sogen-style consumers already expect, so retargeting from seven-emulator to seven-jit is a relink, not a rewrite.
- `examples/` -- a plain-interpreter CLI tool (`seven_example`), the same one seven-emulator ships; not JIT-aware, useful for quick manual decode/execute checks.

## Dependencies

| Dependency | Source |
|-|-|
| [seven-emulator](https://github.com/binsnake/seven-emulator) | git submodule, `vendor/seven-emulator/` |
| [asmjit](https://github.com/asmjit/asmjit) | Fetched by CMake |
| [Berkeley SoftFloat-3](https://github.com/ucb-bar/berkeley-softfloat-3) | Fetched by CMake if absent |
| [Google Test 1.14](https://github.com/google/googletest) | Fetched by CMake if absent |
