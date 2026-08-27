#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <asmjit/x86.h>

// Windows x64 SEH unwind registration for the functions BlockCompiler emits. Pulled out of the
// compiler itself because none of it is about codegen: it is entirely about making a compiled
// frame walkable by the OS, and the reasoning behind the chunking is long enough to bury the
// emitter it used to sit next to.
namespace seven_jit::detail {

// Growable-function-table declarations. Present in <winnt.h> on recent SDKs but guarded behind
// version checks that don't reliably match the toolchain this builds with -- declared explicitly
// and resolved against ntdll.lib instead, same approach the verification diagnostics used.
extern "C" {
NTSYSAPI DWORD NTAPI RtlAddGrowableFunctionTable(PVOID* dynamic_table, PRUNTIME_FUNCTION function_table,
                                                  DWORD entry_count, DWORD maximum_entry_count,
                                                  ULONG_PTR range_base, ULONG_PTR range_end);
NTSYSAPI VOID NTAPI RtlGrowFunctionTable(PVOID dynamic_table, DWORD new_entry_count);
NTSYSAPI VOID NTAPI RtlDeleteGrowableFunctionTable(PVOID dynamic_table);
}

// Windows x64 SEH unwind info for BlockCompiler's compiled functions. Every compiled function emits
// the exact same fixed prologue/epilogue (push rbx; push rsi; push rdi; push r12; sub rsp,56 ...
// add rsp,56; pop r12; pop rdi; pop rsi; pop rbx; ret -- see the prologue/epilogue emission just
// below this namespace), so one 16-byte UNWIND_INFO blob describes every one of them; only each
// function's own RUNTIME_FUNCTION entry (BeginAddress/EndAddress/UnwindInfoAddress, all RVAs) is
// specific to that function.
//
// Registered via RtlAddGrowableFunctionTable/RtlGrowFunctionTable (Win8+) rather than one
// RtlAddFunctionTable call per compiled function. Both AddFunctionTable and its Delete counterpart
// take a process-wide EXCLUSIVE lock, and every stack walk takes it shared -- calling that per
// function would mean taking it on every single fuzzer iteration, which lands directly on top of
// this project's own watchdog thread (run_watchdog in seven-fuzzer's main.cpp), which suspends a
// hung worker and walks its stack to write a minidump. A thread suspended while holding that lock,
// with another thread blocked on it via a stack walk, is a real, previously-reported deadlock shape
// (Mozilla bug 1263595), not a hypothetical one. RtlGrowFunctionTable takes no such lock per call in
// practice (measured at a small fraction of a microsecond), so growing an existing table's entry
// count on every compile is cheap; only opening a NEW table takes the expensive, lock-holding path,
// and that only happens once per chunk (see below), not once per function.
//
// asmjit's JitAllocator doesn't expose its own underlying block boundaries (VirtualAlloc'd regions),
// so this deliberately doesn't try to track them. Instead each "chunk" is an address-space window
// THIS class picks for itself the first time a compiled function doesn't fit in the current chunk
// (out of range, or the entry-count cap reached), sized generously relative to how small a compiled
// function actually is. Every RUNTIME_FUNCTION entry only ever describes an address range asmjit
// itself returned from add() -- a chunk window ending up larger than what's actually used, or a real
// asmjit block spanning more than one chunk, is harmless; it just means more chunks than strictly
// necessary, never an incorrectly-described one.
//
// Verified end to end before landing this (not just reasoned about): a standalone repro matching
// this exact prologue/epilogue, with no unwind info registered, reliably crashes the WHOLE PROCESS
// past every layer of exception handling -- including an outer SEH __except that should catch
// almost anything -- when a real hardware fault occurs three frames under the compiled code, with
// the same _set_se_translator + try/catch shape seven-fuzzer's workers use. With this exact
// registration scheme in place, the same repro catches cleanly and runs the intervening frame's own
// destructor every time, deterministically, across repeated runs.
//
// kRegistrationEnabled is false. The mechanism above is correct in isolation -- proven, not assumed
// -- but actually registering it measurably made seven-fuzzer's --jit lane WORSE, not better, on a
// real 300-seed sweep (5000 iterations/seed, seed 0xC0FFEE): crash rate rose from a ~69-71% baseline
// (two runs, pre-fix) to ~75-77% (two runs, registration enabled), and the watchdog-hang rate rose
// from a steady ~0.3% to 2% then 3.7% across successive runs -- a growing trend, not noise. Isolated
// by re-running with the wrapper class fully in place but register_unwind() never called: crash rate
// dropped back to 63%, hang rate back to 0.3%, matching the pre-fix baseline (if anything slightly
// better). That rules out the extra function-call layer or the extra CodeHolder/Assembler use as the
// cause -- it's specifically calling RtlAddGrowableFunctionTable/RtlGrowFunctionTable, or the extra
// rt_.add() this class does for each chunk's unwind-info blob, that hurts. Most likely explanation,
// consistent with everything else this project has already found about this machine: seven-fuzzer's
// --jit lane already depends on a fragile ordering between Unicorn's per-iteration fresh-engine TCG
// codegen and asmjit's JitRuntime allocator (see the thread-clamp comment in seven-fuzzer's main.cpp
// and the "reachable executable-memory region" note on run_worker's lane ordering) -- this class adds
// MORE asmjit allocator activity (an extra tiny allocation per chunk, an OS call on every compile),
// and it's plausible that's perturbing that same fragile interaction rather than fixing anything it
// touches. Not confirmed further; would need to be root-caused properly (varying kChunkAddressSpan,
// moving the unwind-info blob off the shared JitAllocator, or instrumenting exactly what asmjit's
// allocator is doing around the calls that regress) before flipping this back on. The class stays in
// the codebase specifically so that work has verified encoding, a verified registration mechanism,
// and a verified isolation test to start from, instead of re-deriving all three from scratch.
class UnwindAwareJitRuntime {
 public:
  // asmjit maps its JIT pool RWX by default and only switches to dual mapping where the OS
  // forbids RWX outright, which Windows does not. That leaves one permanently writable and
  // executable region for the life of the process, holding code whose shape (and baked-in
  // immediates) the guest chose. Dual mapping puts the writable alias at a different address from
  // the executable one, so nothing that manages to write can reach what runs.
  //
  // Probed rather than assumed: some hardening policies and endpoint products refuse an executable
  // section mapping while still allowing RWX. Falling through to a failed add() would silently cost
  // the JIT for the whole run, so ask once, here, before any block exists to be invalidated.
  UnwindAwareJitRuntime() {
    asmjit::JitAllocator::CreateParams dual{};
    dual.options = asmjit::JitAllocatorOptions::kUseDualMapping;
    rt_ = std::make_unique<asmjit::JitRuntime>(&dual);

    asmjit::CodeHolder probe;
    probe.init(rt_->environment());
    asmjit::x86::Assembler probe_asm(&probe);
    probe_asm.ret();
    void* probe_fn = nullptr;
    if (rt_->add(&probe_fn, &probe) != asmjit::Error::kOk || probe_fn == nullptr) {
      rt_ = std::make_unique<asmjit::JitRuntime>();
      return;
    }
    rt_->release(probe_fn);
  }

  ~UnwindAwareJitRuntime() {
    // Every OS registration must be torn down BEFORE rt_'s own destructor (implicit, right after
    // this body runs) frees the underlying JIT memory each chunk's entries describe -- a table
    // outliving its memory is exactly the process-wide-corruption case this exists to prevent.
    for (auto& chunk : chunks_) {
      if (chunk.dynamic_table != nullptr) RtlDeleteGrowableFunctionTable(chunk.dynamic_table);
    }
  }

  UnwindAwareJitRuntime(const UnwindAwareJitRuntime&) = delete;
  UnwindAwareJitRuntime& operator=(const UnwindAwareJitRuntime&) = delete;

  template <typename Func>
  asmjit::Error add(Func* dst, asmjit::CodeHolder* code) noexcept {
    Func fn = nullptr;
    const asmjit::Error err = rt_->add(&fn, code);
    if (kRegistrationEnabled && err == asmjit::Error::kOk && fn != nullptr) {
      register_unwind(reinterpret_cast<std::uintptr_t>(fn), code->code_size());
    }
    *dst = fn;
    return err;
  }

  [[nodiscard]] const asmjit::Environment& environment() const noexcept { return rt_->environment(); }

 private:
  // See the class comment above -- correct in isolation, measurably worse for seven-fuzzer's --jit
  // lane in aggregate. Flip to true only alongside a fresh before/after sweep, not on faith that the
  // isolated proof generalizes.
  static constexpr bool kRegistrationEnabled = false;

  // Verified against block_compiler's exact prologue by an independent research pass and
  // cross-checked against a real MSVC-emitted .xdata blob for an equivalent push/sub sequence:
  //   offset 0x00: 01 09 05 00              Version=1 Flags=0 | SizeOfProlog=9 | CountOfCodes=5 | no frame reg
  //   offset 0x04: 09 62                    [0] CodeOffset=0x09 UWOP_ALLOC_SMALL   info=6 -> 6*8+8=56 (sub rsp,56)
  //   offset 0x06: 05 C0                    [1] CodeOffset=0x05 UWOP_PUSH_NONVOL   info=12 (R12)
  //   offset 0x08: 03 70                    [2] CodeOffset=0x03 UWOP_PUSH_NONVOL   info=7  (RDI)
  //   offset 0x0A: 02 60                    [3] CodeOffset=0x02 UWOP_PUSH_NONVOL   info=6  (RSI)
  //   offset 0x0C: 01 30                    [4] CodeOffset=0x01 UWOP_PUSH_NONVOL   info=3  (RBX)
  //   offset 0x0E: 00 00                    unused padding slot -- array must have an even count
  // The unwind-code array is stored in DECREASING CodeOffset order (Microsoft's own documented
  // rule): index 0 describes the LAST prologue instruction, pushes come last in reverse push order.
  // If BlockCompiler's prologue/epilogue shape ever changes, this blob (and SizeOfProlog above) must
  // change with it -- nothing here derives it from the actual emitted bytes.
  static constexpr std::uint8_t kUnwindInfoBytes[16] = {0x01, 0x09, 0x05, 0x00, 0x09, 0x62, 0x05, 0xC0,
                                                         0x03, 0x70, 0x02, 0x60, 0x01, 0x30, 0x00, 0x00};

  // Generous relative to actual compiled-function sizes (typically well under 1KB) -- this is a
  // self-chosen address-space window, not a claim about asmjit's real block size.
  static constexpr std::uintptr_t kChunkAddressSpan = 2ull * 1024 * 1024;
  static constexpr DWORD kMaxEntriesPerChunk = 4096;

  struct Chunk {
    PVOID dynamic_table = nullptr;
    std::uintptr_t range_base = 0;
    std::uintptr_t range_end = 0;
    std::uintptr_t last_end = 0;
    std::uintptr_t unwind_info_addr = 0;
    std::unique_ptr<RUNTIME_FUNCTION[]> entries;
    DWORD published_count = 0;
  };

  void register_unwind(std::uintptr_t fn_addr, std::size_t code_size) noexcept {
    const std::uintptr_t fn_end = fn_addr + code_size;

    if (!chunks_.empty()) {
      Chunk& c = chunks_.back();
      if (c.dynamic_table != nullptr && fn_addr >= c.last_end && fn_addr >= c.range_base && fn_end <= c.range_end &&
          c.published_count < kMaxEntriesPerChunk) {
        RUNTIME_FUNCTION& e = c.entries[c.published_count];
        e.BeginAddress = static_cast<DWORD>(fn_addr - c.range_base);
        e.EndAddress = static_cast<DWORD>(fn_end - c.range_base);
        e.UnwindInfoAddress = static_cast<DWORD>(c.unwind_info_addr - c.range_base);
        ++c.published_count;
        c.last_end = fn_end;
        RtlGrowFunctionTable(c.dynamic_table, c.published_count);
        return;
      }
    }

    open_new_chunk(fn_addr, fn_end);
  }

  // Registration failing anywhere in here (an unexpected asmjit layout, an OS call failing) just
  // leaves this one function without unwind info -- exactly as unprotected as every function was
  // before this class existed. Never fails compile() itself over a diagnostics-only capability.
  void open_new_chunk(std::uintptr_t fn_addr, std::uintptr_t fn_end) noexcept {
    Chunk c;
    c.entries = std::make_unique<RUNTIME_FUNCTION[]>(kMaxEntriesPerChunk);

    // The shared UNWIND_INFO blob is allocated through the SAME JitAllocator as the compiled
    // functions themselves specifically so its address is guaranteed to land in the same memory
    // pool -- a static/global variable's address has no such guarantee relative to wherever the JIT
    // heap ends up, and UnwindInfoAddress is only a 32-bit RVA.
    asmjit::CodeHolder uw_code;
    uw_code.init(rt_->environment());
    asmjit::x86::Assembler uw_a(&uw_code);
    uw_a.embed(kUnwindInfoBytes, sizeof(kUnwindInfoBytes));
    void* uw_ptr = nullptr;
    if (rt_->add(&uw_ptr, &uw_code) != asmjit::Error::kOk || uw_ptr == nullptr) return;

    c.unwind_info_addr = reinterpret_cast<std::uintptr_t>(uw_ptr);
    c.range_base = (std::min)(c.unwind_info_addr, fn_addr);
    c.range_end = c.range_base + kChunkAddressSpan;
    if (fn_end > c.range_end) return;

    RUNTIME_FUNCTION& e = c.entries[0];
    e.BeginAddress = static_cast<DWORD>(fn_addr - c.range_base);
    e.EndAddress = static_cast<DWORD>(fn_end - c.range_base);
    e.UnwindInfoAddress = static_cast<DWORD>(c.unwind_info_addr - c.range_base);
    c.published_count = 1;
    c.last_end = fn_end;

    const DWORD status = RtlAddGrowableFunctionTable(&c.dynamic_table, c.entries.get(), 1, kMaxEntriesPerChunk,
                                                       c.range_base, c.range_end);
    if (status != 0) return;

    chunks_.push_back(std::move(c));
  }

  // Dual mapping instead of asmjit's default. Without it the JIT arena is one RWX region for the
  // life of the process, and its contents are shaped by whatever the guest asked to be compiled,
  // immediates included. Dual mapping keeps the writable alias at a different address from the
  // executable one, so nothing that gets a write can reach the code that runs. asmjit only turns
  // this on by itself where the OS forbids RWX outright, which Windows does not.
  static asmjit::JitAllocator::CreateParams jit_params() noexcept {
    asmjit::JitAllocator::CreateParams params{};
    params.options = asmjit::JitAllocatorOptions::kUseDualMapping;
    return params;
  }

  std::vector<Chunk> chunks_;
  std::unique_ptr<asmjit::JitRuntime> rt_;
};


}  // namespace seven_jit::detail
