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

// SEH unwind info for compiled blocks; without it a fault under one kills the process past every
// __except. One UNWIND_INFO covers all of them because the prologue is fixed, so changing the
// prologue means changing this blob. Growable table rather than per-function RtlAddFunctionTable,
// whose process-wide lock deadlocks against seven-fuzzer's watchdog stack walk (Mozilla 1263595).
class UnwindAwareJitRuntime {
 public:
  // asmjit would otherwise leave one permanently RWX region holding code the guest shaped; dual
  // mapping puts the writable alias somewhere the executable one cannot be reached from. Probed
  // rather than assumed, since some hardening policies refuse it, and a failed add() would silently
  // cost the JIT for the whole run.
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
  // Shipped false for a while over a crash-rate regression that turned out to be a different bug;
  // re-measured as a controlled A/B afterwards at 0 crashes either way. See the class comment.
  static constexpr bool kRegistrationEnabled = true;

  // Describes sub rsp,56 then the R12/RDI/RSI/RBX pushes, stored in decreasing CodeOffset order as
  // Microsoft documents. Nothing derives this from the emitted bytes, so a change to the prologue
  // means changing this blob and SizeOfProlog by hand.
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
