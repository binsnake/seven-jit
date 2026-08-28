#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <intrin.h>

#include <gtest/gtest.h>

#include "kubera_test_support.hpp"
#include "seven/handler_helpers.hpp"
#include "seven_jit/jit_executor.hpp"

// Integration tests for JitExecutor: the actual dispatch-loop wiring on top of BlockCompiler
// (rip-keyed cache, generation-based SMC invalidation, hook/trap fallback gating, partial-prefix
// forwarding). kubera_jit_tests.cpp already covers BlockCompiler correctness in isolation; these
// tests are about whether the integration around it is sound, not the codegen itself.

namespace {

constexpr std::uint64_t kBase = 0x1000;
constexpr std::uint64_t kStackTop = 0x5000;

constexpr std::uint64_t kAluStatusFlagsMask =
    seven::kFlagCF | seven::kFlagPF | seven::kFlagAF | seven::kFlagZF | seven::kFlagSF | seven::kFlagOF;

seven::CpuState seed_state() {
  seven::CpuState state{};
  state.mode = seven::ExecutionMode::long64;
  state.rip = kBase;
  state.gpr[4] = kStackTop;                // rsp
  state.gpr[0] = 0x0000'0000'FFFF'FFF0ull;  // rax
  state.gpr[1] = 0x0000'0000'0000'0011ull;  // rcx
  state.gpr[2] = 0x0000'0000'8000'0001ull;  // rdx
  state.gpr[3] = 0x0000'0000'0000'0007ull;  // rbx
  state.gpr[6] = 0x0F0F'0F0F'0F0F'0F0Full;  // rsi
  state.gpr[7] = 0x1234'5678'9ABC'DEF0ull;  // rdi
  return state;
}

}  // namespace

TEST(KuberaJitExecutor, MatchesInterpreterAndPopulatesCache) {
  const std::vector<std::uint8_t> bytes = {
      0x01, 0xC8,        // add eax, ecx
      0x29, 0xD3,        // sub ebx, edx
      0x21, 0xFE,        // and esi, edi
      0x09, 0xD8,        // or eax, ebx
      0x31, 0xD1,        // xor ecx, edx
      0x48, 0x01, 0xD8,  // add rax, rbx
      0x48, 0x29, 0xD1,  // sub rcx, rdx
      0x39, 0xD8,        // cmp eax, ebx
  };

  seven::Memory jit_memory{};
  jit_memory.map(kBase, 0x1000);
  ASSERT_TRUE(jit_memory.write(kBase, bytes.data(), bytes.size()));
  seven::CpuState jit_state = seed_state();
  seven_jit::JitExecutor jit_executor;
  const auto jit_result = jit_executor.run(jit_state, jit_memory, 8);
  ASSERT_EQ(jit_result.reason, seven::StopReason::execution_limit);
  EXPECT_GT(jit_executor.cache_size(), 0u);

  seven::Memory interp_memory{};
  interp_memory.map(kBase, 0x1000);
  ASSERT_TRUE(interp_memory.write(kBase, bytes.data(), bytes.size()));
  seven::CpuState interp_state = seed_state();
  seven::Executor interpreter{};
  const auto interp_result = interpreter.run(interp_state, interp_memory, 8);
  ASSERT_EQ(interp_result.reason, seven::StopReason::execution_limit);

  for (std::size_t i = 0; i < 8; ++i) {
    EXPECT_EQ(jit_state.gpr[i], interp_state.gpr[i]) << "gpr[" << i << "]";
  }
  EXPECT_EQ(jit_state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask);
}

TEST(KuberaJitExecutor, ReusesCompiledBlockAcrossRepeatedVisits) {
  // add eax, ecx ; jmp $-2 would be a real loop, but v1 has no jump support -- instead just
  // re-point rip back to kBase after each pass and re-run, the way a caller looping over a hot
  // address would. The cache should stay at exactly one entry rather than growing.
  const std::vector<std::uint8_t> bytes = {0x01, 0xC8};  // add eax, ecx
  seven::Memory memory{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));

  seven::CpuState state = seed_state();
  seven_jit::JitExecutor jit_executor;
  for (int i = 0; i < 50; ++i) {
    state.rip = kBase;
    const auto result = jit_executor.run(state, memory, 1);
    ASSERT_EQ(result.reason, seven::StopReason::execution_limit);
  }
  EXPECT_EQ(jit_executor.cache_size(), 1u);

  // eax should have accumulated ecx 50 times (0x11 each) on top of the low 32 bits of the seed.
  const std::uint32_t expected_eax = static_cast<std::uint32_t>(0xFFFFFFF0u) + 50u * 0x11u;
  EXPECT_EQ(static_cast<std::uint32_t>(state.gpr[0]), expected_eax);
}

TEST(KuberaJitExecutor, CalloutInstructionCompilesInlineAndStaysCachedAcrossVisits) {
  // add eax, ecx ; imul eax, ecx (callout -- not natively compiled, but eligible) ; sub eax, ebx.
  // The callout must not force compile_at() onto the partial-prefix (no-elision) path or force a
  // recompile on every visit -- the whole span should compile as one block and stay cached exactly
  // like any other fully-native one.
  const std::vector<std::uint8_t> bytes = {
      0x01, 0xC8,        // add eax, ecx
      0x0F, 0xAF, 0xC1,  // imul eax, ecx
      0x29, 0xD8,        // sub eax, ebx
  };
  seven::Memory memory{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));

  seven::CpuState state = seed_state();
  seven_jit::JitExecutor jit_executor;
  for (int i = 0; i < 10; ++i) {
    state.rip = kBase;
    const auto result = jit_executor.run(state, memory, 3);
    ASSERT_EQ(result.reason, seven::StopReason::execution_limit);
  }
  EXPECT_EQ(jit_executor.cache_size(), 1u);
  EXPECT_EQ(jit_executor.compile_count(), 1u);

  seven::CpuState interp_state = seed_state();
  seven::Memory interp_memory{};
  interp_memory.map(kBase, 0x1000);
  ASSERT_TRUE(interp_memory.write(kBase, bytes.data(), bytes.size()));
  seven::Executor interpreter{};
  for (int i = 0; i < 10; ++i) {
    interp_state.rip = kBase;
    const auto result = interpreter.run(interp_state, interp_memory, 3);
    ASSERT_EQ(result.reason, seven::StopReason::execution_limit);
  }

  for (std::size_t i = 0; i < 8; ++i) {
    EXPECT_EQ(state.gpr[i], interp_state.gpr[i]) << "gpr[" << i << "]";
  }
  EXPECT_EQ(state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask);
}

TEST(KuberaJitExecutor, SimdInstructionReachedViaCalloutMatchesInterpreter) {
  // add eax, ecx ; movaps xmm0, xmm1 (callout -- XMM/YMM/ZMM registers are now callout-eligible,
  // gated by seven::Executor::simd_profile_allows() the same way step_impl() gates
  // dispatch_handler() before running a SIMD instruction, see classify_callout) ; sub eax, ebx.
  // Proves the callout bridge actually dispatches SIMD correctly end to end, not just that it no
  // longer declines. This build's SEVEN_SIMD_PROFILE is AVX512 (see CMakeLists.txt), so every
  // XMM/YMM/ZMM width and VEX/EVEX encoding is allowed -- simd_profile_allows() declining under a
  // narrower compiled-in profile isn't exercised here since that's a compile-time constant this
  // test binary doesn't control, not a runtime code path.
  const std::vector<std::uint8_t> bytes = {
      0x01, 0xC8,        // add eax, ecx
      0x0F, 0x28, 0xC1,  // movaps xmm0, xmm1
      0x29, 0xD8,        // sub eax, ebx
  };
  seven::Memory memory{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));

  seven::CpuState state = seed_state();
  kubera::test::set_xmm_u64(state, 1, 0x1122'3344'5566'7788ull, 0x99AA'BBCC'DDEE'FF00ull);
  seven_jit::JitExecutor jit_executor;
  const auto result = jit_executor.run(state, memory, 3);
  ASSERT_EQ(result.reason, seven::StopReason::execution_limit);
  EXPECT_EQ(jit_executor.cache_size(), 1u)
      << "all three instructions should compile as one block via the callout bridge";

  seven::CpuState interp_state = seed_state();
  kubera::test::set_xmm_u64(interp_state, 1, 0x1122'3344'5566'7788ull, 0x99AA'BBCC'DDEE'FF00ull);
  seven::Memory interp_memory{};
  interp_memory.map(kBase, 0x1000);
  ASSERT_TRUE(interp_memory.write(kBase, bytes.data(), bytes.size()));
  seven::Executor interpreter{};
  const auto interp_result = interpreter.run(interp_state, interp_memory, 3);
  ASSERT_EQ(interp_result.reason, seven::StopReason::execution_limit);

  for (std::size_t i = 0; i < 8; ++i) {
    EXPECT_EQ(state.gpr[i], interp_state.gpr[i]) << "gpr[" << i << "]";
  }
  EXPECT_EQ(kubera::test::xmm_u64(state, 0, 0), kubera::test::xmm_u64(interp_state, 0, 0));
  EXPECT_EQ(kubera::test::xmm_u64(state, 0, 1), kubera::test::xmm_u64(interp_state, 0, 1));
  EXPECT_EQ(state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask);
}

TEST(KuberaJitExecutor, InvalidatesCacheOnSelfModifyingWrite) {
  seven::Memory memory{};
  memory.map(kBase, 0x1000);
  const std::vector<std::uint8_t> add_ecx = {0x01, 0xC8};  // add eax, ecx
  ASSERT_TRUE(memory.write(kBase, add_ecx.data(), add_ecx.size()));

  seven_jit::JitExecutor jit_executor;
  seven::CpuState state = seed_state();
  state.gpr[0] = 10;
  state.gpr[1] = 1;  // ecx
  ASSERT_EQ(jit_executor.run(state, memory, 1).reason, seven::StopReason::execution_limit);
  EXPECT_EQ(static_cast<std::uint32_t>(state.gpr[0]), 11u);

  // Rewrite the same address to a different instruction (sub eax, ecx) -- this is a write to an
  // executable page, so it must bump code_epoch() and force recompilation rather than replaying
  // the stale cached "add" behavior.
  const std::vector<std::uint8_t> sub_ecx = {0x29, 0xC8};  // sub eax, ecx
  ASSERT_TRUE(memory.write(kBase, sub_ecx.data(), sub_ecx.size()));

  state.rip = kBase;
  ASSERT_EQ(jit_executor.run(state, memory, 1).reason, seven::StopReason::execution_limit);
  EXPECT_EQ(static_cast<std::uint32_t>(state.gpr[0]), 10u);
}

TEST(KuberaJitExecutor, SelfModifyingWriteViaCompiledCodeInvalidatesCache) {
  // Same invalidation contract as InvalidatesCacheOnSelfModifyingWrite above, but the modifying
  // write is itself executed as JIT-compiled guest code (through BlockCompiler's emit_mem_call),
  // not injected via the test harness's own memory.write(). emit_mem_call has a fast path that
  // stores straight into the cached jit_tlb host_data pointer once a page's slot is warm, entirely
  // bypassing Memory::write() -- which is the only place code_epoch_ gets bumped for a write
  // through an executable page. The first JIT write to a page always misses jit_tlb and takes the
  // slow path (through Memory::write()), so a second JIT write to the SAME page is needed to reach
  // the fast path and actually exercise this.
  //
  // Each interesting instruction lives alone at the start of its own page. With nothing else
  // mapped nearby, the lifter fills the rest of its natural block with that page's zero bytes
  // (decoded as "add [rax],al"), which reliably faults on whatever unmapped address happens to be
  // in rax right after. A large max_instructions is passed so JitExecutor actually dispatches to
  // the real compiled block (entry.block.run()) instead of falling back to the interpreter for
  // being "too big for this call's budget" -- interpreter fallback would decode straight from
  // memory itself and could never show a stale cached block being replayed. That immediate fault
  // then cleanly caps every call at exactly one retired instruction, the same shape as
  // MemoryFaultMidBlockMatchesInterpreterAddressRetiredCountAndRip above.
  constexpr std::size_t kAmpleLimit = 64;
  constexpr std::uint64_t kWarmupPage = kBase + 0x10000;
  constexpr std::uint64_t kPatchPage = kBase + 0x20000;

  seven::Memory memory{};
  memory.map(kBase, 0x1000);
  memory.map(kWarmupPage, 0x1000);
  memory.map(kPatchPage, 0x1000);
  const std::vector<std::uint8_t> add_ecx = {0x01, 0xC8};      // add eax, ecx (target, at kBase)
  const std::vector<std::uint8_t> add_rbx_eax = {0x01, 0x03};  // add [rbx], eax (memory dest -- MOV
                                                                // to memory isn't a JIT-compilable
                                                                // opcode at all in this compiler)
  ASSERT_TRUE(memory.write(kBase, add_ecx.data(), add_ecx.size()));
  ASSERT_TRUE(memory.write(kWarmupPage, add_rbx_eax.data(), add_rbx_eax.size()));
  ASSERT_TRUE(memory.write(kPatchPage, add_rbx_eax.data(), add_rbx_eax.size()));

  seven_jit::JitExecutor jit_executor;

  // Compile and run the target once: add eax, ecx. Faults on the trailing filler (rax=10 is
  // unmapped), so only this one instruction retires -- its effect still commits.
  seven::CpuState state = seed_state();
  state.rip = kBase;
  state.gpr[0] = 10;  // eax
  state.gpr[1] = 1;   // ecx
  auto result = jit_executor.run(state, memory, kAmpleLimit);
  ASSERT_EQ(result.reason, seven::StopReason::page_fault);
  EXPECT_EQ(result.retired, 1u);
  EXPECT_EQ(static_cast<std::uint32_t>(state.gpr[0]), 11u);

  // Warm-up write: a harmless JIT-compiled write elsewhere on kBase's own page. This is the first
  // JIT write to this page, so it necessarily takes the slow path (jit_tlb has no entry for this
  // page yet) and correctly bumps code_epoch, warming the jit_tlb slot for next time. rax=0 makes
  // the trailing filler fault on the unmapped null page.
  state.rip = kWarmupPage;
  state.gpr[3] = kBase + 0x300;  // rbx: harmless scratch address, well away from any code
  state.gpr[0] = 0;              // eax
  result = jit_executor.run(state, memory, kAmpleLimit);
  ASSERT_EQ(result.reason, seven::StopReason::page_fault);
  EXPECT_EQ(result.retired, 1u);

  // Re-run the target to consume that invalidation (page-granular, per
  // SelfModifyingWriteOnUnrelatedPageDoesNotEvictCachedBlock below) before the actual patch, so the
  // recompiled block's stored epoch is fully caught up going into the next step.
  state.rip = kBase;
  state.gpr[0] = 10;
  state.gpr[1] = 1;
  result = jit_executor.run(state, memory, kAmpleLimit);
  ASSERT_EQ(result.reason, seven::StopReason::page_fault);
  EXPECT_EQ(static_cast<std::uint32_t>(state.gpr[0]), 11u);
  const auto compiles_before_patch = jit_executor.compile_count();

  // The actual patch: a SECOND JIT-compiled write to kBase's page, from a different instruction on
  // its own page (so it isn't lumped into the same compiled block as the warm-up write) -- this one
  // hits the jit_tlb fast path. Adds 0x28 onto the target's first dword (little-endian 01 C8 00 00
  // -> 29 C8 00 00), turning "add eax, ecx" (0x01,0xC8) into "sub eax, ecx" (0x29,0xC8). eax isn't
  // the destination here, so it's still 0x28 for the trailing filler -- still unmapped.
  state.rip = kPatchPage;
  state.gpr[3] = kBase;  // rbx: the target instruction's own address
  state.gpr[0] = 0x28;   // eax: 0x0000C801 + 0x28 == 0x0000C829
  result = jit_executor.run(state, memory, kAmpleLimit);
  ASSERT_EQ(result.reason, seven::StopReason::page_fault);
  EXPECT_EQ(result.retired, 1u);

  // The cached "add" block must not be replayed now that the underlying bytes say "sub".
  state.rip = kBase;
  state.gpr[0] = 10;
  state.gpr[1] = 1;
  result = jit_executor.run(state, memory, kAmpleLimit);
  ASSERT_EQ(result.reason, seven::StopReason::page_fault);
  EXPECT_EQ(static_cast<std::uint32_t>(state.gpr[0]), 9u)
      << "JIT-compiled write to an executable page must invalidate cached code the same way a "
         "host-side write does -- replaying stale \"add\" semantics after the bytes now say \"sub\" "
         "means the fast-path store bypassed code_epoch invalidation";
  EXPECT_GT(jit_executor.compile_count(), compiles_before_patch)
      << "the patched block must have actually recompiled, not merely coincided with the old result";
}

TEST(KuberaJitExecutor, SelfModifyingWriteOnUnrelatedPageDoesNotEvictCachedBlock) {
  // SMC invalidation is page-granular (Memory::page_code_epoch()), not whole-cache-global -- a
  // write to some other executable page must not force this block to recompile. compile_count()
  // (not just behavioral correctness, which can't tell "cache reused" apart from "recompiled but
  // happened to produce the same result") is what actually proves that.
  constexpr std::uint64_t kOtherPage = kBase + 0x10000;
  seven::Memory memory{};
  memory.map(kBase, 0x1000);
  memory.map(kOtherPage, 0x1000);
  const std::vector<std::uint8_t> add_ecx = {0x01, 0xC8};  // add eax, ecx
  ASSERT_TRUE(memory.write(kBase, add_ecx.data(), add_ecx.size()));
  ASSERT_TRUE(memory.write(kOtherPage, add_ecx.data(), add_ecx.size()));

  seven_jit::JitExecutor jit_executor;
  seven::CpuState state = seed_state();
  state.gpr[0] = 10;
  state.gpr[1] = 1;  // ecx
  ASSERT_EQ(jit_executor.run(state, memory, 1).reason, seven::StopReason::execution_limit);
  EXPECT_EQ(static_cast<std::uint32_t>(state.gpr[0]), 11u);
  EXPECT_EQ(jit_executor.compile_count(), 1u);

  // Write to the unrelated page -- must not evict kBase's cached block.
  const std::vector<std::uint8_t> nop_pad = {0x90};
  ASSERT_TRUE(memory.write(kOtherPage + 0x100, nop_pad.data(), nop_pad.size()));

  state.rip = kBase;
  ASSERT_EQ(jit_executor.run(state, memory, 1).reason, seven::StopReason::execution_limit);
  EXPECT_EQ(static_cast<std::uint32_t>(state.gpr[0]), 12u);
  EXPECT_EQ(jit_executor.compile_count(), 1u) << "unrelated page's write should not have forced a recompile";

  // A write elsewhere on kBase's OWN page (not even the covered bytes themselves) must still
  // invalidate -- invalidation is page-granular, not byte-precise.
  ASSERT_TRUE(memory.write(kBase + 0x100, nop_pad.data(), nop_pad.size()));

  state.rip = kBase;
  ASSERT_EQ(jit_executor.run(state, memory, 1).reason, seven::StopReason::execution_limit);
  EXPECT_EQ(static_cast<std::uint32_t>(state.gpr[0]), 13u);
  EXPECT_EQ(jit_executor.compile_count(), 2u) << "same-page write should have forced a recompile";
}

TEST(KuberaJitExecutor, InstructionHookStillFiresInsteadOfBeingBypassed) {
  // If an instruction hook is registered, JitExecutor must fall back to the interpreter entirely
  // -- running compiled native code would silently skip the hook, which is exactly the kind of
  // fidelity regression seven-jit's design constraints rule out.
  const std::vector<std::uint8_t> bytes = {0x01, 0xC8};  // add eax, ecx
  seven::Memory memory{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));

  seven_jit::JitExecutor jit_executor;
  int hook_calls = 0;
  (void)jit_executor.interpreter().add_instruction_hook([&](seven::InstructionHookContext&) {
    ++hook_calls;
    return seven::InstructionHookResult{};
  });

  seven::CpuState state = seed_state();
  const auto result = jit_executor.run(state, memory, 1);
  ASSERT_EQ(result.reason, seven::StopReason::execution_limit);
  EXPECT_EQ(hook_calls, 1);
}

TEST(KuberaJitExecutor, PartialPrefixFallsBackAndStillMatchesInterpreter) {
  // add eax, ecx ; imul eax, ecx ; add eax, ebx -- only the first instruction compiles; the
  // second (unsupported) and third must still execute correctly via interpreter fallback, in the
  // right order, with the right final state.
  const std::vector<std::uint8_t> bytes = {0x01, 0xC8, 0x0F, 0xAF, 0xC1, 0x01, 0xD8};

  seven::Memory jit_memory{};
  jit_memory.map(kBase, 0x1000);
  ASSERT_TRUE(jit_memory.write(kBase, bytes.data(), bytes.size()));
  seven::CpuState jit_state = seed_state();
  seven_jit::JitExecutor jit_executor;
  ASSERT_EQ(jit_executor.run(jit_state, jit_memory, 3).reason, seven::StopReason::execution_limit);

  seven::Memory interp_memory{};
  interp_memory.map(kBase, 0x1000);
  ASSERT_TRUE(interp_memory.write(kBase, bytes.data(), bytes.size()));
  seven::CpuState interp_state = seed_state();
  seven::Executor interpreter{};
  ASSERT_EQ(interpreter.run(interp_state, interp_memory, 3).reason, seven::StopReason::execution_limit);

  EXPECT_EQ(jit_state.gpr[0], interp_state.gpr[0]);
  EXPECT_EQ(jit_state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask);
}

TEST(KuberaJitExecutor, MemoryFaultMidBlockMatchesInterpreterAddressRetiredCountAndRip) {
  // add eax, ecx ; add eax, [rbx+0x7F] -- rbx points at unmapped memory, so the whole two-
  // instruction span compiles (BlockCompiler doesn't touch memory at compile time), but the
  // second instruction faults at runtime. Checks the same things Executor::step_impl guarantees
  // on a fault: rip stays at the faulting instruction, retired only counts what actually
  // completed, and the reported exception/code match the interpreter exactly.
  const std::vector<std::uint8_t> bytes = {
      0x01, 0xC8,        // add eax, ecx
      0x03, 0x43, 0x7F,  // add eax, [rbx+0x7F]
  };
  constexpr std::uint64_t kUnmappedRbx = 0x9000;

  seven::Memory jit_memory{};
  jit_memory.map(kBase, 0x1000);
  ASSERT_TRUE(jit_memory.write(kBase, bytes.data(), bytes.size()));
  seven::CpuState jit_state = seed_state();
  jit_state.gpr[3] = kUnmappedRbx;  // rbx
  seven_jit::JitExecutor jit_executor;
  const auto jit_result = jit_executor.run(jit_state, jit_memory, 10);

  seven::Memory interp_memory{};
  interp_memory.map(kBase, 0x1000);
  ASSERT_TRUE(interp_memory.write(kBase, bytes.data(), bytes.size()));
  seven::CpuState interp_state = seed_state();
  interp_state.gpr[3] = kUnmappedRbx;  // rbx
  seven::Executor interpreter{};
  const auto interp_result = interpreter.run(interp_state, interp_memory, 10);

  ASSERT_EQ(jit_result.reason, seven::StopReason::page_fault);
  ASSERT_EQ(interp_result.reason, seven::StopReason::page_fault);
  EXPECT_EQ(jit_result.retired, interp_result.retired);
  EXPECT_EQ(jit_result.retired, 1u);
  EXPECT_EQ(jit_state.rip, interp_state.rip);

  ASSERT_TRUE(jit_result.exception.has_value());
  ASSERT_TRUE(interp_result.exception.has_value());
  EXPECT_EQ(jit_result.exception->address, interp_result.exception->address);

  ASSERT_TRUE(jit_result.code.has_value());
  ASSERT_TRUE(interp_result.code.has_value());
  EXPECT_EQ(*jit_result.code, *interp_result.code);

  // The first instruction's effect (eax += ecx) has to have committed even though the block as a
  // whole didn't finish.
  EXPECT_EQ(jit_state.gpr[0], interp_state.gpr[0]);

  EXPECT_GT(jit_executor.cache_size(), 0u);
}

TEST(KuberaJitExecutor, TightLoopStaysInCompiledCodeAcrossIterations) {
  // sub ecx, 1 ; jne loop_start -- a classic decrement-and-branch loop. Both instructions lift and
  // compile as ONE block (the interpreter's own lifter already stops right after a branch, so
  // BlockCompiler never sees a reason to split them), so once compiled, every pass through the
  // loop -- including the back edge -- runs as a single native call; JitExecutor's cache lookup on
  // the next rip (kBase, written directly by the compiled JNE) hits the SAME entry every time.
  // This is the actual payoff of control-flow support: a hot loop stays resident in compiled code
  // instead of dropping to the interpreter for the branch every single pass.
  const std::vector<std::uint8_t> bytes = {
      0x83, 0xE9, 0x01,  // sub ecx, 1
      0x75, 0xFB,        // jne loop_start (rel8 = -5, back to the sub)
  };
  constexpr std::uint32_t kIterations = 1000;

  seven::Memory jit_memory{};
  jit_memory.map(kBase, 0x1000);
  ASSERT_TRUE(jit_memory.write(kBase, bytes.data(), bytes.size()));
  seven::CpuState jit_state = seed_state();
  jit_state.gpr[1] = kIterations;  // ecx
  seven_jit::JitExecutor jit_executor;
  const auto jit_result = jit_executor.run(jit_state, jit_memory, kIterations * 2);
  ASSERT_EQ(jit_result.reason, seven::StopReason::execution_limit);

  seven::Memory interp_memory{};
  interp_memory.map(kBase, 0x1000);
  ASSERT_TRUE(interp_memory.write(kBase, bytes.data(), bytes.size()));
  seven::CpuState interp_state = seed_state();
  interp_state.gpr[1] = kIterations;
  seven::Executor interpreter{};
  const auto interp_result = interpreter.run(interp_state, interp_memory, kIterations * 2);
  ASSERT_EQ(interp_result.reason, seven::StopReason::execution_limit);

  EXPECT_EQ(static_cast<std::uint32_t>(jit_state.gpr[1]), 0u);
  EXPECT_EQ(jit_state.gpr[1], interp_state.gpr[1]);
  EXPECT_EQ(jit_state.rip, interp_state.rip);
  // The last jne (ecx just hit 0) is not taken, so both land on the fallthrough after it, not the
  // loop head -- confirms the not-taken path's rip write is exercised too, not just the back edge.
  EXPECT_EQ(jit_state.rip, kBase + bytes.size());

  EXPECT_EQ(jit_executor.cache_size(), 1u) << "the whole loop body must stay a single cached block";

  // Block chaining: this entry is its own successor (the back edge always resolves to the same
  // rip), so once its hint slot records that, every later pass should skip cache_.find() entirely.
  // The very first pass has no hint_source yet (nothing "just ran"), and the second pass's lookup
  // is what RECORDS the self-successor rather than hitting it -- every pass after that is a hit.
  EXPECT_EQ(jit_executor.hint_hit_count(), kIterations - 2u)
      << "block chaining: passes 3..N should resolve the loop's back edge via the successor hint";
}

TEST(KuberaJitExecutor, LoopInstructionStaysInCompiledCodeAcrossIterations) {
  // add eax, ecx ; loop loop_start -- the real LOOP opcode instead of a hand-rolled sub/jne pair.
  // LOOP is the last instruction in scope the same as any other branch, so both instructions lift
  // and compile as ONE block, staying resident in compiled code across every pass.
  const std::vector<std::uint8_t> bytes = {
      0x01, 0xC8,  // add eax, ecx
      0xE2, 0xFC,  // loop loop_start (rel8 = -4, back to the add)
  };
  constexpr std::uint32_t kIterations = 1000;

  seven::Memory jit_memory{};
  jit_memory.map(kBase, 0x1000);
  ASSERT_TRUE(jit_memory.write(kBase, bytes.data(), bytes.size()));
  seven::CpuState jit_state = seed_state();
  jit_state.gpr[1] = kIterations;  // rcx
  seven_jit::JitExecutor jit_executor;
  const auto jit_result = jit_executor.run(jit_state, jit_memory, kIterations * 2);
  ASSERT_EQ(jit_result.reason, seven::StopReason::execution_limit);

  seven::Memory interp_memory{};
  interp_memory.map(kBase, 0x1000);
  ASSERT_TRUE(interp_memory.write(kBase, bytes.data(), bytes.size()));
  seven::CpuState interp_state = seed_state();
  interp_state.gpr[1] = kIterations;
  seven::Executor interpreter{};
  const auto interp_result = interpreter.run(interp_state, interp_memory, kIterations * 2);
  ASSERT_EQ(interp_result.reason, seven::StopReason::execution_limit);

  EXPECT_EQ(jit_state.gpr[0], interp_state.gpr[0]) << "eax";
  EXPECT_EQ(jit_state.gpr[1], interp_state.gpr[1]) << "rcx";
  EXPECT_EQ(jit_state.rip, interp_state.rip);
  EXPECT_EQ(jit_executor.cache_size(), 1u) << "the whole loop body must stay a single cached block";
}

TEST(KuberaJitExecutor, CallJumpsToCalleeAndRetReturnsToCallerAcrossSeparateCacheEntries) {
  // call callee ; add eax, ecx ; int3 (never reached -- just a clean lift boundary)
  // callee: add eax, ebx ; ret
  // Exercises the "block graph via cache" idea end to end: CALL and the caller's post-call
  // instruction land in one cache entry, callee's add+ret land in another, and RET's popped
  // target correctly routes JitExecutor's next cache lookup back to the caller's entry -- all
  // through the ordinary rip-keyed cache, no linking between compiled blocks at all.
  constexpr std::uint64_t kCallee = kBase + 0x100;
  const std::vector<std::uint8_t> caller_bytes = {
      0xE8, 0xFB, 0x00, 0x00, 0x00,  // call kCallee (disp32 = kCallee - (kBase+5))
      0x01, 0xC8,                    // add eax, ecx
      0xCC,                          // int3 -- never executed, just stops the lifter cleanly
  };
  const std::vector<std::uint8_t> callee_bytes = {
      0x01, 0xD8,  // add eax, ebx
      0xC3,        // ret
  };
  constexpr std::uint64_t kStack2 = 0x6000;

  seven::Memory jit_memory{};
  jit_memory.map(kBase, 0x1000);
  ASSERT_TRUE(jit_memory.write(kBase, caller_bytes.data(), caller_bytes.size()));
  ASSERT_TRUE(jit_memory.write(kCallee, callee_bytes.data(), callee_bytes.size()));
  jit_memory.map(kStack2 - 0x1000, 0x2000);
  seven::CpuState jit_state = seed_state();
  jit_state.gpr[4] = kStack2;
  seven_jit::JitExecutor jit_executor;
  const auto jit_result = jit_executor.run(jit_state, jit_memory, 4);
  ASSERT_EQ(jit_result.reason, seven::StopReason::execution_limit);
  EXPECT_EQ(jit_executor.cache_size(), 3u) << "caller-before-call, callee, caller-after-return";

  seven::Memory interp_memory{};
  interp_memory.map(kBase, 0x1000);
  ASSERT_TRUE(interp_memory.write(kBase, caller_bytes.data(), caller_bytes.size()));
  ASSERT_TRUE(interp_memory.write(kCallee, callee_bytes.data(), callee_bytes.size()));
  interp_memory.map(kStack2 - 0x1000, 0x2000);
  seven::CpuState interp_state = seed_state();
  interp_state.gpr[4] = kStack2;
  seven::Executor interpreter{};
  const auto interp_result = interpreter.run(interp_state, interp_memory, 4);
  ASSERT_EQ(interp_result.reason, seven::StopReason::execution_limit);

  EXPECT_EQ(jit_state.gpr[0], interp_state.gpr[0]) << "eax";
  EXPECT_EQ(jit_state.gpr[4], interp_state.gpr[4]) << "rsp back to its pre-call value";
  EXPECT_EQ(jit_state.gpr[4], kStack2) << "rsp back to its pre-call value";
  EXPECT_EQ(jit_state.rip, interp_state.rip);
}

TEST(KuberaJitExecutor, IndirectCallThroughRegisterJumpsToCalleeAndRetReturnsToCaller) {
  // Same shape as the direct-CALL test above, but the caller uses `call rax` (an indirect,
  // runtime-resolved target) instead of a compile-time-constant rel32 -- proves the JitExecutor
  // integration doesn't care how a compiled block arrived at its next rip value, direct or
  // indirect, since it only ever reads state.rip back out and looks it up in the cache.
  constexpr std::uint64_t kCallee = kBase + 0x100;
  const std::vector<std::uint8_t> caller_bytes = {
      0xFF, 0xD0,  // call rax
      0x01, 0xC8,  // add eax, ecx
      0xCC,        // int3 -- never executed, just stops the lifter cleanly
  };
  const std::vector<std::uint8_t> callee_bytes = {
      0x01, 0xD8,  // add eax, ebx
      0xC3,        // ret
  };
  constexpr std::uint64_t kStack2 = 0x6000;

  seven::Memory jit_memory{};
  jit_memory.map(kBase, 0x1000);
  ASSERT_TRUE(jit_memory.write(kBase, caller_bytes.data(), caller_bytes.size()));
  ASSERT_TRUE(jit_memory.write(kCallee, callee_bytes.data(), callee_bytes.size()));
  jit_memory.map(kStack2 - 0x1000, 0x2000);
  seven::CpuState jit_state = seed_state();
  jit_state.gpr[4] = kStack2;
  jit_state.gpr[0] = kCallee;  // rax -- the call's target
  seven_jit::JitExecutor jit_executor;
  const auto jit_result = jit_executor.run(jit_state, jit_memory, 4);
  ASSERT_EQ(jit_result.reason, seven::StopReason::execution_limit);
  EXPECT_EQ(jit_executor.cache_size(), 3u) << "caller-before-call, callee, caller-after-return";

  seven::Memory interp_memory{};
  interp_memory.map(kBase, 0x1000);
  ASSERT_TRUE(interp_memory.write(kBase, caller_bytes.data(), caller_bytes.size()));
  ASSERT_TRUE(interp_memory.write(kCallee, callee_bytes.data(), callee_bytes.size()));
  interp_memory.map(kStack2 - 0x1000, 0x2000);
  seven::CpuState interp_state = seed_state();
  interp_state.gpr[4] = kStack2;
  interp_state.gpr[0] = kCallee;
  seven::Executor interpreter{};
  const auto interp_result = interpreter.run(interp_state, interp_memory, 4);
  ASSERT_EQ(interp_result.reason, seven::StopReason::execution_limit);

  EXPECT_EQ(jit_state.gpr[0], interp_state.gpr[0]) << "eax";
  EXPECT_EQ(jit_state.gpr[4], interp_state.gpr[4]) << "rsp back to its pre-call value";
  EXPECT_EQ(jit_state.gpr[4], kStack2) << "rsp back to its pre-call value";
  EXPECT_EQ(jit_state.rip, interp_state.rip);
}

TEST(KuberaJitExecutor, HltReachedViaCalloutEligiblePathReportsHaltedNotUnsupported) {
  // add eax, ecx (native codegen) then hlt. HLT has no memory operand and flow_control() reports
  // NEXT for it, so without terminates_outside_memory_fault() excluding it, classify_callout would
  // accept it -- and the callout trampoline has no way to tell HLT's legitimate StopReason::halted
  // apart from a failed callout, so it used to silently report unsupported_instruction instead.
  // With the exclusion in place, HLT can't join a compiled block or a callout at all: "add" compiles
  // as its own one-instruction block, and hlt becomes a second cache entry whose compile_at() finds
  // nothing compilable (instructions_covered == 0), so JitExecutor falls straight through to a plain
  // interpreter step for it -- which is exactly what lets the real handler's StopReason surface
  // untranslated.
  const std::vector<std::uint8_t> bytes = {
      0x01, 0xC8,  // add eax, ecx
      0xF4,        // hlt
  };
  seven::Memory memory{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));

  seven::CpuState state = seed_state();
  seven_jit::JitExecutor jit_executor;
  const auto result = jit_executor.run(state, memory, 2);
  ASSERT_EQ(result.reason, seven::StopReason::halted);
  EXPECT_EQ(jit_executor.compile_count(), 2u) << "add's block, then hlt's uncompilable-fallback marker";
  EXPECT_EQ(jit_executor.cache_size(), 2u);

  seven::CpuState interp_state = seed_state();
  seven::Memory interp_memory{};
  interp_memory.map(kBase, 0x1000);
  ASSERT_TRUE(interp_memory.write(kBase, bytes.data(), bytes.size()));
  seven::Executor interpreter{};
  const auto interp_result = interpreter.run(interp_state, interp_memory, 2);
  ASSERT_EQ(interp_result.reason, seven::StopReason::halted);

  EXPECT_EQ(state.rip, interp_state.rip);
  EXPECT_EQ(result.retired, interp_result.retired);
  EXPECT_EQ(static_cast<std::uint32_t>(state.gpr[0]), static_cast<std::uint32_t>(interp_state.gpr[0]));
}

TEST(KuberaJitExecutor, Ud2ReachedViaCalloutEligiblePathReportsInvalidOpcodeNotUnsupported) {
  // Same shape as the HLT case above, but for UD2 -- the pattern real compilers actually emit as a
  // deliberate "unreachable" marker, so this is the member of the terminates_outside_memory_fault
  // class most likely to show up in real code rather than only in a hand-built test.
  const std::vector<std::uint8_t> bytes = {
      0x01, 0xC8,  // add eax, ecx
      0x0F, 0x0B,  // ud2
  };
  seven::Memory memory{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));

  seven::CpuState state = seed_state();
  seven_jit::JitExecutor jit_executor;
  const auto result = jit_executor.run(state, memory, 2);
  ASSERT_EQ(result.reason, seven::StopReason::invalid_opcode);
  EXPECT_EQ(jit_executor.compile_count(), 2u) << "add's block, then ud2's uncompilable-fallback marker";
  EXPECT_EQ(jit_executor.cache_size(), 2u);

  seven::CpuState interp_state = seed_state();
  seven::Memory interp_memory{};
  interp_memory.map(kBase, 0x1000);
  ASSERT_TRUE(interp_memory.write(kBase, bytes.data(), bytes.size()));
  seven::Executor interpreter{};
  const auto interp_result = interpreter.run(interp_state, interp_memory, 2);
  ASSERT_EQ(interp_result.reason, seven::StopReason::invalid_opcode);

  EXPECT_EQ(state.rip, interp_state.rip);
  EXPECT_EQ(result.retired, interp_result.retired);
}

TEST(KuberaJitExecutor, PushPopPrologueEpilogueShapeCompilesAsOneResidentBlock) {
  // push rbx ; add eax, ecx ; pop rbx -- the exact shape a real non-leaf function's prologue/
  // epilogue takes around its body. Before PUSH/POP had native codegen, PUSH wasn't even
  // callout-eligible (can_fault() flags it, same as CALL/RET), so this would have permanently
  // fragmented into three cache entries on every single visit. Proves it's now one block, stays
  // cached, and matches the interpreter.
  const std::vector<std::uint8_t> bytes = {
      0x53,        // push rbx
      0x01, 0xC8,  // add eax, ecx
      0x5B,        // pop rbx
  };
  seven::Memory memory{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
  memory.map(kStackTop - 0x1000, 0x2000);

  seven::CpuState state = seed_state();
  seven_jit::JitExecutor jit_executor;
  for (int i = 0; i < 10; ++i) {
    state.rip = kBase;
    const auto result = jit_executor.run(state, memory, 3);
    ASSERT_EQ(result.reason, seven::StopReason::execution_limit);
  }
  EXPECT_EQ(jit_executor.cache_size(), 1u);
  EXPECT_EQ(jit_executor.compile_count(), 1u);

  seven::CpuState interp_state = seed_state();
  seven::Memory interp_memory{};
  interp_memory.map(kBase, 0x1000);
  ASSERT_TRUE(interp_memory.write(kBase, bytes.data(), bytes.size()));
  interp_memory.map(kStackTop - 0x1000, 0x2000);
  seven::Executor interpreter{};
  for (int i = 0; i < 10; ++i) {
    interp_state.rip = kBase;
    const auto result = interpreter.run(interp_state, interp_memory, 3);
    ASSERT_EQ(result.reason, seven::StopReason::execution_limit);
  }

  for (std::size_t i = 0; i < 8; ++i) {
    EXPECT_EQ(state.gpr[i], interp_state.gpr[i]) << "gpr[" << i << "]";
  }
  EXPECT_EQ(state.gpr[4], kStackTop) << "rsp restored to its pre-push value after the matching pop";
  EXPECT_EQ(state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask);
}

TEST(KuberaJitExecutor, HintCacheEngagesAcrossHotCallReturnLoop) {
  // call callee ; sub ecx, 1 ; jne loop_start, callee: add eax, ebx ; ret -- lifts into three cache
  // entries (CALL and RET both end a block, same as the single-call-site test above), but here the
  // same three entries get revisited every pass, exactly the "hot call-graph boundary" block
  // chaining targets. Lap 1 is all cache_.find() misses; lap 2's first lookup (back to the
  // call-site) is also a miss, since that edge hasn't been recorded yet, but every lookup after
  // that resolves via the successor hint -- converges to 3*kIterations - 4 total hits.
  constexpr std::uint64_t kCallee = kBase + 0x100;
  constexpr std::uint64_t kStack2 = 0x6000;
  const std::vector<std::uint8_t> caller_bytes = {
      0xE8, 0xFB, 0x00, 0x00, 0x00,  // call kCallee (disp32 = kCallee - (kBase+5))
      0x83, 0xE9, 0x01,              // sub ecx, 1
      0x75, 0xF6,                    // jne loop_start (rel8 = -10, back to the call)
  };
  const std::vector<std::uint8_t> callee_bytes = {
      0x01, 0xD8,  // add eax, ebx
      0xC3,        // ret
  };
  constexpr std::uint32_t kIterations = 50;

  seven::Memory jit_memory{};
  jit_memory.map(kBase, 0x1000);
  ASSERT_TRUE(jit_memory.write(kBase, caller_bytes.data(), caller_bytes.size()));
  ASSERT_TRUE(jit_memory.write(kCallee, callee_bytes.data(), callee_bytes.size()));
  jit_memory.map(kStack2 - 0x1000, 0x2000);
  seven::CpuState jit_state = seed_state();
  jit_state.gpr[4] = kStack2;
  jit_state.gpr[1] = kIterations;  // ecx
  seven_jit::JitExecutor jit_executor;
  const auto jit_result = jit_executor.run(jit_state, jit_memory, kIterations * 5u);
  ASSERT_EQ(jit_result.reason, seven::StopReason::execution_limit);

  EXPECT_EQ(jit_executor.cache_size(), 3u) << "call-site, callee, and the back-edge target stay three entries";
  EXPECT_EQ(jit_executor.compile_count(), 3u) << "no entry should need recompiling across laps";
  EXPECT_EQ(jit_executor.hint_hit_count(), 3u * kIterations - 4u);

  seven::Memory interp_memory{};
  interp_memory.map(kBase, 0x1000);
  ASSERT_TRUE(interp_memory.write(kBase, caller_bytes.data(), caller_bytes.size()));
  ASSERT_TRUE(interp_memory.write(kCallee, callee_bytes.data(), callee_bytes.size()));
  interp_memory.map(kStack2 - 0x1000, 0x2000);
  seven::CpuState interp_state = seed_state();
  interp_state.gpr[4] = kStack2;
  interp_state.gpr[1] = kIterations;
  seven::Executor interpreter{};
  const auto interp_result = interpreter.run(interp_state, interp_memory, kIterations * 5u);
  ASSERT_EQ(interp_result.reason, seven::StopReason::execution_limit);

  EXPECT_EQ(jit_state.gpr[0], interp_state.gpr[0]) << "eax";
  EXPECT_EQ(jit_state.gpr[1], interp_state.gpr[1]) << "ecx";
  EXPECT_EQ(jit_state.gpr[4], interp_state.gpr[4]) << "rsp";
  EXPECT_EQ(jit_state.gpr[4], kStack2) << "rsp back to its pre-call value after every matched call/ret pair";
  EXPECT_EQ(jit_state.rip, interp_state.rip);
}

TEST(KuberaJitExecutor, HintedSuccessorStillDetectsSelfModifyingWriteBeforeReuse) {
  // Two blocks chained by a successor hint -- block1 (jmp) into block2 (sub ecx,1 ; jne block1) --
  // on different pages so invalidation is provably scoped to the one that actually changed, the
  // same page-granularity SelfModifyingWriteOnUnrelatedPageDoesNotEvictCachedBlock proves for the
  // plain cache_.find() path. After a warmup lap records and USES block1's hint for block2, block2
  // gets self-modified in place (sub becomes add -- observably different, not just a stray byte).
  // A second run() reaches block2 via that same hint; if the hint path skipped its own
  // cache_entry_stale() check, this would silently keep running the stale sub. It doesn't: ecx
  // proves the new add ran, and compile_count() proves it was a genuine recompile, not a lucky
  // coincidence -- the load-bearing property CacheEntry::SuccessorHint's doc comment claims.
  constexpr std::uint64_t kBlock2 = kBase + 0x2000;
  const std::vector<std::uint8_t> block1_bytes = {
      0xE9, 0xFB, 0x1F, 0x00, 0x00,  // jmp kBlock2 (disp32 = kBlock2 - (kBase+5))
  };
  const std::vector<std::uint8_t> block2_sub_bytes = {
      0x83, 0xE9, 0x01,                    // sub ecx, 1
      0x0F, 0x85, 0xF7, 0xDF, 0xFF, 0xFF,  // jne kBase (disp32 = kBase - (kBlock2+9))
  };
  const std::vector<std::uint8_t> block2_add_bytes = {
      0x83, 0xC1, 0x01,                    // add ecx, 1 -- same length, opposite direction
      0x0F, 0x85, 0xF7, 0xDF, 0xFF, 0xFF,  // jne kBase, unchanged
  };

  seven::Memory jit_memory{};
  jit_memory.map(kBase, 0x1000);
  jit_memory.map(kBlock2, 0x1000);
  ASSERT_TRUE(jit_memory.write(kBase, block1_bytes.data(), block1_bytes.size()));
  ASSERT_TRUE(jit_memory.write(kBlock2, block2_sub_bytes.data(), block2_sub_bytes.size()));

  seven::CpuState jit_state = seed_state();
  jit_state.gpr[1] = 3;  // ecx -- 3 laps before jne stops taking the back edge
  seven_jit::JitExecutor jit_executor;
  ASSERT_EQ(jit_executor.run(jit_state, jit_memory, 9).reason, seven::StopReason::execution_limit);
  EXPECT_EQ(jit_executor.compile_count(), 2u) << "block1 and block2, each compiled exactly once so far";
  EXPECT_GT(jit_executor.hint_hit_count(), 0u) << "the warmup lap must have actually exercised the hint";

  // Rewrite block2 in place -- sub becomes add. Same page, same length, only the opcode differs.
  ASSERT_TRUE(jit_memory.write(kBlock2, block2_add_bytes.data(), block2_add_bytes.size()));

  jit_state.rip = kBase;
  jit_state.gpr[1] = 100;  // ecx -- clean value for the post-SMC assertion below
  ASSERT_EQ(jit_executor.run(jit_state, jit_memory, 12).reason, seven::StopReason::execution_limit);
  EXPECT_EQ(jit_executor.compile_count(), 3u)
      << "block2 must have been recompiled -- reusing the stale hinted entry would leave this at 2";
  EXPECT_EQ(static_cast<std::uint32_t>(jit_state.gpr[1]), 104u)
      << "4 laps of the new add, not the stale sub -- proves the hint path re-validated staleness "
         "instead of trusting the old compiled block2";

  seven::Memory interp_memory{};
  interp_memory.map(kBase, 0x1000);
  interp_memory.map(kBlock2, 0x1000);
  ASSERT_TRUE(interp_memory.write(kBase, block1_bytes.data(), block1_bytes.size()));
  ASSERT_TRUE(interp_memory.write(kBlock2, block2_add_bytes.data(), block2_add_bytes.size()));
  seven::CpuState interp_state = seed_state();
  interp_state.gpr[1] = 100;
  seven::Executor interpreter{};
  ASSERT_EQ(interpreter.run(interp_state, interp_memory, 12).reason, seven::StopReason::execution_limit);

  EXPECT_EQ(jit_state.gpr[1], interp_state.gpr[1]);
  EXPECT_EQ(jit_state.rip, interp_state.rip);
}

TEST(KuberaJitExecutor, RecycleDropsCacheAndStillMatchesInterpreterAfterward) {
  // recycle() is the bulk-reclamation alternative to releasing individual compiled functions (see
  // RuntimeKeepalive in block_compiler.cpp for why the latter is disabled) -- it has to actually
  // drop every cache entry (proving the old JitRuntime's last references go away, so it can be
  // freed) and every future compile still has to work correctly against the freshly-reset
  // BlockCompiler underneath, not just "not crash".
  const std::vector<std::uint8_t> bytes = {
      0x01, 0xC8,        // add eax, ecx
      0x29, 0xD3,        // sub ebx, edx
      0x48, 0x01, 0xD8,  // add rax, rbx
  };

  seven::Memory jit_memory{};
  jit_memory.map(kBase, 0x1000);
  ASSERT_TRUE(jit_memory.write(kBase, bytes.data(), bytes.size()));

  seven_jit::JitExecutor jit_executor;
  seven::CpuState jit_state = seed_state();
  ASSERT_EQ(jit_executor.run(jit_state, jit_memory, 3).reason, seven::StopReason::execution_limit);
  ASSERT_GT(jit_executor.cache_size(), 0u);
  const auto compiles_before_recycle = jit_executor.compile_count();

  jit_executor.recycle();
  EXPECT_EQ(jit_executor.cache_size(), 0u) << "recycle() must drop every cache entry, not just reset diagnostics";

  // Re-run from the same rip on a fresh Memory (the recycled JitExecutor has no notion of "this
  // address used to be compiled" anymore -- that's the whole point) and confirm it still produces
  // a genuine, freshly-compiled, correct result rather than silently falling back to something
  // broken.
  jit_memory.unmap(kBase, 0x1000);
  jit_memory.map(kBase, 0x1000);
  ASSERT_TRUE(jit_memory.write(kBase, bytes.data(), bytes.size()));
  jit_state = seed_state();
  ASSERT_EQ(jit_executor.run(jit_state, jit_memory, 3).reason, seven::StopReason::execution_limit);
  EXPECT_GT(jit_executor.compile_count(), compiles_before_recycle)
      << "the post-recycle run must have actually recompiled, not reused stale state";

  seven::Memory interp_memory{};
  interp_memory.map(kBase, 0x1000);
  ASSERT_TRUE(interp_memory.write(kBase, bytes.data(), bytes.size()));
  seven::CpuState interp_state = seed_state();
  seven::Executor interpreter{};
  ASSERT_EQ(interpreter.run(interp_state, interp_memory, 3).reason, seven::StopReason::execution_limit);

  for (std::size_t i = 0; i < 8; ++i) {
    EXPECT_EQ(jit_state.gpr[i], interp_state.gpr[i]) << "gpr[" << i << "]";
  }
  EXPECT_EQ(jit_state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask);
}

// The two tests below exist to pin down, through actually-compiled native code rather than just
// reading block_compiler.cpp's emit_mem_call, that the JIT-visible fast-path memory TLB
// (seven::Memory::jit_tlb) can never be used to read or write a byte the interpreter's own
// permission checks would have refused. Both warm a jit_tlb slot for a page via one compiled
// access, then mutate that page's mapping (reprotect/unmap) -- which Memory documents as always
// clearing jit_tlb -- and rerun the exact same cached CompiledBlock, so the second access has to
// go through the fast path's TLB-tag comparison for real, not just the slow path a fresh compile
// would always take anyway.
TEST(KuberaJitExecutor, FastPathWriteIsBlockedAfterReprotectToReadOnly) {
  constexpr std::uint64_t kTarget = 0x2000;
  const std::vector<std::uint8_t> bytes = {0x89, 0x03};  // mov [rbx], eax

  seven::Memory memory{};
  memory.map(kBase, 0x1000);
  memory.map(kTarget, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));

  seven::CpuState state = seed_state();
  state.gpr[3] = kTarget;  // rbx
  seven_jit::JitExecutor jit_executor;

  // First pass: page is still read-write, the write succeeds via the slow-path trampoline, which
  // warms jit_tlb for kTarget's page as a side effect (see refresh_jit_tlb_slot).
  state.rip = kBase;
  ASSERT_EQ(jit_executor.run(state, memory, 1).reason, seven::StopReason::execution_limit);
  ASSERT_EQ(jit_executor.cache_size(), 1u);

  memory.reprotect(kTarget, 0x1000, static_cast<seven::MemoryPermissionMask>(seven::MemoryPermission::read));

  // Second pass reuses the exact same cached CompiledBlock (no self-modifying write happened, so
  // nothing invalidates the cache entry) -- if the fast path trusted a stale cached permission
  // byte instead of noticing jit_tlb was cleared, this write would silently succeed against a
  // page the guest can no longer write to. Snapshot what pass 1 already wrote first -- the page
  // still holds that value either way, this is only checking pass 2 never landed on top of it.
  std::uint8_t before[4] = {};
  ASSERT_TRUE(memory.read(kTarget, before, sizeof(before)));

  state.rip = kBase;
  state.gpr[0] = 0x41414141u;  // eax -- a recognizable value the read-only page must never see
  const auto result = jit_executor.run(state, memory, 1);
  EXPECT_EQ(result.reason, seven::StopReason::page_fault);

  std::uint8_t after[4] = {};
  ASSERT_TRUE(memory.read(kTarget, after, sizeof(after)));
  EXPECT_EQ(after[0], before[0]);
  EXPECT_EQ(after[1], before[1]);
  EXPECT_EQ(after[2], before[2]);
  EXPECT_EQ(after[3], before[3]);
  EXPECT_NE(after[0], 0x41u) << "the blocked write must not have landed";
}

TEST(KuberaJitExecutor, FastPathReadIsBlockedAfterUnmap) {
  constexpr std::uint64_t kTarget = 0x2000;
  const std::vector<std::uint8_t> bytes = {0x8B, 0x03};  // mov eax, [rbx]

  seven::Memory memory{};
  memory.map(kBase, 0x1000);
  memory.map(kTarget, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));

  seven::CpuState state = seed_state();
  state.gpr[3] = kTarget;  // rbx
  seven_jit::JitExecutor jit_executor;

  // First pass warms jit_tlb for kTarget's page via the slow-path read trampoline.
  state.rip = kBase;
  ASSERT_EQ(jit_executor.run(state, memory, 1).reason, seven::StopReason::execution_limit);
  ASSERT_EQ(jit_executor.cache_size(), 1u);

  // unmap() erases the underlying PageEntry outright -- a jit_tlb slot still pointing at its old
  // host_data would be a genuine dangling-pointer read, not just a logically-stale permission
  // check, if unmap() didn't clear jit_tlb before erasing.
  memory.unmap(kTarget, 0x1000);

  state.rip = kBase;
  const auto result = jit_executor.run(state, memory, 1);
  EXPECT_EQ(result.reason, seven::StopReason::page_fault);
}

TEST(KuberaJitExecutor, CompiledConditionalJumpDoesNotLeakGuestDirectionFlagIntoHost) {
  // BlockCompiler's Jcc codegen restores the WHOLE guest rflags word into native EFLAGS via
  // push+popfq so real hardware can evaluate the branch condition. That's fine for the
  // condition-code bits it actually needs, but DF (unlike TF/IF/reserved bits, which are either
  // forced or ignored at ring 3) is fully guest-controlled and is NOT restored afterward. Left set,
  // the real CPU's direction flag stays 1 for every rep movs/stos-based operation the host runs
  // next on this thread -- including CRT/STL internals -- silently running them backwards. This
  // reproduced as genuine heap corruption in seven-fuzzer's --jit lane: a guest with rflags.DF=1
  // executing nothing more exotic than a short conditional jump would corrupt an unrelated heap
  // allocation the next time the host happened to free one nearby.
  const std::vector<std::uint8_t> bytes = {0x74, 0x02};  // jz +2 (not taken here; ZF is clear)
  seven::Memory memory{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));

  seven::CpuState state = seed_state();
  state.rflags = seven::kFlagDF;  // ZF clear, DF set -- guest fully controls this via `std`.
  seven_jit::JitExecutor jit_executor;
  constexpr std::size_t kAmpleLimit = 64;
  // Only 2 bytes are written, so the lifter's natural block fills the rest from this page's zero
  // bytes ("add [rax],al"), which isn't natively compilable and faults on whatever's in rax --
  // same shape as SelfModifyingWriteViaCompiledCodeInvalidatesCache above. That fault is what
  // forces this call through the real compiled Jcc rather than interpreter fallback, and reliably
  // caps it at exactly the one retired instruction this test cares about.
  ASSERT_EQ(jit_executor.run(state, memory, kAmpleLimit).reason, seven::StopReason::page_fault);

  const std::uint64_t host_eflags = __readeflags();
  EXPECT_EQ(host_eflags & seven::kFlagDF, 0u)
      << "compiled Jcc left the guest's DF set in the REAL host EFLAGS after returning";
}

TEST(KuberaJitExecutor, DivideErrorInsideABlockMatchesTheInterpreter) {
  // DIV is in can_fault()'s explicit list, so classify_callout declines it and the block simply
  // ends before it, leaving the #DE to the interpreter. Pinning that down here because the JIT
  // reports a stop reason of its own for an early block exit, and it would be easy to regress into
  // reporting a page fault for a divide error the day DIV stops being excluded.
  const std::vector<std::uint8_t> bytes = {
      0x01, 0xC8,  // add eax, ecx     (compiled natively, so the block is a real block)
      0xF7, 0xF3,  // div ebx          (callout; ebx is zeroed below)
  };

  const auto seed = [] {
    auto state = seed_state();
    state.gpr[0] = 1;  // rax
    state.gpr[1] = 0;  // rcx, so the add leaves rax at 1
    state.gpr[2] = 0;  // rdx
    state.gpr[3] = 0;  // rbx, the divisor
    return state;
  };

  seven::Memory jit_memory{};
  jit_memory.map(kBase, 0x1000);
  ASSERT_TRUE(jit_memory.write(kBase, bytes.data(), bytes.size()));
  seven_jit::JitExecutor jit_executor;
  seven::CpuState jit_state = seed();
  const auto jit_result = jit_executor.run(jit_state, jit_memory, 2);

  seven::Memory interp_memory{};
  interp_memory.map(kBase, 0x1000);
  ASSERT_TRUE(interp_memory.write(kBase, bytes.data(), bytes.size()));
  seven::CpuState interp_state = seed();
  seven::Executor interpreter{};
  const auto interp_result = interpreter.run(interp_state, interp_memory, 2);

  EXPECT_EQ(interp_result.reason, seven::StopReason::divide_error) << "sanity: the interpreter must #DE here";
  EXPECT_EQ(jit_result.reason, interp_result.reason);
  EXPECT_EQ(jit_state.rip, interp_state.rip) << "rip must be left at the faulting instruction either way";
}

TEST(KuberaJitExecutor, CacheEntryIsNotReusedAcrossAnExecutionModeChange) {
  // The cache is keyed on rip alone and staleness is page-epoch based, so nothing about switching
  // bitness at the same address changed anything the entry looked at. These bytes decode to
  // different instructions in 64-bit and 32-bit mode, so reusing the entry ran the wrong ones.
  const std::vector<std::uint8_t> bytes = {
      0x48, 0x01, 0xC8,  // 64-bit: add rax, rcx     32-bit: dec eax / add eax, ecx
  };

  seven::Memory memory{};
  memory.map(kBase, 0x1000);
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));

  seven_jit::JitExecutor jit;
  seven::CpuState long_state = seed_state();
  (void)jit.run(long_state, memory, 1);

  seven::CpuState compat_state = seed_state();
  compat_state.mode = seven::ExecutionMode::compat32;
  (void)jit.run(compat_state, memory, 1);

  seven::Memory interp_memory{};
  interp_memory.map(kBase, 0x1000);
  ASSERT_TRUE(interp_memory.write(kBase, bytes.data(), bytes.size()));
  seven::CpuState interp_state = seed_state();
  interp_state.mode = seven::ExecutionMode::compat32;
  seven::Executor interpreter{};
  (void)interpreter.run(interp_state, interp_memory, 1);

  EXPECT_EQ(compat_state.rip, interp_state.rip) << "the 32-bit run must not reuse the 64-bit block";
  for (std::size_t i = 0; i < 8; ++i) {
    EXPECT_EQ(compat_state.gpr[i], interp_state.gpr[i]) << "gpr[" << i << "]";
  }
}

TEST(KuberaJitExecutor, ATakenLoopInThirtyTwoBitModeEndsTheBlock) {
  // classify_branch claims the _64_ECX/_64_RCX and _REL8_64 forms of LOOP/JECXZ/JRCXZ, on the
  // stated assumption that nothing else is reachable. But compile_at decodes at whatever bitness
  // state.mode says, and a guest sets state.mode itself with a far jmp/call/retf or sysexit/sysret,
  // so the 16- and 32-bit forms are reachable too. Those pass every callout gate -- the flow_control
  // stub calls them NEXT, they have no memory operand so can_fault is false, and they aren't trap
  // kind -- so the bridge inlined them. The handler set rip to the branch target and reported
  // success, and the block carried on executing the instructions after the branch anyway.
  const std::vector<std::uint8_t> bytes = {
      0x01, 0xC8,  // add eax, ecx
      0xE2, 0x02,  // loop +2  -> kBase + 6, taken while ecx stays nonzero
      0x01, 0xC8,  // add eax, ecx   -- unreachable once the loop is taken
      0xF4,        // hlt
  };

  const auto seed = [] {
    seven::CpuState state{};
    state.mode = seven::ExecutionMode::compat32;
    state.rip = kBase;
    state.rflags = 0x202;
    state.gpr[0] = 0;  // eax
    state.gpr[1] = 2;  // ecx: one decrement leaves it nonzero, so the branch is taken
    return state;
  };

  seven::Memory jit_memory{};
  jit_memory.map(kBase, 0x1000);
  ASSERT_TRUE(jit_memory.write(kBase, bytes.data(), bytes.size()));
  seven::CpuState jit_state = seed();
  seven_jit::JitExecutor jit;
  const auto jit_result = jit.run(jit_state, jit_memory, 4);

  seven::Memory interp_memory{};
  interp_memory.map(kBase, 0x1000);
  ASSERT_TRUE(interp_memory.write(kBase, bytes.data(), bytes.size()));
  seven::CpuState interp_state = seed();
  seven::Executor interpreter{};
  const auto interp_result = interpreter.run(interp_state, interp_memory, 4);

  EXPECT_EQ(interp_state.gpr[0], 2u) << "sanity: the skipped add must not have run";
  EXPECT_EQ(jit_result.reason, interp_result.reason);
  EXPECT_EQ(jit_state.rip, interp_state.rip);
  EXPECT_EQ(jit_state.gpr[0], interp_state.gpr[0]) << "eax: an instruction past a taken loop ran";
  EXPECT_EQ(jit_state.gpr[1], interp_state.gpr[1]) << "ecx";
}

TEST(KuberaJitExecutor, AStoreIntoTheBlockStillRunningIsSeenByTheRestOfIt) {
  // Staleness is only checked when run() picks a cache entry, never again once the block is
  // executing. A compiled store that lands on the block's own page bumps the page epoch correctly,
  // but every instruction after it in the same block still runs the semantics compiled from the
  // pre-store bytes. x86 requires the opposite -- a store into the instruction stream ahead of you
  // takes effect -- and the interpreter, which re-decodes per instruction, gets it right.
  const std::vector<std::uint8_t> bytes = {
      0x01, 0x03,  // add dword ptr [rbx], eax   -- rbx points at the next instruction
      0x01, 0xC8,  // add eax, ecx               -- rewritten to `sub eax, ecx` by the store above
      0xF4,        // hlt   -- ends the block right here, so it is exactly the two above
      0x90,        // padding, so the dword the store touches is fully inside this block
  };

  const auto seed = [] {
    seven::CpuState state{};
    state.mode = seven::ExecutionMode::long64;
    state.rip = kBase;
    state.rflags = 0x202;
    state.gpr[0] = 0x28;      // eax: turns the 0x01 opcode byte at kBase+2 into 0x29
    state.gpr[1] = 5;         // ecx
    state.gpr[3] = kBase + 2; // rbx
    return state;
  };

  seven::Memory jit_memory{};
  jit_memory.map(kBase, 0x1000, seven::kMemoryPermissionAll);
  ASSERT_TRUE(jit_memory.write(kBase, bytes.data(), bytes.size()));
  seven::CpuState jit_state = seed();
  seven_jit::JitExecutor jit;
  (void)jit.run(jit_state, jit_memory, 2);
  // One compile per instruction: the store ends its block, so the rewritten instruction after it
  // is picked up by a fresh cache lookup that re-checks the page epoch. A single compile covering
  // both is the broken shape.
  EXPECT_EQ(jit.compile_count(), 2u) << "a store has to end the block it is in";

  seven::Memory interp_memory{};
  interp_memory.map(kBase, 0x1000, seven::kMemoryPermissionAll);
  ASSERT_TRUE(interp_memory.write(kBase, bytes.data(), bytes.size()));
  seven::CpuState interp_state = seed();
  seven::Executor interpreter{};
  (void)interpreter.run(interp_state, interp_memory, 2);

  std::uint8_t rewritten = 0;
  ASSERT_TRUE(interp_memory.read(kBase + 2, &rewritten, 1));
  EXPECT_EQ(rewritten, 0x29) << "sanity: the store has to have rewritten the opcode byte";
  EXPECT_EQ(interp_state.gpr[0], 0x23u) << "sanity: the interpreter must run the rewritten sub";

  EXPECT_EQ(jit_state.gpr[0], interp_state.gpr[0])
      << "eax: the compiled block ran the instruction it was compiled from, not the one now there";
  EXPECT_EQ(jit_state.rip, interp_state.rip);
}

TEST(KuberaJitExecutor, AStoreIntoTheBlockStillRunningIsSeenAtAHighGuestAddressToo) {
  // Same contract as AStoreIntoTheBlockStillRunningIsSeenByTheRestOfIt above, run from an address
  // a real image would be loaded at. The guard that stops the block compares the written page
  // against the block's own page range, and those bounds were emitted as cmp immediates -- a form
  // that only exists up to 32 bits, so above 8TB the comparisons were silently dropped and the
  // guard fell through to "nothing changed" every time.
  constexpr std::uint64_t kHighBase = 0x0000'7FF8'0000'0000ull;
  const std::vector<std::uint8_t> bytes = {
      0x01, 0x03,  // add dword ptr [rbx], eax
      0x01, 0xC8,  // add eax, ecx  -- rewritten to `sub eax, ecx`
      0xF4,        // hlt
      0x90,
  };

  const auto seed = [] {
    seven::CpuState state{};
    state.mode = seven::ExecutionMode::long64;
    state.rip = kHighBase;
    state.rflags = 0x202;
    state.gpr[0] = 0x28;           // eax
    state.gpr[1] = 5;              // ecx
    state.gpr[3] = kHighBase + 2;  // rbx
    return state;
  };

  seven::Memory jit_memory{};
  jit_memory.map(kHighBase, 0x1000, seven::kMemoryPermissionAll);
  ASSERT_TRUE(jit_memory.write(kHighBase, bytes.data(), bytes.size()));
  seven::CpuState jit_state = seed();
  seven_jit::JitExecutor jit;
  (void)jit.run(jit_state, jit_memory, 2);
  EXPECT_EQ(jit.compile_count(), 2u) << "a store has to end the block it is in";

  seven::Memory interp_memory{};
  interp_memory.map(kHighBase, 0x1000, seven::kMemoryPermissionAll);
  ASSERT_TRUE(interp_memory.write(kHighBase, bytes.data(), bytes.size()));
  seven::CpuState interp_state = seed();
  seven::Executor interpreter{};
  (void)interpreter.run(interp_state, interp_memory, 2);

  std::uint8_t rewritten = 0;
  ASSERT_TRUE(interp_memory.read(kHighBase + 2, &rewritten, 1));
  EXPECT_EQ(rewritten, 0x29) << "sanity: the store has to have rewritten the opcode byte";
  EXPECT_EQ(interp_state.gpr[0], 0x23u) << "sanity: the interpreter must run the rewritten sub";

  EXPECT_EQ(jit_state.gpr[0], interp_state.gpr[0])
      << "eax: the compiled block ran the instruction it was compiled from, not the one now there";
  EXPECT_EQ(jit_state.rip, interp_state.rip);
}

TEST(KuberaJitExecutor, AStoreStraddlingIntoTheBlocksFirstPageIsSeenByTheRestOfIt) {
  // The in-block guard compared only the page of the store's FIRST byte against the block's own
  // page range. A store that starts on the page below the block and runs across the boundary into
  // it rewrites the block's own bytes while judging itself out of range, so the rest of the block
  // carried on executing the instructions it was compiled from. Only a straddling access reaches
  // this: the jit_tlb fast path refuses anything crossing a page, so the store always lands on the
  // slow path where the guard lives.
  constexpr std::uint64_t kLowPage = 0x2000;
  constexpr std::uint64_t kCodePage = 0x3000;
  const std::vector<std::uint8_t> bytes = {
      0x01, 0x03,  // add dword ptr [rbx], eax -- rbx = kCodePage-1, so this store spans both pages
      0x01, 0xC8,  // add eax, ecx  -- its opcode byte is what the store above rewrites
      0xF4,        // hlt
  };

  const auto seed = [] {
    seven::CpuState state{};
    state.mode = seven::ExecutionMode::long64;
    state.rip = kCodePage;
    state.rflags = 0x202;
    // The dword at kCodePage-1 reads back 00 01 03 01; +0x28000000 makes it 00 01 03 29, turning
    // the `add eax, ecx` two bytes in into `sub eax, ecx` and leaving everything else alone.
    state.gpr[0] = 0x2800'0000;    // eax
    state.gpr[1] = 5;              // ecx
    state.gpr[3] = kCodePage - 1;  // rbx
    return state;
  };

  seven::Memory jit_memory{};
  jit_memory.map(kLowPage, 0x1000, seven::kMemoryPermissionAll);
  jit_memory.map(kCodePage, 0x1000, seven::kMemoryPermissionAll);
  ASSERT_TRUE(jit_memory.write(kCodePage, bytes.data(), bytes.size()));
  seven::CpuState jit_state = seed();
  seven_jit::JitExecutor jit;
  (void)jit.run(jit_state, jit_memory, 2);
  EXPECT_EQ(jit.compile_count(), 2u) << "a store reaching into the block has to end the block it is in";

  seven::Memory interp_memory{};
  interp_memory.map(kLowPage, 0x1000, seven::kMemoryPermissionAll);
  interp_memory.map(kCodePage, 0x1000, seven::kMemoryPermissionAll);
  ASSERT_TRUE(interp_memory.write(kCodePage, bytes.data(), bytes.size()));
  seven::CpuState interp_state = seed();
  seven::Executor interpreter{};
  (void)interpreter.run(interp_state, interp_memory, 2);

  std::uint8_t rewritten = 0;
  ASSERT_TRUE(interp_memory.read(kCodePage + 2, &rewritten, 1));
  EXPECT_EQ(rewritten, 0x29) << "sanity: the straddling store has to have rewritten the opcode byte";
  EXPECT_EQ(interp_state.gpr[0], 0x27FF'FFFBull) << "sanity: the interpreter must run the rewritten sub";

  EXPECT_EQ(jit_state.gpr[0], interp_state.gpr[0])
      << "eax: the compiled block ran the instruction it was compiled from, not the one now there";
  EXPECT_EQ(jit_state.rip, interp_state.rip);
}

TEST(KuberaJitExecutor, AMaskedSimdStoreIntoTheBlockIsNotInlinedIntoIt) {
  // maskmovdqu writes up to 16 bytes at [rdi], but the destination is an implicit ES:[rDI] operand
  // rather than an OpKind::MEMORY one, so can_fault() reported false and the callout bridge happily
  // inlined it. The rest of the block then kept running the bytes it was compiled from even though
  // the store had just rewritten them, which the interpreter (re-decoding every instruction) does
  // not do. Same divergence the plain-store case above covers, reached by a path the SMC guard
  // could not see.
  const std::vector<std::uint8_t> bytes = {
      0x66, 0x0F, 0xF7, 0xC1,  // maskmovdqu xmm0, xmm1  -- rdi points at the next instruction
      0x01, 0xC8,              // add eax, ecx           -- rewritten to `sub eax, ecx`
      0xF4,                    // hlt
  };

  const auto seed = [] {
    seven::CpuState state{};
    state.mode = seven::ExecutionMode::long64;
    state.rip = kBase;
    state.rflags = 0x202;
    state.gpr[0] = 0x28;       // eax
    state.gpr[1] = 5;          // ecx
    state.gpr[7] = kBase + 4;  // rdi: the add right after the maskmovdqu
    // Every mask byte's MSB set, so all 16 bytes of the source are stored.
    for (int i = 0; i < 16; ++i) {
      state.vectors[1].value |= seven::SimdUint(0xFFu) << (i * 8);
    }
    // 29 C8 = sub eax, ecx ; F4 = hlt ; then nops, so the whole 16-byte store is well defined.
    const std::uint8_t replacement[16] = {0x29, 0xC8, 0xF4, 0x90, 0x90, 0x90, 0x90, 0x90,
                                          0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90};
    for (int i = 0; i < 16; ++i) {
      state.vectors[0].value |= seven::SimdUint(replacement[i]) << (i * 8);
    }
    return state;
  };

  seven::Memory jit_memory{};
  jit_memory.map(kBase, 0x1000, seven::kMemoryPermissionAll);
  ASSERT_TRUE(jit_memory.write(kBase, bytes.data(), bytes.size()));
  seven::CpuState jit_state = seed();
  seven_jit::JitExecutor jit;
  (void)jit.run(jit_state, jit_memory, 2);

  seven::Memory interp_memory{};
  interp_memory.map(kBase, 0x1000, seven::kMemoryPermissionAll);
  ASSERT_TRUE(interp_memory.write(kBase, bytes.data(), bytes.size()));
  seven::CpuState interp_state = seed();
  seven::Executor interpreter{};
  (void)interpreter.run(interp_state, interp_memory, 2);

  std::uint8_t rewritten = 0;
  ASSERT_TRUE(interp_memory.read(kBase + 4, &rewritten, 1));
  EXPECT_EQ(rewritten, 0x29) << "sanity: the masked store has to have rewritten the opcode byte";
  EXPECT_EQ(interp_state.gpr[0], 0x23u) << "sanity: the interpreter must run the rewritten sub";

  EXPECT_EQ(jit_state.gpr[0], interp_state.gpr[0])
      << "eax: the compiled block ran the instruction it was compiled from, not the one now there";
  EXPECT_EQ(jit_state.rip, interp_state.rip);
}

TEST(KuberaJitExecutor, SelfModifyingCodeRecyclesInsteadOfGrowingForever) {
  // A guest that rewrites the block it is about to run recompiles the same address every pass, and
  // individual compiled functions are never released (see block_compiler.cpp's RuntimeKeepalive
  // comment), so executable memory climbs for as long as the loop runs. cache_.size() never
  // notices -- insert_or_assign replaces the same key -- so the bound has to come from the compile
  // count, and it has to be enforced inside run(), since a guest need never leave one run() call.
  seven_jit::JitExecutor jit;
  seven::CpuState state{};
  seven::Memory memory{};
  state.mode = seven::ExecutionMode::long64;
  state.rip = kBase;
  state.rflags = 0x202;
  memory.map(kBase, 0x1000, seven::kMemoryPermissionAll);

  // A tiny threshold keeps the test fast; the mechanism is identical at the shipped default.
  jit.set_recycle_threshold(8);

  // mov eax, imm32 ; jmp $-5 -- the store below rewrites the immediate each pass, so the block at
  // kBase is a different block every time and has to be recompiled.
  const auto code = seven::parse_hex_bytes("B8 00 00 00 00 EB F9");
  ASSERT_TRUE(memory.write(kBase, code.data(), code.size()));

  for (int pass = 0; pass < 40; ++pass) {
    const std::uint32_t imm = 0x1000u + static_cast<std::uint32_t>(pass);
    ASSERT_TRUE(memory.write(kBase + 1, &imm, sizeof(imm)));
    state.rip = kBase;
    const auto result = jit.run(state, memory, 2);
    // execution_limit is the expected stop here -- the block is exactly the two instructions the
    // budget allows, and the loop never terminates on its own.
    ASSERT_EQ(result.reason, seven::StopReason::execution_limit) << "pass " << pass;
  }

  EXPECT_GT(jit.auto_recycle_count(), 0u) << "the compile count has to trip the bound on its own";
  EXPECT_LE(jit.cache_size(), 2u) << "a recycle drops every entry, so the cache never accumulates";
}

TEST(KuberaJitExecutor, TheRecycleBoundCountsEveryBlockTheCompilerActuallyEmitted) {
  // compile_at runs the compiler twice for a span it can cover completely: once to find out how
  // much compiles with no flags elided, then again with the liveness masks applied. Both emit real
  // executable memory that lives until the next recycle, so counting compile requests rather than
  // emitted blocks let a guest hold twice the executable memory the threshold names.
  seven_jit::JitExecutor jit;
  seven::CpuState state{};
  seven::Memory memory{};
  state.mode = seven::ExecutionMode::long64;
  state.rip = kBase;
  state.rflags = 0x202;
  memory.map(kBase, 0x1000, seven::kMemoryPermissionAll);

  jit.set_recycle_threshold(2);

  // 128 x `add rax, 1`, which the lifter takes 32 at a time -- four fully covered spans at four
  // distinct addresses, so every one of them is a fresh compile.
  std::vector<std::uint8_t> code;
  for (int i = 0; i < 128; ++i) {
    for (const std::uint8_t byte : {0x48, 0x83, 0xC0, 0x01}) code.push_back(byte);
  }
  ASSERT_TRUE(memory.write(kBase, code.data(), code.size()));

  const auto result = jit.run(state, memory, 128);
  ASSERT_EQ(result.reason, seven::StopReason::execution_limit);
  EXPECT_EQ(state.gpr[0], 128u);

  // Two blocks per compile against a threshold of two means every compile after the first has to be
  // preceded by a recycle. Counting requests instead gave one recycle across the same four.
  EXPECT_EQ(jit.auto_recycle_count(), 3u);
}

TEST(JitExecutor, ReusingOneJitAcrossTwoMemoriesDoesNotReuseTheirBlocks) {
  // A cached block is judged fresh by comparing its recorded page epochs against the Memory it is
  // handed, and those counters are per-Memory and all start near zero. Handed a second Memory, an
  // entry compiled from the first one's bytes matched on epoch and ran native code for instructions
  // that were not there any more.
  seven_jit::JitExecutor jit{};
  seven::CpuState state{};
  state.mode = seven::ExecutionMode::long64;
  state.rflags = 0x202;

  seven::Memory first{};
  first.map(kBase, 0x1000, seven::kMemoryPermissionAll);
  const auto add_then_halt = seven::parse_hex_bytes("48 83 C0 05 F4");  // add rax, 5 ; hlt
  ASSERT_TRUE(first.write(kBase, add_then_halt.data(), add_then_halt.size()));
  state.rip = kBase;
  state.gpr[0] = 0;
  ASSERT_EQ(jit.run(state, first, 8).reason, seven::StopReason::halted);
  ASSERT_EQ(state.gpr[0], 5u);

  seven::Memory second{};
  second.map(kBase, 0x1000, seven::kMemoryPermissionAll);
  const auto sub_then_halt = seven::parse_hex_bytes("48 83 E8 05 F4");  // sub rax, 5 ; hlt
  ASSERT_TRUE(second.write(kBase, sub_then_halt.data(), sub_then_halt.size()));
  state.rip = kBase;
  state.gpr[0] = 100;
  ASSERT_EQ(jit.run(state, second, 8).reason, seven::StopReason::halted);
  EXPECT_EQ(state.gpr[0], 95u) << "the second memory ran the first memory's compiled block";
}

TEST(KuberaJitExecutor, AnMmioCallbackReenteringRunCannotRecycleTheBlockItIsInside) {
  // recycle() frees the JitRuntime every compiled block's executable memory lives in, and its
  // documented precondition is that no block from this executor is anywhere on the call stack.
  // run()'s automatic recycle satisfies that by only firing at the top of its own dispatch loop --
  // which holds for one level and breaks the moment run() is re-entered.
  //
  // It is re-entrant here because jit_bypass_eligible gates on Memory::has_access_hooks(), and that
  // flag counts access hooks only. MMIO regions and passthroughs are not access hooks, so the JIT
  // runs compiled blocks in exactly the configurations where a host callback fires mid-block. A
  // compiled memory operand aimed at an MMIO address reaches on_read from inside the block, and if
  // that callback calls back into run(), the nested dispatch loop frees the executable memory the
  // outer frame is going to return into.
  constexpr std::uint64_t kMmio = 0x9000;

  seven::Memory memory{};
  memory.map(kBase, 0x1000);
  memory.map(kStackTop - 0x1000, 0x2000);

  // add rax, [rbx] ; hlt -- the hlt bounds the block, the add is what reaches MMIO.
  const auto code = seven::parse_hex_bytes("48 03 03 F4");
  ASSERT_TRUE(memory.write(kBase, code.data(), code.size()));

  seven_jit::JitExecutor jit;
  jit.set_recycle_threshold(1);  // so the nested dispatch loop trips it on its very first iteration

  seven::CpuState nested_state{};
  nested_state.mode = seven::ExecutionMode::long64;
  nested_state.rip = kBase;
  nested_state.rflags = 0x202;
  nested_state.gpr[4] = kStackTop - 0x100;

  bool reentered = false;
  std::size_t recycles_seen_during_block = 0;

  const auto id = memory.map_mmio(
      kMmio, 0x1000,
      [&](std::uint64_t, void* dst, std::size_t size) {
        std::memset(dst, 0, size);
        if (!reentered) {
          reentered = true;
          // A host device model calling back into the guest -- the whole point of an MMIO hook.
          nested_state.rip = kBase;
          (void)jit.run(nested_state, memory, 1);
          recycles_seen_during_block = jit.auto_recycle_count();
        }
        return true;
      },
      [](std::uint64_t, const void*, std::size_t) { return true; });
  ASSERT_NE(id, 0u);

  seven::CpuState state{};
  state.mode = seven::ExecutionMode::long64;
  state.rip = kBase;
  state.rflags = 0x202;
  state.gpr[0] = 7;      // rax
  state.gpr[3] = kMmio;  // rbx
  state.gpr[4] = kStackTop - 0x800;

  (void)jit.run(state, memory, 2);

  ASSERT_TRUE(reentered) << "the MMIO read has to have come from inside a compiled block";
  EXPECT_EQ(recycles_seen_during_block, 0u)
      << "a recycle ran while a compiled block was still on the stack";
}

TEST(KuberaJitExecutor, ContextSyncCallbacksKeepTheJitOutOfTheFastPath) {
  // set_context_read_callback/set_context_write_callback are per-instruction machinery: step_impl
  // pulls state in before the handler and pushes it back out after. examples/live_context_windows.hpp
  // uses them to mirror a real suspended thread's registers, so the emulator operates on live state.
  //
  // jit_bypass_eligible is supposed to answer "is it safe to run a span without going through
  // step() at all", but it only asked about hooks, the trap flag and DR7. A compiled block therefore
  // ran against a CpuState nobody had refreshed and threw away every register write it made, and the
  // whole live-context bridge quietly did nothing for as long as the block lasted.
  seven::Memory memory{};
  memory.map(kBase, 0x1000);
  // add rax, rcx ; add rax, rcx ; hlt -- two instructions the compiler covers, then a block end.
  const auto code = seven::parse_hex_bytes("48 01 C8 48 01 C8 F4");
  ASSERT_TRUE(memory.write(kBase, code.data(), code.size()));

  seven_jit::JitExecutor jit;
  int read_calls = 0;
  jit.interpreter().set_context_read_callback([&](seven::CpuState& s) {
    ++read_calls;
    s.gpr[0] = 100;  // the "real" rax, re-read before every instruction
    return true;
  });

  seven::CpuState state{};
  state.mode = seven::ExecutionMode::long64;
  state.rip = kBase;
  state.rflags = 0x202;
  state.gpr[0] = 0;
  state.gpr[1] = 5;  // rcx

  (void)jit.run(state, memory, 2);

  EXPECT_EQ(read_calls, 2) << "the sync callback has to run once per instruction";
  EXPECT_EQ(state.gpr[0], 105u) << "each instruction must start from the freshly synced rax";
}

// CacheEntry::successor_hints holds raw CacheEntry* into cache_. Copying or moving a JitExecutor
// would carry those pointers into a second map while they still name the first one's entries, so
// the block-chaining fast path would run the wrong executor's compiled code and dangle as soon as
// the original went away. Nothing declares that today -- it falls out of BlockCompiler deleting its
// copy constructor, which also suppresses its implicit move. That is load-bearing rather than
// incidental, so if someone gives BlockCompiler a move constructor this should fail and say why.
static_assert(!std::is_copy_constructible_v<seven_jit::JitExecutor>,
              "JitExecutor must stay non-copyable: successor_hints would point into the source's cache");
static_assert(!std::is_move_constructible_v<seven_jit::JitExecutor>,
              "JitExecutor must stay non-movable: successor_hints would point into the source's cache");
static_assert(!std::is_copy_assignable_v<seven_jit::JitExecutor>, "same reason");
static_assert(!std::is_move_assignable_v<seven_jit::JitExecutor>, "same reason");

TEST(KuberaJitExecutor, AnExplicitRecycleFromInsideABlockIsDeferredNotHonouredImmediately) {
  // recycle() is public, and its precondition is that no compiled block is on the call stack. A
  // host device model calling it from an MMIO callback breaks that the same way run()'s automatic
  // recycle did through re-entrancy: it frees the executable memory the block making the call is
  // about to return into. It is deferred to the top of the dispatch loop instead, which is the one
  // point where nothing from the runtime is executing.
  constexpr std::uint64_t kMmio = 0x9000;

  seven::Memory memory{};
  memory.map(kBase, 0x1000);
  memory.map(kStackTop - 0x1000, 0x2000);
  const auto code = seven::parse_hex_bytes("48 03 03 F4");  // add rax, [rbx] ; hlt
  ASSERT_TRUE(memory.write(kBase, code.data(), code.size()));

  seven_jit::JitExecutor jit;
  bool recycled_from_callback = false;

  const auto id = memory.map_mmio(
      kMmio, 0x1000,
      [&](std::uint64_t, void* dst, std::size_t size) {
        std::memset(dst, 0, size);
        if (!recycled_from_callback) {
          recycled_from_callback = true;
          jit.recycle();
          // The block that is mid-execution has to still be intact when this returns.
          EXPECT_NE(jit.cache_size(), 0u) << "the recycle must not have taken effect yet";
        }
        return true;
      },
      [](std::uint64_t, const void*, std::size_t) { return true; });
  ASSERT_NE(id, 0u);

  seven::CpuState state{};
  state.mode = seven::ExecutionMode::long64;
  state.rip = kBase;
  state.rflags = 0x202;
  state.gpr[0] = 7;
  state.gpr[3] = kMmio;
  state.gpr[4] = kStackTop - 0x800;

  const auto result = jit.run(state, memory, 2);

  ASSERT_TRUE(recycled_from_callback);
  EXPECT_EQ(result.reason, seven::StopReason::halted);
  EXPECT_EQ(state.gpr[0], 7u) << "the MMIO read returned zero, so rax is unchanged";
  EXPECT_GE(jit.auto_recycle_count(), 1u) << "the deferred recycle still has to happen, just later";
}

// run() compiles a block before it checks whether the block fits the caller's remaining budget, so
// a caller asking for one instruction at a time gets a compiled block built and then declined every
// single time: instructions_covered is almost always greater than 1, because the lifter keeps going
// past the instruction the caller cared about. compile_count() cannot see this, which is what makes
// it worth a test -- it counts the compile that happened, not the execution that did not.
//
// This is exactly the shape the differential fuzzer's JIT lane uses (one generated instruction,
// budget of 1, rest of the code page zeroed, which decodes as a run of add [rax],al), so if this
// ever regresses that lane silently stops testing the JIT and starts re-testing the interpreter.
TEST(KuberaJitExecutor, ASingleInstructionBudgetStillEntersACompiledBlock) {
  struct Case { const char* name; std::vector<std::uint8_t> bytes; };
  const Case cases[] = {
      {"add rax, rcx", {0x48, 0x01, 0xC8}},
      {"add rax, [rbx]", {0x48, 0x03, 0x03}},
      {"mov eax, 5", {0xB8, 0x05, 0x00, 0x00, 0x00}},
      {"shl rdx, 3", {0x48, 0xC1, 0xE2, 0x03}},
  };

  for (const auto& c : cases) {
    seven::Memory memory{};
    memory.map(kBase, 0x1000);
    ASSERT_TRUE(memory.write(kBase, c.bytes.data(), c.bytes.size()));

    seven::CpuState state = seed_state();
    seven_jit::JitExecutor jit_executor;
    const auto result = jit_executor.run(state, memory, 1);

    ASSERT_NE(result.reason, seven::StopReason::none) << c.name;
    EXPECT_GT(jit_executor.blocks_run_count(), 0u)
        << c.name << ": a one-instruction budget ran no compiled code, so nothing here tested the JIT";
  }
}

// A device model re-entering the guest is the one way run() nests, and the interpreter's new
// kMaxStepDepth is what stops that recursion from eating the host stack. The JIT has to be the
// layer that hits the cap gracefully: every nested run() is forced onto interpreter_.step(), so the
// cap fires there, and the JIT's own rip/retired bookkeeping must survive it.
TEST(KuberaJitExecutor, AnUnboundedDeviceReentryStopsAtTheStepDepthCap) {
  constexpr std::uint64_t kMmio = 0x8000;
  seven::Memory memory{};
  memory.map(kBase, 0x1000);
  // mov rcx, kMmio ; mov qword ptr [rcx], rbx -- the store is what dispatches the device.
  const std::vector<std::uint8_t> bytes = {
      0x48, 0xC7, 0xC1, 0x00, 0x80, 0x00, 0x00,  // mov rcx, 0x8000
      0x48, 0x01, 0x19,                          // add qword ptr [rcx], rbx
  };
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));

  seven_jit::JitExecutor jit;
  std::size_t depth = 0;
  std::size_t max_depth = 0;
  seven::CpuState nested_template = seed_state();

  const auto id = memory.map_mmio(
      kMmio, 0x1000,
      [](std::uint64_t, void* dst, std::size_t size) {
        std::memset(dst, 0, size);
        return true;
      },
      [&](std::uint64_t, const void*, std::size_t) {
        ++depth;
        max_depth = std::max(max_depth, depth);
        // Unbounded on its own: every nested guest instruction stores to this same device.
        seven::CpuState nested = nested_template;
        nested.rip = kBase;
        (void)jit.run(nested, memory, 8);
        --depth;
        return true;
      });
  ASSERT_NE(id, 0u);

  seven::CpuState state = seed_state();
  const auto result = jit.run(state, memory, 2);

  EXPECT_GT(max_depth, 1u) << "the device never actually re-entered, so nothing was measured";
  EXPECT_LT(max_depth, seven::Executor::kMaxStepDepth + 4)
      << "re-entry recursed past what kMaxStepDepth is supposed to bound";
  EXPECT_EQ(result.reason, seven::StopReason::execution_limit);
  EXPECT_EQ(state.rip, kBase + bytes.size())
      << "hitting the cap several frames down must not desynchronise the outer frame's rip";
  EXPECT_EQ(result.retired, 2u);
}

// The compiled fast path reads Memory::jit_tlb directly, and a copied Memory carries that table
// across holding raw host pointers into the SOURCE object's pages. Memory closes that by dropping
// both caches the first time lookup_page() notices cache_owner_ has changed -- which only helps the
// JIT because every path into a compiled block goes through page_code_epoch() first. That coupling
// lives in a comment; this pins it.
TEST(KuberaJitExecutor, AFastPathStoreNeverReachesTheMemoryItWasCopiedFrom) {
  constexpr std::uint64_t kData = 0x9000;
  const std::vector<std::uint8_t> bytes = {0x48, 0x01, 0x19};  // add qword ptr [rcx], rbx

  seven::Memory original{};
  original.map(kBase, 0x1000);
  original.map(kData, 0x1000);
  ASSERT_TRUE(original.write(kBase, bytes.data(), bytes.size()));

  const auto run_once = [&](seven::Memory& memory, seven_jit::JitExecutor& jit) {
    seven::CpuState state = seed_state();
    state.gpr[1] = kData;  // rcx
    state.gpr[3] = 1;      // rbx
    const auto result = jit.run(state, memory, 1);
    EXPECT_EQ(result.reason, seven::StopReason::execution_limit);
    EXPECT_GT(jit.blocks_run_count(), 0u) << "the interpreter took it -- the fast path never ran";
  };

  seven_jit::JitExecutor warm_jit;
  for (int i = 0; i < 4; ++i) run_once(original, warm_jit);
  EXPECT_GT(original.jit_fast_path_hits, 0u) << "the jit_tlb never warmed, so the copy proves nothing";

  std::uint64_t original_before = 0;
  ASSERT_TRUE(original.read(kData, &original_before, sizeof(original_before)));

  seven::Memory copy = original;
  seven_jit::JitExecutor copy_jit;
  for (int i = 0; i < 4; ++i) run_once(copy, copy_jit);

  std::uint64_t original_after = 0;
  ASSERT_TRUE(original.read(kData, &original_after, sizeof(original_after)));
  std::uint64_t copy_after = 0;
  ASSERT_TRUE(copy.read(kData, &copy_after, sizeof(copy_after)));

  EXPECT_EQ(original_after, original_before)
      << "a compiled store against the copy wrote through a stale jit_tlb pointer into the original";
  EXPECT_EQ(copy_after, original_before + 4) << "the copy's own pages did not get the stores";
}

// The compiled fast path does its own bounds and permission checks against Memory::jit_tlb instead
// of calling Memory::read/write, so it is a second, independent implementation of the rule that
// decides whether a guest address may be touched at all. This sweeps a memory operand across a page
// boundary under every permission combination, with the tlb both cold and warm, and requires the
// compiled path to agree with the interpreter on the resulting state, the resulting memory, and the
// fault itself. A fast path that is more permissive than Memory::has_permission, or that computes a
// host pointer for an access it should have refused, shows up here as a divergence.
TEST(KuberaJitExecutor, MemoryOperandsAgreeWithTheInterpreterAcrossPagesAndPermissions) {
  constexpr std::uint64_t kP0 = 0x40000;
  constexpr std::uint64_t kP1 = 0x41000;
  const std::array<seven::MemoryPermissionMask, 5> perms = {
      seven::kMemoryPermissionAll,
      seven::kMemoryPermissionReadWrite,
      static_cast<seven::MemoryPermissionMask>(seven::MemoryPermission::read),
      static_cast<seven::MemoryPermissionMask>(seven::MemoryPermission::write),
      static_cast<seven::MemoryPermissionMask>(seven::MemoryPermission::execute),
  };
  const std::vector<std::pair<const char*, std::vector<std::uint8_t>>> forms = {
      {"add [rcx], rbx", {0x48, 0x01, 0x19}},
      {"add rbx, [rcx]", {0x48, 0x03, 0x19}},
      {"add dword [rcx], ebx", {0x01, 0x19}},
      {"add ebx, dword [rcx]", {0x03, 0x19}},
      {"push qword [rcx]", {0xFF, 0x31}},
      {"pop qword [rcx]", {0x8F, 0x01}},
      {"add [rcx+rdx*2+8], rbx", {0x48, 0x01, 0x5C, 0x51, 0x08}},
  };
  const std::array<std::int64_t, 10> offsets = {0, 8, 0xFF0, 0xFF4, 0xFF8, 0xFFA, 0xFFC, 0xFFF, 0x1000, 0x1008};

  std::uint64_t total_fast_hits = 0;
  std::size_t compared = 0;
  for (const auto& [name, bytes] : forms) {
    for (const auto p0 : perms) {
      for (const auto p1 : perms) {
        for (const bool map_p1 : {true, false}) {
          for (const auto offset : offsets) {
            const auto build = [&](seven::Memory& memory) {
              memory.map(kBase, 0x1000);
              memory.map(kP0, 0x1000, p0);
              if (map_p1) memory.map(kP1, 0x1000, p1);
              ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
              std::array<std::uint8_t, 0x1000> fill{};
              for (std::size_t i = 0; i < fill.size(); ++i) fill[i] = static_cast<std::uint8_t>(i);
              ASSERT_TRUE(memory.write_unchecked(kP0, fill.data(), fill.size()));
              if (map_p1) ASSERT_TRUE(memory.write_unchecked(kP1, fill.data(), fill.size()));
            };
            const auto make_state = [&] {
              seven::CpuState state = seed_state();
              state.rip = kBase;
              state.gpr[1] = static_cast<std::uint64_t>(static_cast<std::int64_t>(kP0) + offset);  // rcx
              state.gpr[2] = 0;                                                                    // rdx
              state.gpr[3] = 0x0102'0304'0506'0708ull;                                              // rbx
              return state;
            };

            seven::Memory jit_memory{};
            build(jit_memory);
            if (::testing::Test::HasFatalFailure()) return;
            seven_jit::JitExecutor jit;
            seven::CpuState jit_state{};
            seven::ExecutionResult jit_result{};
            for (int pass = 0; pass < 2; ++pass) {  // second pass runs with the jit_tlb warm
              jit_state = make_state();
              jit_result = jit.run(jit_state, jit_memory, 1);
            }
            total_fast_hits += jit_memory.jit_fast_path_hits;

            seven::Memory interp_memory{};
            build(interp_memory);
            if (::testing::Test::HasFatalFailure()) return;
            seven::Executor interpreter{};
            seven::CpuState interp_state{};
            seven::ExecutionResult interp_result{};
            for (int pass = 0; pass < 2; ++pass) {
              interp_state = make_state();
              interp_result = interpreter.run(interp_state, interp_memory, 1);
            }

            std::string where = std::string(name) + " p0=" + std::to_string(p0) + " p1=" +
                                std::to_string(map_p1 ? p1 : 0xFF) + " off=" + std::to_string(offset);
            ASSERT_EQ(static_cast<int>(jit_result.reason), static_cast<int>(interp_result.reason)) << where;
            EXPECT_EQ(jit_result.retired, interp_result.retired) << where;
            EXPECT_EQ(jit_state.rip, interp_state.rip) << where;
            EXPECT_EQ(jit_result.exception.has_value(), interp_result.exception.has_value()) << where;
            if (jit_result.exception.has_value() && interp_result.exception.has_value()) {
              EXPECT_EQ(jit_result.exception->address, interp_result.exception->address) << where;
            }
            for (std::size_t i = 0; i < 16; ++i) EXPECT_EQ(jit_state.gpr[i], interp_state.gpr[i]) << where << " gpr" << i;
            EXPECT_EQ(jit_state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask) << where;

            std::array<std::uint8_t, 0x1000> jit_page{};
            std::array<std::uint8_t, 0x1000> interp_page{};
            for (const auto page : {kP0, kP1}) {
              if (page == kP1 && !map_p1) continue;
              ASSERT_TRUE(jit_memory.read_unchecked(page, jit_page.data(), jit_page.size()));
              ASSERT_TRUE(interp_memory.read_unchecked(page, interp_page.data(), interp_page.size()));
              EXPECT_EQ(std::memcmp(jit_page.data(), interp_page.data(), jit_page.size()), 0)
                  << where << " page 0x" << std::hex << page;
            }
            ++compared;
            if (::testing::Test::HasFailure()) return;
          }
        }
      }
    }
  }
  EXPECT_GT(compared, 1000u);
  EXPECT_GT(total_fast_hits, 0u) << "the jit_tlb fast path never fired -- this measured only the trampoline";
}

// Stack and branch codegen is where a guest-controlled value most directly becomes a next-rip or a
// host-visible address, and where the compiled ordering (read target, check canonical, push, commit
// rsp) is hand-matched to the interpreter's helpers rather than derived. This drives every stack and
// branch form the compiler claims against random rsp values -- inside the stack, on a page edge,
// unmapped, non-canonical, zero -- and random branch targets, and requires the compiled path to
// land on the same registers, the same rsp, the same next rip, the same fault, and the same stack
// bytes as the interpreter.
TEST(KuberaJitExecutor, StackAndBranchFormsMatchTheInterpreterUnderHostileRspAndTargets) {
  constexpr std::uint64_t kStackLo = 0x50000;
  constexpr std::uint64_t kData = 0x60000;
  const std::vector<std::pair<const char*, std::vector<std::uint8_t>>> forms = {
      {"push rax", {0x50}},
      {"pop rax", {0x58}},
      {"push rsp", {0x54}},
      {"pop rsp", {0x5C}},
      {"push imm32", {0x68, 0x78, 0x56, 0x34, 0x12}},
      {"push qword [rcx]", {0xFF, 0x31}},
      {"pop qword [rcx]", {0x8F, 0x01}},
      {"pop qword [rsp+8]", {0x8F, 0x44, 0x24, 0x08}},
      {"push qword [rsp]", {0xFF, 0x34, 0x24}},
      {"call rel32", {0xE8, 0x00, 0x01, 0x00, 0x00}},
      {"ret", {0xC3}},
      {"ret 0x10", {0xC2, 0x10, 0x00}},
      {"jmp rax", {0xFF, 0xE0}},
      {"call rax", {0xFF, 0xD0}},
      {"jmp qword [rcx]", {0xFF, 0x21}},
      {"call qword [rcx]", {0xFF, 0x11}},
      {"jmp qword [rsp]", {0xFF, 0x24, 0x24}},
      {"call qword [rsp]", {0xFF, 0x14, 0x24}},
      {"loop $-2", {0xE2, 0xFE}},
      {"jrcxz $-2", {0xE3, 0xFE}},
      {"je $+4", {0x74, 0x02}},
  };
  const std::array<std::uint64_t, 8> rsps = {
      kStackLo + 0x800, kStackLo, kStackLo + 0x1000, kStackLo + 0x1FF8,
      kStackLo + 0x2000, 0, 0x0000'8000'0000'0000ull, ~std::uint64_t{0} - 3,
  };
  const std::array<std::uint64_t, 5> targets = {
      kBase + 4, 0, 0x0000'8000'0000'0000ull, ~std::uint64_t{0}, 0x0000'7FFF'FFFF'FFFFull,
  };

  std::size_t compared = 0;
  std::size_t blocks_run_total = 0;
  for (const auto& [name, bytes] : forms) {
    for (const auto rsp : rsps) {
      for (const auto target : targets) {
        for (const auto stack_perm : {seven::kMemoryPermissionReadWrite,
                                      static_cast<seven::MemoryPermissionMask>(seven::MemoryPermission::read)}) {
          const auto build = [&](seven::Memory& memory) {
            memory.map(kBase, 0x1000);
            memory.map(kStackLo, 0x2000, stack_perm);
            memory.map(kData, 0x1000);
            ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
            std::array<std::uint8_t, 0x2000> fill{};
            for (std::size_t i = 0; i < fill.size(); ++i) fill[i] = static_cast<std::uint8_t>(i * 7);
            ASSERT_TRUE(memory.write_unchecked(kStackLo, fill.data(), fill.size()));
            ASSERT_TRUE(memory.write_unchecked(kData, &target, sizeof(target)));
          };
          const auto make_state = [&] {
            seven::CpuState state = seed_state();
            state.rip = kBase;
            state.gpr[0] = target;  // rax, the register-indirect branch target
            state.gpr[1] = kData;   // rcx, the memory-operand address
            state.gpr[4] = rsp;
            return state;
          };

          seven::Memory jit_memory{};
          build(jit_memory);
          if (::testing::Test::HasFatalFailure()) return;
          seven_jit::JitExecutor jit;
          seven::CpuState jit_state{};
          seven::ExecutionResult jit_result{};
          for (int pass = 0; pass < 2; ++pass) {
            jit_state = make_state();
            jit_result = jit.run(jit_state, jit_memory, 1);
          }
          blocks_run_total += jit.blocks_run_count();

          seven::Memory interp_memory{};
          build(interp_memory);
          if (::testing::Test::HasFatalFailure()) return;
          seven::Executor interpreter{};
          seven::CpuState interp_state{};
          seven::ExecutionResult interp_result{};
          for (int pass = 0; pass < 2; ++pass) {
            interp_state = make_state();
            interp_result = interpreter.run(interp_state, interp_memory, 1);
          }

          const std::string where = std::string(name) + " rsp=" + std::to_string(rsp) + " target=" +
                                    std::to_string(target) + " perm=" + std::to_string(stack_perm);
          ASSERT_EQ(static_cast<int>(jit_result.reason), static_cast<int>(interp_result.reason)) << where;
          EXPECT_EQ(jit_result.retired, interp_result.retired) << where;
          EXPECT_EQ(jit_state.rip, interp_state.rip) << where;
          EXPECT_EQ(jit_result.exception.has_value(), interp_result.exception.has_value()) << where;
          if (jit_result.exception.has_value() && interp_result.exception.has_value()) {
            EXPECT_EQ(jit_result.exception->address, interp_result.exception->address) << where;
            EXPECT_EQ(static_cast<int>(jit_result.exception->reason),
                      static_cast<int>(interp_result.exception->reason)) << where;
          }
          for (std::size_t i = 0; i < 16; ++i) EXPECT_EQ(jit_state.gpr[i], interp_state.gpr[i]) << where << " gpr" << i;
          EXPECT_EQ(jit_state.rflags & kAluStatusFlagsMask, interp_state.rflags & kAluStatusFlagsMask) << where;

          std::array<std::uint8_t, 0x2000> jit_stack{};
          std::array<std::uint8_t, 0x2000> interp_stack{};
          ASSERT_TRUE(jit_memory.read_unchecked(kStackLo, jit_stack.data(), jit_stack.size()));
          ASSERT_TRUE(interp_memory.read_unchecked(kStackLo, interp_stack.data(), interp_stack.size()));
          EXPECT_EQ(std::memcmp(jit_stack.data(), interp_stack.data(), jit_stack.size()), 0) << where << " stack";
          ++compared;
          if (::testing::Test::HasFailure()) return;
        }
      }
    }
  }
  EXPECT_GT(compared, 500u);
  EXPECT_GT(blocks_run_total, 0u) << "the interpreter took every case -- this measured nothing";
}

// A compiled block carries no unwind info (jit_unwind.hpp's registration is off), so a C++
// exception thrown by an embedder device callback used to propagate straight through the JIT frame
// and desynchronise the OS unwinder, which reads a frame with no function-table entry as a leaf and
// walks a return address that isn't there. The result was an unrecoverable process terminate the
// embedder could not catch with try/catch or __except around run() -- proven with a standalone
// probe that died with 0xE06D7363 (the C++ throw SEH code) before this fix. The trampolines catch
// at the C ABI boundary now, so the exception only ever travels across ordinary C++ frames and
// reaches the embedder exactly as raised.
//
// gtest cannot trap the pre-fix behaviour, since it terminates the whole test process rather than
// failing an assertion; the A/B evidence for this one is the standalone probe.
struct DeviceThrew : std::runtime_error {
  DeviceThrew() : std::runtime_error("device model failure") {}
};

TEST(KuberaJitExecutor, AThrowingDeviceCallbackReachesTheEmbedderInsteadOfKillingTheProcess) {
  constexpr std::uint64_t kMmio = 0x8000;
  seven::Memory memory{};
  memory.map(kBase, 0x1000);
  // mov rcx, kMmio ; add qword ptr [rcx], rbx -- the store dispatches the device.
  const std::vector<std::uint8_t> bytes = {
      0x48, 0xC7, 0xC1, 0x00, 0x80, 0x00, 0x00,
      0x48, 0x01, 0x19,
  };
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));

  int hits = 0;
  const auto id = memory.map_mmio(
      kMmio, 0x1000,
      [](std::uint64_t, void* dst, std::size_t size) { std::memset(dst, 0, size); return true; },
      [&](std::uint64_t, const void*, std::size_t) -> bool {
        ++hits;
        throw DeviceThrew{};
      });
  ASSERT_NE(id, 0u);

  seven_jit::JitExecutor jit;
  seven::CpuState state = seed_state();

  EXPECT_THROW(
      { (void)jit.run(state, memory, 8); },
      DeviceThrew);
  EXPECT_EQ(hits, 1) << "the device callback should have run exactly once";

  // The parked-exception slot must be clear again, and the executor has to be reusable: a second
  // ordinary run on a fresh Memory must behave like nothing happened.
  seven::Memory clean{};
  clean.map(kBase, 0x1000);
  const std::vector<std::uint8_t> add = {0x48, 0x01, 0xD8};  // add rax, rbx
  ASSERT_TRUE(clean.write(kBase, add.data(), add.size()));
  seven::CpuState s2 = seed_state();
  s2.gpr[0] = 7;
  s2.gpr[3] = 0x1000;
  const auto r2 = jit.run(s2, clean, 1);
  EXPECT_EQ(r2.reason, seven::StopReason::execution_limit);
  EXPECT_EQ(s2.gpr[0], 7u + 0x1000u) << "the executor still works after the unwind";
}

// Same guarantee for a read-side device: the callback on a load path can throw too.
TEST(KuberaJitExecutor, AThrowingDeviceReadCallbackAlsoReachesTheEmbedder) {
  constexpr std::uint64_t kMmio = 0x8000;
  seven::Memory memory{};
  memory.map(kBase, 0x1000);
  // mov rcx, kMmio ; add rax, qword ptr [rcx] -- the load dispatches the device.
  const std::vector<std::uint8_t> bytes = {
      0x48, 0xC7, 0xC1, 0x00, 0x80, 0x00, 0x00,
      0x48, 0x03, 0x01,
  };
  ASSERT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));

  const auto id = memory.map_mmio(
      kMmio, 0x1000,
      [](std::uint64_t, void*, std::size_t) -> bool { throw DeviceThrew{}; },
      [](std::uint64_t, const void*, std::size_t) { return true; });
  ASSERT_NE(id, 0u);

  seven_jit::JitExecutor jit;
  seven::CpuState state = seed_state();
  EXPECT_THROW({ (void)jit.run(state, memory, 8); }, DeviceThrew);
}

// Catching the exception is only half of it: the CpuState the embedder catches it with has to make
// sense. run() rethrows before either of the places it advances state.rip, so a block that already
// committed instructions ahead of the throwing access came back with rip still at the block start
// while the registers reflected work past it. An embedder that handles the device error and resumes
// -- which the test above explicitly says the executor supports -- then re-runs those instructions,
// so a register gets its effect twice and any earlier device store is re-issued. The interpreter
// running the same two instructions is the oracle for where rip belongs.
TEST(KuberaJitExecutor, AThrowingDeviceLeavesRipWhereTheInterpreterLeavesIt) {
  constexpr std::uint64_t kMmio = 0x8000;
  // add rax, rbx ; add qword ptr [rcx], rdx -- rcx is seeded to the device below rather than loaded
  // by a mov, so both instructions land in ONE compiled block and the throwing store is not the
  // block's first instruction. That is the whole point: instruction 0 has already committed when
  // the throw happens, so rip owes an advance that the rethrow path has to have made.
  const std::vector<std::uint8_t> bytes = {
      0x48, 0x01, 0xD8,
      0x48, 0x01, 0x11,
  };

  const auto run_one = [&](bool use_jit) {
    seven::Memory memory{};
    memory.map(kBase, 0x1000);
    EXPECT_TRUE(memory.write(kBase, bytes.data(), bytes.size()));
    const auto id = memory.map_mmio(
        kMmio, 0x1000,
        [](std::uint64_t, void* dst, std::size_t size) { std::memset(dst, 0, size); return true; },
        [](std::uint64_t, const void*, std::size_t) -> bool { throw DeviceThrew{}; });
    EXPECT_NE(id, 0u);
    seven::CpuState state = seed_state();
    state.gpr[1] = kMmio;  // rcx
    state.gpr[0] = 7;      // rax
    state.gpr[3] = 11;     // rbx
    if (use_jit) {
      seven_jit::JitExecutor jit;
      try {
        (void)jit.run(state, memory, 8);
      } catch (const DeviceThrew&) {
      }
      // Without this the whole comparison is vacuous: if the block never compiled, the run fell
      // through to the same interpreter the other side uses and the two agree for free.
      EXPECT_GT(jit.blocks_run_count(), 0u)
          << "no compiled block ran, so this test is not comparing the compiled path against "
             "anything";
    } else {
      seven::Executor interpreter;
      try {
        (void)interpreter.run(state, memory, 8);
      } catch (const DeviceThrew&) {
      }
    }
    return state;
  };

  const auto jit_state = run_one(true);
  const auto interp_state = run_one(false);

  EXPECT_EQ(jit_state.gpr[0], interp_state.gpr[0])
      << "the first add committed on both sides, so rax has to agree";
  EXPECT_EQ(jit_state.rip, interp_state.rip)
      << "the compiled block committed the mov but reported rip at the block start, so an embedder "
         "that resumes after handling the device error executes the mov a second time";
}

// A compiled block is entered on one look at Memory and then runs up to 32 instructions without
// looking again. An MMIO callback reached from inside it is host code, free to remap, reprotect,
// install a hook or recycle the executor before the trampoline returns -- and everything the block
// does after that point was decided before any of it happened. jit_bypass_eligible() is checked once
// per dispatch-loop iteration, never mid-block; the only thing that closes the gap is the device-ran
// bit the trampolines return, which has to make the block stop at the end of the instruction that
// triggered it.
//
// Differential rather than absolute: the interpreter runs the same device callback at the same point
// and has no block to be stale, so whatever it does is the answer.
namespace {

constexpr std::uint64_t kReentryData = 0x9000;
constexpr std::uint64_t kReentryDevice = 0xA000;

struct ReentryOutcome {
  seven::StopReason reason = seven::StopReason::none;
  std::uint64_t retired = 0;
  std::uint64_t rip = 0;
  std::uint64_t data = 0;
  bool data_readable = false;
  std::array<std::uint64_t, 16> gpr{};
};

// add rax, [rcx]  (rcx -> the device, so this dispatches)
// add [rdx], rbx  (rdx -> the data page the callback below is about to interfere with)
const std::vector<std::uint8_t> kReentryBytes = {0x48, 0x03, 0x01, 0x48, 0x01, 0x1A};

template <typename Engine>
ReentryOutcome run_reentry_case(Engine&& engine, const std::function<void(seven::Memory&)>& on_device) {
  seven::Memory memory{};
  memory.map(kBase, 0x1000);
  memory.map(kReentryData, 0x1000, seven::kMemoryPermissionReadWrite);
  EXPECT_TRUE(memory.write(kBase, kReentryBytes.data(), kReentryBytes.size()));
  const std::uint64_t seed = 0x0000'0000'0000'1000ull;
  EXPECT_TRUE(memory.write(kReentryData, &seed, sizeof(seed)));

  const auto device = memory.map_mmio(
      kReentryDevice, 0x1000,
      [&](std::uint64_t, void* dst, std::size_t size) {
        std::memset(dst, 0, size);
        on_device(memory);
        return true;
      },
      [](std::uint64_t, const void*, std::size_t) { return true; });
  EXPECT_NE(device, 0u);

  seven::CpuState state = seed_state();
  state.gpr[1] = kReentryDevice;  // rcx
  state.gpr[2] = kReentryData;    // rdx
  state.gpr[3] = 7;               // rbx

  ReentryOutcome out;
  const auto result = engine(state, memory);
  out.reason = result.reason;
  out.retired = result.retired;
  out.rip = state.rip;
  for (std::size_t i = 0; i < out.gpr.size(); ++i) out.gpr[i] = state.gpr[i];
  const auto* page = memory.page_data(kReentryData / seven::Memory::kPageSize);
  out.data_readable = page != nullptr;
  if (page != nullptr) std::memcpy(&out.data, page, sizeof(out.data));
  return out;
}

void expect_same_outcome(const ReentryOutcome& jit, const ReentryOutcome& interp, const char* what) {
  EXPECT_EQ(static_cast<int>(jit.reason), static_cast<int>(interp.reason)) << what;
  EXPECT_EQ(jit.retired, interp.retired) << what;
  EXPECT_EQ(jit.rip, interp.rip) << what;
  EXPECT_EQ(jit.data_readable, interp.data_readable) << what;
  EXPECT_EQ(jit.data, interp.data) << what;
  for (std::size_t i = 0; i < jit.gpr.size(); ++i) {
    EXPECT_EQ(jit.gpr[i], interp.gpr[i]) << what << " gpr[" << i << "]";
  }
}

}  // namespace

TEST(KuberaJitExecutor, ADeviceCallbackRemappingMidBlockCannotBeMissedByTheRestOfTheBlock) {
  struct Case {
    const char* name;
    std::function<void(seven::Memory&)> on_device;
  };
  const std::vector<Case> cases = {
      {"unmapping the page the next instruction stores to",
       [](seven::Memory& memory) { memory.unmap(kReentryData, 0x1000); }},
      {"revoking write permission on the page the next instruction stores to",
       [](seven::Memory& memory) {
         memory.reprotect(kReentryData, 0x1000, static_cast<seven::MemoryPermissionMask>(seven::MemoryPermission::read));
       }},
      {"installing a hook that vetoes the next instruction's store",
       [](seven::Memory& memory) {
         (void)memory.add_access_hook([](const seven::MemoryAccessEvent& event) {
           return event.kind != seven::MemoryAccessKind::data_write;
         });
       }},
      {"unmapping the code page the block is running out of",
       [](seven::Memory& memory) { memory.unmap(kBase, 0x1000); }},
      {"remapping the store target somewhere new",
       [](seven::Memory& memory) {
         memory.unmap(kReentryData, 0x1000);
         memory.map(kReentryData, 0x1000, seven::kMemoryPermissionReadWrite);
       }},
  };

  for (const auto& c : cases) {
    seven_jit::JitExecutor jit;
    const auto jit_out = run_reentry_case(
        [&](seven::CpuState& state, seven::Memory& memory) { return jit.run(state, memory, 2); }, c.on_device);
    EXPECT_GT(jit.blocks_run_count(), 0u) << c.name << ": the interpreter took it, nothing was proven";

    seven::Executor interpreter;
    const auto interp_out = run_reentry_case(
        [&](seven::CpuState& state, seven::Memory& memory) { return interpreter.run(state, memory, 2); },
        c.on_device);

    expect_same_outcome(jit_out, interp_out, c.name);
  }
}

// The same shape, with the callback reaching back into the executor itself rather than into Memory.
// recycle() frees the executable memory the block making this call is going to return into, which is
// why it defers while a run() frame is live; this drives that from the one place it actually
// happens.
TEST(KuberaJitExecutor, ADeviceCallbackRecyclingMidBlockDoesNotFreeTheRunningBlock) {
  seven_jit::JitExecutor jit;
  seven::Memory memory{};
  memory.map(kBase, 0x1000);
  memory.map(kReentryData, 0x1000, seven::kMemoryPermissionReadWrite);
  ASSERT_TRUE(memory.write(kBase, kReentryBytes.data(), kReentryBytes.size()));
  const std::uint64_t seed = 0x1000;
  ASSERT_TRUE(memory.write(kReentryData, &seed, sizeof(seed)));

  int recycles_asked = 0;
  const auto device = memory.map_mmio(
      kReentryDevice, 0x1000,
      [&](std::uint64_t, void* dst, std::size_t size) {
        std::memset(dst, 0, size);
        ++recycles_asked;
        jit.recycle();
        return true;
      },
      [](std::uint64_t, const void*, std::size_t) { return true; });
  ASSERT_NE(device, 0u);

  for (int pass = 0; pass < 8; ++pass) {
    seven::CpuState state = seed_state();
    state.rip = kBase;
    state.gpr[1] = kReentryDevice;
    state.gpr[2] = kReentryData;
    state.gpr[3] = 7;
    const auto result = jit.run(state, memory, 2);
    EXPECT_EQ(result.reason, seven::StopReason::execution_limit) << "pass " << pass;
    EXPECT_EQ(state.rip, kBase + kReentryBytes.size()) << "pass " << pass;
  }
  EXPECT_GT(recycles_asked, 0) << "the device never ran, so no recycle was ever requested";
  std::uint64_t data = 0;
  ASSERT_TRUE(memory.read(kReentryData, &data, sizeof(data)));
  EXPECT_EQ(data, seed + 8 * 7) << "every pass's store has to have landed";
}

// The page-level cases above all turn out to be caught by the slow path revalidating on its own --
// verified by disabling the device-ran stop bit and watching four of the five still pass. What only
// the stop bit can catch is the half of jit_bypass_eligible() that is not about Memory at all: a
// callback that installs an executor hook changes nothing the trampoline would recheck, and the rest
// of the block simply never asks again.
TEST(KuberaJitExecutor, ADeviceCallbackInstallingAnExecutorHookMidBlockIsNotSkipped) {
  const auto run_case = [](auto&& engine, seven::Executor& interpreter, std::vector<std::uint64_t>& seen) {
    seven::Memory memory{};
    memory.map(kBase, 0x1000);
    memory.map(kReentryData, 0x1000, seven::kMemoryPermissionReadWrite);
    EXPECT_TRUE(memory.write(kBase, kReentryBytes.data(), kReentryBytes.size()));
    const std::uint64_t seed = 0x1000;
    EXPECT_TRUE(memory.write(kReentryData, &seed, sizeof(seed)));

    bool installed = false;
    const auto device = memory.map_mmio(
        kReentryDevice, 0x1000,
        [&](std::uint64_t, void* dst, std::size_t size) {
          std::memset(dst, 0, size);
          if (!installed) {
            installed = true;
            (void)interpreter.add_execution_hook([&seen](std::uint64_t address) { seen.push_back(address); });
          }
          return true;
        },
        [](std::uint64_t, const void*, std::size_t) { return true; });
    EXPECT_NE(device, 0u);

    seven::CpuState state = seed_state();
    state.gpr[1] = kReentryDevice;
    state.gpr[2] = kReentryData;
    state.gpr[3] = 7;
    return engine(state, memory);
  };

  seven_jit::JitExecutor jit;
  std::vector<std::uint64_t> jit_seen;
  const auto jit_result = run_case(
      [&](seven::CpuState& state, seven::Memory& memory) { return jit.run(state, memory, 2); },
      jit.interpreter(), jit_seen);
  EXPECT_GT(jit.blocks_run_count(), 0u) << "the interpreter took it, nothing was proven";

  seven::Executor interpreter;
  std::vector<std::uint64_t> interp_seen;
  const auto interp_result = run_case(
      [&](seven::CpuState& state, seven::Memory& memory) { return interpreter.run(state, memory, 2); },
      interpreter, interp_seen);

  EXPECT_EQ(static_cast<int>(jit_result.reason), static_cast<int>(interp_result.reason));
  EXPECT_EQ(jit_seen, interp_seen)
      << "a hook installed by a device callback mid-block never saw the rest of the block";
}
