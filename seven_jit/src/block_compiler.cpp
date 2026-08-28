#include "seven_jit/block_compiler.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <asmjit/x86.h>

#include "jit_classify.hpp"
#include "jit_trampolines.hpp"
#include "jit_unwind.hpp"

#include "seven/executor.hpp"
#include "seven/flag_liveness.hpp"
#include "seven/handler_helpers.hpp"
#include "seven/memory.hpp"

namespace seven_jit {

using namespace seven_jit::detail;

namespace {

// A callout call bakes a pointer to its own Instruction copy directly into the compiled code as an
// immediate, so that copy has to outlive the compile() call the same way the JitRuntime itself
// does -- bundled into one keepalive object rather than adding a second shared_ptr field to
// CompiledBlock.
//
// This still does NOT call rt->release() on the compiled function when the keepalive is destroyed
// (a cache eviction, or a discarded compile_at() probe), even though every compile() call --
// including the throwaway zero-mask probe compile_at() does before every full-span real compile --
// otherwise permanently leaks its executable memory for the JitRuntime's whole lifetime. That
// release() call WAS added and verified correct in isolation once already (seven-jit's own 104+14
// test suite and benchmark suite both pass with it enabled, and a 100k-iteration standalone stress
// diagnostic hammering compile+release never reproduced any corruption), then reverted after
// seven-fuzzer's --jit lane hit fatal heap corruption that only appeared with release() enabled.
//
// Root cause: asmjit does not call RtlAddFunctionTable (or any equivalent) for the executable memory
// it hands out, so none of BlockCompiler's compiled functions had Windows SEH unwind info registered
// -- a hardware fault while compiled code was on the call stack made Windows treat it as a leaf
// function (the wrong assumption for a function with a real prologue), corrupting the unwind and
// surfacing as heap corruption somewhere downstream, unrelated-looking and much later. UnwindAwareJitRuntime
// above closes that specific gap -- verified via the standalone repro described on its own comment,
// not just reasoned about. What ISN'T yet re-verified is release() specifically: whether re-enabling
// it now that the unwind gap is closed is actually safe needs its own dedicated stress run under the
// exact conditions that caused the original corruption (seven-fuzzer's --jit lane, sustained random
// guest state, recompiling the same address repeatedly) before flipping it back on -- fixing the
// unwind gap removes the one confirmed root cause, but "confirmed root cause of the one crash we
// caught" is not the same claim as "the only thing release() could ever expose." Leaving release()
// disabled costs nothing beyond the leak JitExecutor::recycle() already bounds; re-enabling it
// prematurely costs a repeat of the exact fatal corruption this whole investigation was chasing. A
// caller that needs to bound the leak should keep using JitExecutor::recycle() (drops every cache
// entry and replaces the whole JitRuntime in one call, so the old runtime frees via ordinary C++
// destruction once its last CompiledBlock reference goes away, never via releasing memory a
// still-executing frame might be using) rather than waiting on this.
struct RuntimeKeepalive {
  std::shared_ptr<UnwindAwareJitRuntime> rt;
  std::vector<iced_x86::Instruction> callout_instrs;
};

// asmjit reports a refused encoding by returning an Error, and compile() below makes several
// hundred emit calls without checking a single one. A refusal leaves the code buffer exactly as it
// was and the instruction simply absent, so the block still assembles and still runs -- with
// whatever followed the hole reading registers and flags that nothing set. That is not a failure
// mode to leave detected only by whichever test happens to notice the behavior change, so latch it
// and decline the block; the interpreter covers anything this could not emit.
class EmitFailureLatch final : public asmjit::ErrorHandler {
 public:
  void handle_error(asmjit::Error, const char*, asmjit::BaseEmitter*) override { failed_ = true; }
  [[nodiscard]] bool failed() const noexcept { return failed_; }

 private:
  bool failed_ = false;
};

}  // namespace

struct BlockCompiler::Impl {
  std::shared_ptr<UnwindAwareJitRuntime> rt = std::make_shared<UnwindAwareJitRuntime>();
  std::size_t blocks_emitted = 0;
};

BlockCompiler::BlockCompiler() : impl_(std::make_unique<Impl>()) {}
BlockCompiler::~BlockCompiler() = default;

void BlockCompiler::reset() { impl_ = std::make_unique<Impl>(); }

std::size_t BlockCompiler::blocks_emitted() const noexcept { return impl_->blocks_emitted; }

std::optional<CompiledBlock> BlockCompiler::compile(std::span<const iced_x86::Instruction* const> instrs,
                                                      std::span<const std::uint64_t> dead_flags_masks) {
  if (instrs.empty() || instrs.size() != dead_flags_masks.size()) return std::nullopt;

  // Declared ahead of the CodeHolder that points at it, so it is still alive when that unwinds.
  EmitFailureLatch emit_failures;
  asmjit::CodeHolder code;
  code.init(impl_->rt->environment());
  code.set_error_handler(&emit_failures);
  asmjit::x86::Assembler a(&code);

  // Windows x64 ABI: EntryFn(state, memory, fault_address_out) arrive in rcx/rdx/r8. A memory
  // operand needs to call out to seven_jit_mem_read/write, and a `call` may clobber every volatile
  // register (rax/rcx/rdx/r8/r9/r10/r11) -- so anything that has to survive a call moves into a
  // non-volatile register up front, which in turn means this function now needs a real
  // prologue/epilogue (the register-only/immediate-only v1 never needed one at all, since it never
  // called anything). Applied uniformly to every compiled block, memory operands or not, rather
  // than maintaining two different EntryFn calling shapes.
  const auto state = asmjit::x86::rbx;          // seven::CpuState*
  const auto memory_reg = asmjit::x86::rsi;      // seven::Memory*
  const auto fault_out = asmjit::x86::rdi;       // uint64_t* fault_address_out
  const auto mem_addr = asmjit::x86::r12;        // this instruction's computed guest address, if any

  const auto scratch_dst = asmjit::x86::rax;
  const auto scratch_src = asmjit::x86::rdx;
  const auto scratch_flags = asmjit::x86::r8;
  const auto scratch_rflags = asmjit::x86::r9;
  const auto scratch_of = asmjit::x86::r10;  // shift/rotate OF staging only; unused by the ALU path.
  const auto call_target = asmjit::x86::r11;

  // [rsp+0, rsp+32) is shadow space for any call this function makes (required by the Windows x64
  // ABI regardless of whether the callee uses it); [rsp+32, rsp+40) is this function's own 8-byte
  // scratch slot for marshalling a memory operand's value across a read/write call; [rsp+40,
  // rsp+48) is a second slot, used only by indirect CALL to hold its already-resolved target
  // across the return-address push's own call (which reuses the first slot) -- the target can't
  // just be reloaded from its source register/memory after the push, since the push may have just
  // changed rsp itself (a target operand that reads through rsp, e.g. `call qword ptr [rsp]`,
  // would otherwise read the wrong address). [rsp+48, rsp+56) is unused padding, needed purely for
  // alignment: entry rsp is 8 mod 16 (the standard convention right after a `call` has pushed its
  // 8-byte return address), the 4 pushes above are 32 bytes (a multiple of 16, so they don't change
  // that remainder), and only a `sub rsp,N` with N itself 8 mod 16 brings rsp back to a real 16
  // boundary -- 48 is 0 mod 16 and silently leaves rsp still 8 mod 16 at every call site this
  // function makes, which is exactly wrong for `call`. This was a real, previously-unnoticed bug:
  // found via seven-fuzzer's seven-jit lane hitting a genuine misaligned-stack crash several frames
  // deep inside the callout bridge's interpreter call chain (a `movaps` local store in
  // math::wide_integer::operator<<, itself several calls under seven_jit_callout ->
  // handle_code_ORPD_XMM_XMMM128), not caught by this project's own tests because none of their
  // memory-operand/callout call sites happened to route into code sensitive enough to visibly crash
  // on a misaligned stack.
  constexpr std::int32_t kScratchSlotOffset = 32;
  constexpr std::int32_t kTargetSlotOffset = 40;
  // Sticky flag, set by the write path below whenever a store lands on an executable page. The
  // block has to stop at the end of that instruction: the bytes of any instruction after it may
  // have just changed, and staleness is only rechecked when the caller picks a block, never while
  // one is running. Lives in the frame's alignment padding, which nothing else uses.
  constexpr std::int32_t kMustStopOffset = 48;
  constexpr std::int32_t kFrameSize = 56;

  // The alignment argument above is the one that already cost a fuzzer run to find, and nothing but
  // that comment was holding it. Entry rsp is 8 mod 16 and the four pushes move it by a multiple of
  // 16, so only a frame size that is itself 8 mod 16 puts rsp back on a boundary for the calls this
  // function makes. The rest pin the frame layout the emitted displacements assume: the first 32
  // bytes belong to the callee as shadow space, the scratch slot has to hold a whole marshalled
  // value without running into the target slot, and both the target slot and the must-stop byte
  // have to stay inside the frame. jit_unwind.hpp's UNWIND_INFO blob also encodes kFrameSize by
  // hand (UWOP_ALLOC_SMALL info=6 -> 56); changing it here means changing that too.
  static_assert(kFrameSize % 16 == 8, "a frame this size leaves rsp misaligned at every call site");
  static_assert(kScratchSlotOffset >= 32, "the low 32 bytes are the callee's shadow space");
  static_assert(kScratchSlotOffset + kScratchSlotBytes <= kTargetSlotOffset,
                "the marshalling slot runs into the indirect-call target slot");
  static_assert(kTargetSlotOffset + 8 <= kMustStopOffset, "the target slot runs into the stop flag");
  static_assert(kMustStopOffset < kFrameSize, "the stop flag is written outside the frame");

  // Two bit positions this file emits as bare literals rather than as expressions over seven's own
  // constants: `bt reg, 0` seeds native CF for ADC/SBB/RCL/RCR from guest CF, and `shl reg, 11`
  // puts a software-computed OF back where the merge below expects it.
  static_assert(seven::kFlagCF == 1ull, "bt reg, 0 no longer reads guest CF");
  static_assert(seven::kFlagOF == (1ull << 11), "shl reg, 11 no longer lands on guest OF");

  a.push(asmjit::x86::rbx);
  a.push(asmjit::x86::rsi);
  a.push(asmjit::x86::rdi);
  a.push(asmjit::x86::r12);
  a.sub(asmjit::x86::rsp, asmjit::imm(kFrameSize));
  a.mov(asmjit::x86::byte_ptr(asmjit::x86::rsp, kMustStopOffset), asmjit::imm(0));
  a.mov(state, asmjit::x86::rcx);
  a.mov(memory_reg, asmjit::x86::rdx);
  a.mov(fault_out, asmjit::x86::r8);

  const auto epilogue = a.new_label();
  const auto cleanup_and_return = [&] {
    a.add(asmjit::x86::rsp, asmjit::imm(kFrameSize));
    a.pop(asmjit::x86::r12);
    a.pop(asmjit::x86::rdi);
    a.pop(asmjit::x86::rsi);
    a.pop(asmjit::x86::rbx);
    a.ret();
  };

  const auto gpr_off = static_cast<int32_t>(offsetof(seven::CpuState, gpr));
  const auto rflags_off = static_cast<int32_t>(offsetof(seven::CpuState, rflags));
  const auto rip_off = static_cast<int32_t>(offsetof(seven::CpuState, rip));
  const auto rsp_off = gpr_off + 4 * 8;  // state->gpr[4] == RSP

  // Computes mem_addr for any of the three MemOperand kinds this compiler resolves. kAbsolute
  // (RIP-relative) needs no register reads at all -- iced's decoder already folded the
  // displacement against next_ip into a fixed absolute address at decode time, so it's just as
  // much a compile-time constant as a direct branch target. kBaseIndexDisp uses scratch_flags (r8)
  // as a throwaway temp for the index value -- safe because load_address always runs before
  // anything else touches r8 for this instruction (its real job, holding the flag-merge result,
  // starts later).
  const auto load_address = [&](const MemOperand& mem) {
    switch (mem.kind) {
      case MemOperand::Kind::kAbsolute:
        a.mov(mem_addr, asmjit::imm(mem.abs_target));
        break;
      case MemOperand::Kind::kBaseDisp:
        a.mov(mem_addr, asmjit::x86::qword_ptr(state, gpr_off + static_cast<int32_t>(mem.base_index) * 8));
        if (mem.disp != 0) a.add(mem_addr, asmjit::imm(mem.disp));
        break;
      case MemOperand::Kind::kBaseIndexDisp:
        a.mov(mem_addr, asmjit::x86::qword_ptr(state, gpr_off + static_cast<int32_t>(mem.base_index) * 8));
        a.mov(scratch_flags, asmjit::x86::qword_ptr(state, gpr_off + static_cast<int32_t>(mem.index_reg) * 8));
        a.lea(mem_addr, asmjit::x86::ptr(mem_addr, scratch_flags, mem.scale_shift, mem.disp));
        break;
    }
  };

  // JIT-visible fast-path memory TLB: mirrors seven::Memory's public JitTlbSlot layout via offsetof,
  // the same way gpr_off/rflags_off/rip_off above mirror CpuState's layout. See JitTlbSlot's own
  // doc comment (memory.hpp) for the invalidation contract this leans on -- Memory clears/gates it
  // on every operation that could make a cached host_data pointer or permissions byte stale; this
  // file only ever reads it (fast path) or repopulates one slot at a time (slow path, in the
  // trampolines below), never invents its own coherence rule.
  using JitTlbSlot = seven::Memory::JitTlbSlot;
  const auto jit_blocked_off = static_cast<std::int32_t>(offsetof(seven::Memory, jit_fast_path_blocked));
  const auto jit_hits_off = static_cast<std::int32_t>(offsetof(seven::Memory, jit_fast_path_hits));
  const auto jit_tlb_off = static_cast<std::int32_t>(offsetof(seven::Memory, jit_tlb));
  const auto slot_page_off = static_cast<std::int32_t>(offsetof(JitTlbSlot, guest_page));
  const auto slot_data_off = static_cast<std::int32_t>(offsetof(JitTlbSlot, host_data));
  const auto slot_perm_off = static_cast<std::int32_t>(offsetof(JitTlbSlot, permissions));
  const auto slot_size = static_cast<std::int32_t>(sizeof(JitTlbSlot));
  constexpr std::uint64_t kJitTlbMask = seven::Memory::kJitTlbSize - 1;
  constexpr std::uint8_t kWritePermBit = static_cast<std::uint8_t>(seven::MemoryPermission::write);
  constexpr std::uint8_t kExecutePermBit = static_cast<std::uint8_t>(seven::MemoryPermission::execute);
  // The fast path below folds the page size into two literals -- `and rax, 0xFFF` for the in-page
  // offset and `shr rdx, 12` for the page index -- and those two are the entire reason a guest
  // address cannot reach past the 4096-byte array host_data names. They agree with kPageSize today
  // by coincidence, not by construction, so a page size change would silently turn the fast path
  // into an out-of-page host access rather than failing to build. The tlb index is likewise a mask
  // rather than a modulo, which only indexes in range while the size is a power of two.
  static_assert(seven::Memory::kPageSize == 0x1000,
                "the fast path's 0xFFF offset mask and shr 12 page index are written for 4KB pages");
  static_assert((seven::Memory::kJitTlbSize & (seven::Memory::kJitTlbSize - 1)) == 0,
                "the jit_tlb index is masked, so the table size has to be a power of two");

  // Calls seven_jit_mem_read/write(memory_reg, mem_addr, &scratch_slot, width) on a miss. On
  // failure (AL==0), records `fault_index` and mem_addr as this call's return value /
  // *fault_address_out and jumps straight to the shared epilogue -- every earlier instruction's
  // effects (including this one's own flag write, if the fault is on a destination write-back) are
  // already committed by that point, matching how seven_core's own handlers set flags before
  // attempting the write-back (see add.cpp's handle_code_ADD_RM8_R8 -- set_add_flags runs before
  // write_operand's fault check).
  //
  // Before ever making that call, tries a fast path: a single-page access whose page has a valid
  // entry in Memory::jit_tlb, with the right permission bit set for this access's direction, is
  // read/written directly against the cached host pointer -- no call, no argument marshalling, no
  // callee prologue/epilogue. Falls through to the exact same slow path on ANY doubt at all
  // (globally blocked by a hook/MMIO/passthrough, crosses a page boundary, this page isn't cached,
  // or the cached permission bit doesn't allow this access) -- correctness never depends on the
  // fast path firing, only throughput does. The slow-path trampolines populate/refresh the
  // relevant slot on every call, so a miss now warms the cache for next time.
  // The guest page range this block's own bytes occupy. instrs may be longer than what ends up
  // compiling, which only makes the range wider than it needs to be -- erring towards stopping the
  // block one time too many is free, erring the other way is the bug this guards.
  const auto block_first_page = instrs.front()->ip() / seven::Memory::kPageSize;
  const auto block_last_byte = instrs.back()->ip() + (instrs.back()->length() - 1);
  const auto block_last_page = block_last_byte < instrs.front()->ip()
                                   ? ~std::uint64_t{0} / seven::Memory::kPageSize
                                   : block_last_byte / seven::Memory::kPageSize;

  // Set by emit_mem_call whenever the instruction being compiled stores to guest memory, cleared at
  // the top of each iteration. Decides, at compile time, which instructions need the runtime
  // code-changed check emitted after them -- see emit_stop_if_must_stop.
  bool touched_memory = false;
  const auto emit_mem_call = [&](void* trampoline, int width, std::size_t fault_index) {
    const bool is_write = trampoline == reinterpret_cast<void*>(&seven_jit_mem_write);
    // Reads count too, not just writes: a read can reach a device just as a write can, and the
    // stop check below is what turns that dispatch into an actual stop.
    touched_memory = true;
    const auto slow_path = a.new_label();
    const auto fast_done = a.new_label();

    // The fast path below can only perform a 4- or 8-byte access, and its single-page check is
    // written in terms of `width`. Those two agree today because classify() never produces any
    // other width, but nothing enforces that: a 1- or 2-byte form would pass a bounds check that
    // leaves room for 1 byte and then store 4, and three bytes past the end of PageEntry::data is
    // that page's own permissions byte. Anything it cannot do exactly, it does not do at all -- the
    // trampoline handles every width correctly.
    const bool fast_path_handles_width = (width == 4 || width == 8);
    if (fast_path_handles_width) {
      a.cmp(asmjit::x86::byte_ptr(memory_reg, jit_blocked_off), asmjit::imm(0));
      a.j(asmjit::x86::CondCode::kNZ, slow_path);

      // Single-page check: (mem_addr & 0xFFF) must leave room for `width` more bytes before the page
      // ends. An access straddling two pages is never cached by the slow path below either, so it
      // would never hit this way anyway -- this just avoids computing a wrong host pointer for one.
      a.mov(asmjit::x86::rax, mem_addr);
      a.and_(asmjit::x86::rax, asmjit::imm(0xFFF));
      a.cmp(asmjit::x86::rax, asmjit::imm(0x1000 - width));
      a.j(asmjit::x86::CondCode::kA, slow_path);

      a.mov(asmjit::x86::rdx, mem_addr);
      a.shr(asmjit::x86::rdx, 12);  // guest page index

      a.mov(asmjit::x86::r8, asmjit::x86::rdx);
      a.and_(asmjit::x86::r8, asmjit::imm(kJitTlbMask));
      a.imul(asmjit::x86::r8, asmjit::x86::r8, asmjit::imm(slot_size));
      a.lea(asmjit::x86::r8, asmjit::x86::ptr(memory_reg, asmjit::x86::r8, 0, jit_tlb_off));  // r8 = &slot

      a.cmp(asmjit::x86::qword_ptr(asmjit::x86::r8, slot_page_off), asmjit::x86::rdx);
      a.j(asmjit::x86::CondCode::kNE, slow_path);

      // Reads test against kMemoryPermissionAll, not the read bit, and that is deliberate rather
      // than a permission bypass: Memory::has_permission treats a data_read as allowed on read OR
      // write OR execute, so "any bit set" is the exact rule, and test/jz here takes the slow path
      // only when the page has no permission at all.
      const std::uint8_t required_perm = is_write ? kWritePermBit : seven::kMemoryPermissionAll;
      a.test(asmjit::x86::byte_ptr(asmjit::x86::r8, slot_perm_off), asmjit::imm(required_perm));
      a.j(asmjit::x86::CondCode::kZ, slow_path);

      if (is_write) {
        // Memory::write() bumps code_epoch_ (and the page's own entry->code_epoch) whenever the
        // written page is also executable -- that's the only signal cache_entry_stale() has to
        // invalidate a CompiledBlock after self-modifying code. This fast path stores straight into
        // host_data and never calls write(), so an RWX page must always fall through to the slow-path
        // trampoline instead, or a write here would silently never invalidate a stale cached block.
        a.test(asmjit::x86::byte_ptr(asmjit::x86::r8, slot_perm_off), asmjit::imm(kExecutePermBit));
        a.j(asmjit::x86::CondCode::kNZ, slow_path);
      }

      a.mov(asmjit::x86::r10, asmjit::x86::qword_ptr(asmjit::x86::r8, slot_data_off));
      a.add(asmjit::x86::r10, asmjit::x86::rax);  // rax still holds the page offset from above

      if (is_write) {
        if (width == 8) {
          a.mov(asmjit::x86::rax, asmjit::x86::qword_ptr(asmjit::x86::rsp, kScratchSlotOffset));
          a.mov(asmjit::x86::qword_ptr(asmjit::x86::r10), asmjit::x86::rax);
        } else {
          a.mov(asmjit::x86::eax, asmjit::x86::dword_ptr(asmjit::x86::rsp, kScratchSlotOffset));
          a.mov(asmjit::x86::dword_ptr(asmjit::x86::r10), asmjit::x86::eax);
        }
      } else {
        if (width == 8) {
          a.mov(asmjit::x86::rax, asmjit::x86::qword_ptr(asmjit::x86::r10));
          a.mov(asmjit::x86::qword_ptr(asmjit::x86::rsp, kScratchSlotOffset), asmjit::x86::rax);
        } else {
          a.mov(asmjit::x86::eax, asmjit::x86::dword_ptr(asmjit::x86::r10));
          a.mov(asmjit::x86::dword_ptr(asmjit::x86::rsp, kScratchSlotOffset), asmjit::x86::eax);
        }
      }
      a.inc(asmjit::x86::qword_ptr(memory_reg, jit_hits_off));
      a.jmp(fast_done);
    }

    a.bind(slow_path);
    a.mov(asmjit::x86::rcx, memory_reg);
    a.mov(asmjit::x86::rdx, mem_addr);
    a.lea(asmjit::x86::r8, asmjit::x86::qword_ptr(asmjit::x86::rsp, kScratchSlotOffset));
    a.mov(asmjit::x86::r9, asmjit::imm(width));
    a.mov(call_target, asmjit::imm(reinterpret_cast<std::uint64_t>(trampoline)));
    a.call(call_target);
    const auto ok = a.new_label();
    a.test(asmjit::x86::al, asmjit::x86::al);
    a.j(asmjit::x86::CondCode::kNZ, ok);
    a.mov(asmjit::x86::rax, asmjit::imm(fault_index));
    a.mov(asmjit::x86::qword_ptr(fault_out), mem_addr);
    a.jmp(epilogue);
    a.bind(ok);
    if (is_write) {
      // The write moved the code epoch, i.e. it landed on an executable page and may have
      // invalidated some compiled block. Only this block's own pages matter here -- a store that
      // rewrites some other block is caught when that one is next resolved -- and both bounds are
      // compile-time constants. r10 and call_target are both dead at this point and this is the
      // slow path only; a write to an executable page never takes the fast path (see the
      // execute-bit test above).
      //
      // The bounds go through call_target rather than being compared as immediates: cmp has no
      // 64-bit immediate form, and a page index stops fitting a 32-bit one above 8TB, which is
      // where an ordinary image gets loaded. asmjit refuses that encoding and emits nothing at all,
      // which left both jumps below reading whatever flags the shr had set.
      //
      // Both ends of the store are tested, not just its first byte. A store beginning on the page
      // below this block and running across the boundary into it rewrites the block's own bytes
      // while its start page sits outside the range -- Memory::write happily spans two pages, and
      // the jit_tlb fast path refuses a straddling access, so this is the path such a store takes.
      const auto unchanged = a.new_label();
      a.test(asmjit::x86::al, asmjit::imm(kAccessCodeEpochMoved));
      a.j(asmjit::x86::CondCode::kZ, unchanged);
      a.mov(asmjit::x86::r10, mem_addr);
      a.shr(asmjit::x86::r10, 12);
      a.mov(call_target, asmjit::imm(block_last_page));
      a.cmp(asmjit::x86::r10, call_target);
      a.j(asmjit::x86::CondCode::kA, unchanged);
      a.mov(asmjit::x86::r10, mem_addr);
      a.add(asmjit::x86::r10, asmjit::imm(width - 1));
      a.shr(asmjit::x86::r10, 12);
      a.mov(call_target, asmjit::imm(block_first_page));
      a.cmp(asmjit::x86::r10, call_target);
      a.j(asmjit::x86::CondCode::kB, unchanged);
      a.mov(asmjit::x86::byte_ptr(asmjit::x86::rsp, kMustStopOffset), asmjit::imm(1));
      a.bind(unchanged);
    }
    // A device ran underneath this access. Nothing to filter on: what it may have changed is the
    // executor's configuration, not a page. al survives the block above, which only touches r10.
    {
      const auto no_device = a.new_label();
      a.test(asmjit::x86::al, asmjit::imm(kAccessDeviceRan));
      a.j(asmjit::x86::CondCode::kZ, no_device);
      a.mov(asmjit::x86::byte_ptr(asmjit::x86::rsp, kMustStopOffset), asmjit::imm(1));
      a.bind(no_device);
    }

    a.bind(fast_done);
  };

  // Emitted at the end of any instruction that stored to memory: if that store landed on an
  // executable page, the instructions after it in this block may no longer be the ones it was
  // compiled from, so stop here and let the caller re-resolve rip from scratch. The high bit marks
  // this as a clean stop rather than the fault an early return normally means.
  // A guest-supplied branch target that is not canonical is a #GP at the branch itself, with rip
  // and rsp both left alone -- branch_target_fault in the interpreter's control_flow_internal.hpp.
  // Reporting it down emit_mem_call's fault channel gets the right reason for free, since
  // JitExecutor derives general_protection from a non-canonical fault address. sar by 47 leaves
  // bits 63:47 sign-replicated, so a canonical target lands on 0 or -1 and nothing else does.
  const auto emit_canonical_target_check = [&](std::size_t fault_index) {
    const auto ok = a.new_label();
    a.mov(call_target, scratch_dst);
    a.sar(call_target, asmjit::imm(47));
    a.inc(call_target);
    a.cmp(call_target, asmjit::imm(1));
    a.j(asmjit::x86::CondCode::kBE, ok);
    a.mov(asmjit::x86::qword_ptr(fault_out), scratch_dst);
    a.mov(asmjit::x86::rax, asmjit::imm(fault_index));
    a.jmp(epilogue);
    a.bind(ok);
  };

  const auto emit_stop_if_must_stop = [&](std::size_t completed) {
    const auto keep_going = a.new_label();
    a.cmp(asmjit::x86::byte_ptr(asmjit::x86::rsp, kMustStopOffset), asmjit::imm(0));
    a.j(asmjit::x86::CondCode::kE, keep_going);
    a.mov(asmjit::x86::rax, asmjit::imm(static_cast<std::uint64_t>(completed) | CompiledBlock::kCleanStopBit));
    a.jmp(epilogue);
    a.bind(keep_going);
  };

  // Calls seven_jit_callout(state, memory_reg, instr_ptr, next_rip). instr_ptr and next_rip are
  // both compile-time constants (the callout'd instruction's own address/length never change), so
  // they're baked in as immediates rather than computed. On failure, reports the instruction's own
  // address as the fault location -- matches what Executor::unsupported() itself reports for the
  // same StopReason::unsupported_instruction case, since there's no guest memory address to point
  // at here.
  const auto emit_callout_call = [&](const iced_x86::Instruction* instr_ptr, std::uint64_t instr_ip,
                                      std::uint64_t next_rip, std::size_t fault_index) {
    a.mov(asmjit::x86::rcx, state);
    a.mov(asmjit::x86::rdx, memory_reg);
    a.mov(asmjit::x86::r8, asmjit::imm(reinterpret_cast<std::uint64_t>(instr_ptr)));
    a.mov(asmjit::x86::r9, asmjit::imm(next_rip));
    a.mov(call_target, asmjit::imm(reinterpret_cast<std::uint64_t>(&seven_jit_callout)));
    a.call(call_target);
    const auto ok = a.new_label();
    a.test(asmjit::x86::al, asmjit::x86::al);
    a.j(asmjit::x86::CondCode::kNZ, ok);
    a.mov(scratch_src, asmjit::imm(instr_ip));
    a.mov(asmjit::x86::qword_ptr(fault_out), scratch_src);
    a.mov(asmjit::x86::rax, asmjit::imm(fault_index));
    a.jmp(epilogue);
    a.bind(ok);
    // Same reasoning as the memory trampolines': a device callback that ran under this handler is
    // free to have installed a hook, and the rest of the block would not see it.
    touched_memory = true;
    const auto no_device = a.new_label();
    a.test(asmjit::x86::al, asmjit::imm(kAccessDeviceRan));
    a.j(asmjit::x86::CondCode::kZ, no_device);
    a.mov(asmjit::x86::byte_ptr(asmjit::x86::rsp, kMustStopOffset), asmjit::imm(1));
    a.bind(no_device);
  };

  // Storage for callout'd instructions' own copies -- see RuntimeKeepalive. Reserved up front so
  // push_back never reallocates mid-loop and invalidates a pointer already baked into earlier
  // codegen.
  std::vector<iced_x86::Instruction> callout_instrs;
  callout_instrs.reserve(instrs.size());

  std::size_t compiled = 0;
  bool ends_in_branch = false;
  for (std::size_t i = 0; i < instrs.size(); ++i) {
    touched_memory = false;
    DescribedInstr instr;
    if (describe(*instrs[i], instr)) {
      const bool is_64 = instr.width == 8;
      const auto dst_reg = is_64 ? scratch_dst : scratch_dst.r32();
      const auto src_reg = is_64 ? scratch_src : scratch_src.r32();

      // Load the operands. Whichever one is memory (at most one can be -- see DescribedInstr) has
      // to be loaded FIRST, via its call. A call clobbers every volatile register, including
      // scratch_dst/scratch_src themselves (rax/rdx) -- loading the other, always-a-plain-register
      // operand before that call would have it stomped the moment the call's argument marshalling
      // (or the callee) touched the same register. Loading it after the call is safe since nothing
      // past that point makes another call for this instruction.
      if (instr.dst_is_memory) {
        load_address(instr.dst_mem);
        emit_mem_call(reinterpret_cast<void*>(&seven_jit_mem_read), instr.width, i);
        if (is_64) a.mov(scratch_dst, asmjit::x86::qword_ptr(asmjit::x86::rsp, kScratchSlotOffset));
        else a.mov(scratch_dst.r32(), asmjit::x86::dword_ptr(asmjit::x86::rsp, kScratchSlotOffset));

        if (instr.src_is_register) {
          const auto src_off = gpr_off + static_cast<int32_t>(instr.src_reg_index) * 8;
          if (is_64) a.mov(scratch_src, asmjit::x86::qword_ptr(state, src_off));
          else a.mov(scratch_src.r32(), asmjit::x86::dword_ptr(state, src_off));
        }
      } else if (instr.src_is_memory) {
        load_address(instr.src_mem);
        emit_mem_call(reinterpret_cast<void*>(&seven_jit_mem_read), instr.width, i);
        if (is_64) a.mov(scratch_src, asmjit::x86::qword_ptr(asmjit::x86::rsp, kScratchSlotOffset));
        else a.mov(scratch_src.r32(), asmjit::x86::dword_ptr(asmjit::x86::rsp, kScratchSlotOffset));

        const auto dst_off = gpr_off + static_cast<int32_t>(instr.dst_index) * 8;
        if (is_64) a.mov(scratch_dst, asmjit::x86::qword_ptr(state, dst_off));
        else a.mov(scratch_dst.r32(), asmjit::x86::dword_ptr(state, dst_off));
      } else {
        const auto dst_off = gpr_off + static_cast<int32_t>(instr.dst_index) * 8;
        if (is_64) a.mov(scratch_dst, asmjit::x86::qword_ptr(state, dst_off));
        else a.mov(scratch_dst.r32(), asmjit::x86::dword_ptr(state, dst_off));

        if (instr.src_is_register) {
          const auto src_off = gpr_off + static_cast<int32_t>(instr.src_reg_index) * 8;
          if (is_64) a.mov(scratch_src, asmjit::x86::qword_ptr(state, src_off));
          else a.mov(scratch_src.r32(), asmjit::x86::dword_ptr(state, src_off));
        }
      }

      // ADC/SBB read the carry flag as an input, not just write one -- native EFLAGS.CF is
      // whatever the host last left it as (and, now, whatever a memory call above left it as
      // too), so it has to be seeded from the guest's CF right before the op, after every operand
      // load (including any calls) is done. `bt` sets CF to the tested bit without touching any
      // GPR, so this doesn't disturb anything the op itself needs. kFlagCF is bit 0 of rflags by
      // construction (see types.hpp), the same bit `bt reg, 0` tests.
      if (instr.op == AluOp::kAdc || instr.op == AluOp::kSbb) {
        a.mov(scratch_rflags, asmjit::x86::qword_ptr(state, rflags_off));
        a.bt(scratch_rflags, 0);
      }

      if (instr.src_is_register || instr.src_is_memory) {
        switch (instr.op) {
          case AluOp::kAdd: a.add(dst_reg, src_reg); break;
          case AluOp::kSub: a.sub(dst_reg, src_reg); break;
          case AluOp::kAnd: a.and_(dst_reg, src_reg); break;
          case AluOp::kOr: a.or_(dst_reg, src_reg); break;
          case AluOp::kXor: a.xor_(dst_reg, src_reg); break;
          case AluOp::kCmp: a.cmp(dst_reg, src_reg); break;
          case AluOp::kAdc: a.adc(dst_reg, src_reg); break;
          case AluOp::kSbb: a.sbb(dst_reg, src_reg); break;
        }
      } else {
        const auto imm = asmjit::imm(instr.src_imm);
        switch (instr.op) {
          case AluOp::kAdd: a.add(dst_reg, imm); break;
          case AluOp::kSub: a.sub(dst_reg, imm); break;
          case AluOp::kAnd: a.and_(dst_reg, imm); break;
          case AluOp::kOr: a.or_(dst_reg, imm); break;
          case AluOp::kXor: a.xor_(dst_reg, imm); break;
          case AluOp::kCmp: a.cmp(dst_reg, imm); break;
          case AluOp::kAdc: a.adc(dst_reg, imm); break;
          case AluOp::kSbb: a.sbb(dst_reg, imm); break;
        }
      }

      const std::uint64_t dead = dead_flags_masks[i] & kAluStatusFlagsMask;
      const std::uint64_t live = kAluStatusFlagsMask & ~dead;
      if (live != 0) {
        a.pushfq();
        a.pop(scratch_flags);
        a.and_(scratch_flags, asmjit::imm(live));
        a.mov(scratch_rflags, asmjit::x86::qword_ptr(state, rflags_off));
        a.and_(scratch_rflags, asmjit::imm(~live));
        a.or_(scratch_rflags, scratch_flags);
        a.mov(asmjit::x86::qword_ptr(state, rflags_off), scratch_rflags);
      }

      // Write back, matching seven_core's own ordering: flags are already committed above
      // regardless of whether this write succeeds (see emit_mem_call's comment).
      if (instr.op != AluOp::kCmp) {
        if (instr.dst_is_memory) {
          if (is_64) a.mov(asmjit::x86::qword_ptr(asmjit::x86::rsp, kScratchSlotOffset), scratch_dst);
          else a.mov(asmjit::x86::dword_ptr(asmjit::x86::rsp, kScratchSlotOffset), scratch_dst.r32());
          emit_mem_call(reinterpret_cast<void*>(&seven_jit_mem_write), instr.width, i);
        } else {
          const auto dst_off = gpr_off + static_cast<int32_t>(instr.dst_index) * 8;
          // A 32-bit destination write zero-extends into the full 64-bit register on real
          // hardware -- storing the full 64-bit scratch_dst here after a 32-bit op reproduces
          // that for free.
          a.mov(asmjit::x86::qword_ptr(state, dst_off), scratch_dst);
        }
      }

      ++compiled;
      if (touched_memory) emit_stop_if_must_stop(compiled);
      continue;
    }

    DescribedShift shift;
    if (describe_shift(*instrs[i], shift)) {
      const auto dst_off = gpr_off + static_cast<int32_t>(shift.dst_index) * 8;
      const auto working = (shift.width == 8) ? scratch_dst : scratch_dst.r32();

      // Load the pre-shift value first -- OF (and, for ROL/ROR, the software CF/OF edge bits) need
      // specific bits of the ORIGINAL operand, and the native shift/rotate below destroys it in
      // place. Using the full 64-bit view for the bt/set sequence (rather than switching to r32 for
      // the 32-bit-width case) is safe because a 32-bit load already zero-extends the upper half,
      // so bit indices 0..(width*8-1) read the same value either way.
      if (shift.width == 8) {
        a.mov(scratch_dst, asmjit::x86::qword_ptr(state, dst_off));
      } else {
        a.mov(scratch_dst.r32(), asmjit::x86::dword_ptr(state, dst_off));
      }

      const auto msb_bit = asmjit::imm(shift.width * 8 - 1);
      const auto next_msb_bit = asmjit::imm(shift.width * 8 - 2);

      // Computes the OF bit seven's interpreter would write, straight from the pre-shift operand's
      // edge bits -- never from native hardware, since OF here is either genuinely undefined
      // (ROL/ROR at masked count > 1, outside the one case real silicon happens to define) or a
      // libLISA-measured quirk (SHL/SHR/SAR at any count) that this project isn't willing to bet on
      // matching whatever CPU actually runs the compiled code. See DescribedShift's comment.
      switch (shift.op) {
        case ShiftRotateOp::kShl:
          a.bt(scratch_dst, msb_bit);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::r10b);
          a.bt(scratch_dst, next_msb_bit);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::dl);
          a.xor_(asmjit::x86::r10b, asmjit::x86::dl);
          break;
        case ShiftRotateOp::kShr:
          a.bt(scratch_dst, msb_bit);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::r10b);
          break;
        case ShiftRotateOp::kSar:
          // Always 0 -- clear the full register rather than special-casing the merge step below.
          a.xor_(scratch_of, scratch_of);
          break;
        case ShiftRotateOp::kRol:
          if (shift.writes_of) {
            a.bt(scratch_dst, msb_bit);
            a.set(asmjit::x86::CondCode::kC, asmjit::x86::r10b);
            a.bt(scratch_dst, next_msb_bit);
            a.set(asmjit::x86::CondCode::kC, asmjit::x86::dl);
            a.xor_(asmjit::x86::r10b, asmjit::x86::dl);
          }
          break;
        case ShiftRotateOp::kRor:
          if (shift.writes_of) {
            a.bt(scratch_dst, asmjit::imm(0));
            a.set(asmjit::x86::CondCode::kC, asmjit::x86::r10b);
            a.bt(scratch_dst, msb_bit);
            a.set(asmjit::x86::CondCode::kC, asmjit::x86::dl);
            a.xor_(asmjit::x86::r10b, asmjit::x86::dl);
          }
          break;
        // RCL's OF formula is identical in shape to ROL's (old_msb ^ old_next_msb) -- it's just
        // unconditional here since describe_shift only ever reaches kRcl with writes_of == true.
        case ShiftRotateOp::kRcl:
          a.bt(scratch_dst, msb_bit);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::r10b);
          a.bt(scratch_dst, next_msb_bit);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::dl);
          a.xor_(asmjit::x86::r10b, asmjit::x86::dl);
          break;
        // RCR's OF formula uses the pre-rotation MSB XORed against the INPUT carry (guest CF
        // before this rotation), not another operand bit like every other case above -- see
        // rotate_carry_right in shift.cpp. Just a plain read into dl here, same shape as RCL's
        // case above -- native CF gets (re-)seeded for the actual rotate in the unconditional
        // block right below regardless, so there's no reason to try to make this bt double as
        // that seed (the xor_ that follows would clobber it anyway -- see that block's comment).
        case ShiftRotateOp::kRcr:
          a.bt(scratch_dst, msb_bit);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::r10b);
          a.mov(scratch_rflags, asmjit::x86::qword_ptr(state, rflags_off));
          a.bt(scratch_rflags, 0);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::dl);
          a.xor_(asmjit::x86::r10b, asmjit::x86::dl);
          break;
      }

      // Both RCL and RCR need native CF seeded from guest CF right before the native rotate --
      // the OF computation above always ends in an xor_ to combine two bt/set results, and XOR
      // unconditionally clears CF as an ordinary side effect (real x86 semantics, not a quirk),
      // so CF can never be trusted to already hold the right value coming out of that switch,
      // regardless of which op it was or what either case tried to do with `bt` along the way.
      // Same bt-only idiom ADC/SBB use (see above): sets native CF to the tested bit without
      // disturbing any GPR, and nothing emitted between here and the native op below touches
      // flags again.
      if (shift.op == ShiftRotateOp::kRcl || shift.op == ShiftRotateOp::kRcr) {
        a.mov(scratch_rflags, asmjit::x86::qword_ptr(state, rflags_off));
        a.bt(scratch_rflags, 0);
      }

      const auto count = asmjit::imm(shift.masked_count);
      switch (shift.op) {
        case ShiftRotateOp::kShl: a.shl(working, count); break;
        case ShiftRotateOp::kShr: a.shr(working, count); break;
        case ShiftRotateOp::kSar: a.sar(working, count); break;
        case ShiftRotateOp::kRol: a.rol(working, count); break;
        case ShiftRotateOp::kRor: a.ror(working, count); break;
        case ShiftRotateOp::kRcl: a.rcl(working, count); break;
        case ShiftRotateOp::kRcr: a.rcr(working, count); break;
      }

      // Same zero-extension-for-free trick as the ALU path: storing the full 64-bit scratch_dst
      // after a 32-bit-width op reproduces real hardware's implicit upper-32-bit clear.
      a.mov(asmjit::x86::qword_ptr(state, dst_off), scratch_dst);

      const std::uint64_t dead = dead_flags_masks[i] & kAluStatusFlagsMask;
      const std::uint64_t live = shift.writable_flags_mask & ~dead;
      // CF/PF/ZF/SF are architecturally well-defined for every masked count this compiler ever
      // emits (masked count is always in [1, width*8-1], so shift_rm/rotate_left/rotate_right's
      // "count < bits" branch is the only one that can ever apply) and match native hardware
      // exactly -- safe to trust from the real pushfq. Same reasoning covers RCL/RCR's CF (which is
      // all `hw_trusted` ever picks up for those two, since writable_flags_mask excludes PF/ZF/SF
      // for them already) -- rotate_carry_left/right's own carry-out is architecturally well-defined
      // and matches a real native rcl/rcr bit for bit. AF is deliberately excluded even though
      // it's part of writable_flags_mask for SHL/SHR/SAR: seven always writes it false, but real
      // hardware leaves it as whatever it already was, so it's handled the same way as OF -- never
      // read off native EFLAGS, and simply left as 0 by omission (see below).
      const std::uint64_t hw_trusted = live & (seven::kFlagCF | seven::kFlagPF | seven::kFlagZF | seven::kFlagSF);
      const bool of_live = shift.writes_of && (live & seven::kFlagOF) != 0;

      if (hw_trusted != 0) {
        a.pushfq();
        a.pop(scratch_flags);
        a.and_(scratch_flags, asmjit::imm(hw_trusted));
      }
      // Guarded on `live`, not on the two sources above, the way the ALU path is: a live flag this
      // instruction writes but neither source produces -- AF, which seven always writes false -- is
      // cleared by the mask below and by nothing else, so skipping the merge would leave it alone.
      if (live != 0) {
        a.mov(scratch_rflags, asmjit::x86::qword_ptr(state, rflags_off));
        a.and_(scratch_rflags, asmjit::imm(~live));
        if (hw_trusted != 0) a.or_(scratch_rflags, scratch_flags);
        if (of_live) {
          a.and_(scratch_of, asmjit::imm(1));
          a.shl(scratch_of, asmjit::imm(11));  // kFlagOF's bit position, same as real EFLAGS.
          a.or_(scratch_rflags, scratch_of);
        }
        a.mov(asmjit::x86::qword_ptr(state, rflags_off), scratch_rflags);
      }

      ++compiled;
      if (touched_memory) emit_stop_if_must_stop(compiled);
      continue;
    }

    DescribedShiftCl shift_cl;
    if (describe_shift_cl(*instrs[i], shift_cl)) {
      const auto dst_off = gpr_off + static_cast<int32_t>(shift_cl.dst_index) * 8;
      const auto working = (shift_cl.width == 8) ? scratch_dst : scratch_dst.r32();

      // Load the pre-shift value first, same reason as the compile-time-count path above: the
      // native shift/rotate destroys it in place, and OF (plus RCL/RCR's carry-seed read) needs
      // the ORIGINAL bits.
      if (shift_cl.width == 8) {
        a.mov(scratch_dst, asmjit::x86::qword_ptr(state, dst_off));
      } else {
        a.mov(scratch_dst.r32(), asmjit::x86::dword_ptr(state, dst_off));
      }

      // Guest CL is the low byte of guest RCX -- load it straight into native cl, UNMASKED. It
      // stays unmasked all the way to the native op below: real hardware masks a cl-sourced shift
      // count by the exact same rule as shift_count_mask (0x1F for 32-bit operands, 0x3F for
      // 64-bit), so there's no need to pre-mask it ourselves for the native op to be correct --
      // only the runtime zero-check just below needs a masked copy, computed separately into
      // scratch_flags so cl itself is never touched.
      a.mov(asmjit::x86::cl, asmjit::x86::byte_ptr(state, gpr_off + 8));
      a.movzx(scratch_flags.r32(), asmjit::x86::cl);
      a.and_(scratch_flags.r32(), asmjit::imm(shift_cl.width == 8 ? 0x3Fu : 0x1Fu));

      // masked count == 0: same "value and flags both unaffected, but the destination write-back
      // still architecturally happens" rule as describe_shift's declined-at-compile-time case --
      // except CL's count isn't known until now, so this has to be a real runtime branch instead
      // of simply not compiling the instruction at all.
      const auto skip_flags = a.new_label();
      a.test(scratch_flags.r32(), scratch_flags.r32());
      a.jz(skip_flags);

      const auto msb_bit = asmjit::imm(shift_cl.width * 8 - 1);
      const auto next_msb_bit = asmjit::imm(shift_cl.width * 8 - 2);

      // OF pre-bits, same formulas as the compile-time-count path -- but ROL/ROR write OF
      // UNCONDITIONALLY here whenever masked != 0 (we're already inside that branch), unlike the
      // masked-count-== 1-only gate the imm8/by-1 path uses for them; see rotate_left/rotate_right's
      // count_is_cl parameter in shift.cpp for the exact rule this reproduces.
      switch (shift_cl.op) {
        case ShiftRotateOp::kShl:
        case ShiftRotateOp::kRol:
          a.bt(scratch_dst, msb_bit);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::r10b);
          a.bt(scratch_dst, next_msb_bit);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::dl);
          a.xor_(asmjit::x86::r10b, asmjit::x86::dl);
          break;
        case ShiftRotateOp::kShr:
          a.bt(scratch_dst, msb_bit);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::r10b);
          break;
        case ShiftRotateOp::kSar:
          a.xor_(scratch_of, scratch_of);
          break;
        case ShiftRotateOp::kRor:
          a.bt(scratch_dst, asmjit::imm(0));
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::r10b);
          a.bt(scratch_dst, msb_bit);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::dl);
          a.xor_(asmjit::x86::r10b, asmjit::x86::dl);
          break;
        case ShiftRotateOp::kRcl:
          a.bt(scratch_dst, msb_bit);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::r10b);
          a.bt(scratch_dst, next_msb_bit);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::dl);
          a.xor_(asmjit::x86::r10b, asmjit::x86::dl);
          break;
        // RCR's OF formula uses the pre-rotation MSB XORed against the INPUT carry (guest CF) --
        // just a plain read into dl here, same shape as kRcl's case above. Native CF gets
        // (re-)seeded for the actual rotate in the unconditional block right below regardless of
        // which op this is (the xor_ that follows would clobber a seed attempted here anyway --
        // see that block's comment).
        case ShiftRotateOp::kRcr:
          a.bt(scratch_dst, msb_bit);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::r10b);
          a.mov(scratch_rflags, asmjit::x86::qword_ptr(state, rflags_off));
          a.bt(scratch_rflags, 0);
          a.set(asmjit::x86::CondCode::kC, asmjit::x86::dl);
          a.xor_(asmjit::x86::r10b, asmjit::x86::dl);
          break;
      }

      // Both RCL and RCR need native CF seeded from guest CF right before the native rotate -- the
      // OF computation above always ends in an xor_ to combine two bt/set results, and XOR
      // unconditionally clears CF as an ordinary side effect, so CF can never be trusted to
      // already hold the right value coming out of that switch.
      if (shift_cl.op == ShiftRotateOp::kRcl || shift_cl.op == ShiftRotateOp::kRcr) {
        a.mov(scratch_rflags, asmjit::x86::qword_ptr(state, rflags_off));
        a.bt(scratch_rflags, 0);
      }

      switch (shift_cl.op) {
        case ShiftRotateOp::kShl: a.shl(working, asmjit::x86::cl); break;
        case ShiftRotateOp::kShr: a.shr(working, asmjit::x86::cl); break;
        case ShiftRotateOp::kSar: a.sar(working, asmjit::x86::cl); break;
        case ShiftRotateOp::kRol: a.rol(working, asmjit::x86::cl); break;
        case ShiftRotateOp::kRor: a.ror(working, asmjit::x86::cl); break;
        case ShiftRotateOp::kRcl: a.rcl(working, asmjit::x86::cl); break;
        case ShiftRotateOp::kRcr: a.rcr(working, asmjit::x86::cl); break;
      }

      // Per-op writable-flags/OF-write rule, matching describe_shift's compile-time-path table
      // exactly except for ROL/ROR's writes_of, which is unconditionally true here (masked != 0 is
      // already guaranteed by the branch above).
      std::uint64_t writable_flags_mask = 0;
      bool writes_of = false;
      switch (shift_cl.op) {
        case ShiftRotateOp::kShl:
        case ShiftRotateOp::kShr:
        case ShiftRotateOp::kSar:
          writable_flags_mask = kAluStatusFlagsMask;
          writes_of = true;
          break;
        case ShiftRotateOp::kRol:
        case ShiftRotateOp::kRor:
        case ShiftRotateOp::kRcl:
        case ShiftRotateOp::kRcr:
          writable_flags_mask = seven::kFlagCF | seven::kFlagOF;
          writes_of = true;
          break;
      }

      const std::uint64_t dead = dead_flags_masks[i] & kAluStatusFlagsMask;
      const std::uint64_t live = writable_flags_mask & ~dead;
      const std::uint64_t hw_trusted = live & (seven::kFlagCF | seven::kFlagPF | seven::kFlagZF | seven::kFlagSF);
      const bool of_live = writes_of && (live & seven::kFlagOF) != 0;

      if (hw_trusted != 0) {
        a.pushfq();
        a.pop(scratch_flags);
        a.and_(scratch_flags, asmjit::imm(hw_trusted));
      }
      // Guarded on `live`, not on the two sources above, the way the ALU path is: a live flag this
      // instruction writes but neither source produces -- AF, which seven always writes false -- is
      // cleared by the mask below and by nothing else, so skipping the merge would leave it alone.
      if (live != 0) {
        a.mov(scratch_rflags, asmjit::x86::qword_ptr(state, rflags_off));
        a.and_(scratch_rflags, asmjit::imm(~live));
        if (hw_trusted != 0) a.or_(scratch_rflags, scratch_flags);
        if (of_live) {
          a.and_(scratch_of, asmjit::imm(1));
          a.shl(scratch_of, asmjit::imm(11));  // kFlagOF's bit position, same as real EFLAGS.
          a.or_(scratch_rflags, scratch_of);
        }
        a.mov(asmjit::x86::qword_ptr(state, rflags_off), scratch_rflags);
      }

      a.bind(skip_flags);
      // Write-back happens on both paths -- covers the masked-to-zero case's own
      // architecturally-required write-back (shift_rm's comment) as well as the ordinary case, and
      // the same zero-extension-for-free trick applies (storing the full 64-bit scratch_dst after
      // a 32-bit-width op reproduces real hardware's implicit upper-32-bit clear).
      a.mov(asmjit::x86::qword_ptr(state, dst_off), scratch_dst);

      ++compiled;
      if (touched_memory) emit_stop_if_must_stop(compiled);
      continue;
    }

    DescribedPushPop push_pop;
    if (describe_push_pop(*instrs[i], push_pop)) {
      if (push_pop.kind == PushPopKind::kPop || push_pop.kind == PushPopKind::kPopMem) {
        // Matches pop_width's exact ordering: read at the CURRENT rsp first -- a fault here leaves
        // rsp untouched, exactly like Executor's pop_width returning early before ever touching
        // gpr[4]. The destination write happens strictly AFTER rsp has already been advanced, same
        // order as pop_operand_width's own read-then-advance-then-write_operand sequence -- this
        // matters both for `pop rsp` (aliasing, see below) and for a memory destination that
        // itself addresses through rsp (e.g. `pop [rsp+8]`): load_address for the destination
        // below runs after rsp is already advanced in state, so it sees the same post-pop rsp
        // write_operand_checked would.
        a.mov(mem_addr, asmjit::x86::qword_ptr(state, rsp_off));
        emit_mem_call(reinterpret_cast<void*>(&seven_jit_mem_read), 8, i);
        a.add(mem_addr, asmjit::imm(8));
        if (push_pop.kind == PushPopKind::kPop) {
          a.mov(asmjit::x86::qword_ptr(state, rsp_off), mem_addr);
          // The popped VALUE ends up as the new rsp for `pop rsp` specifically, overwriting the
          // just-advanced one, because the interpreter's destination write runs last and
          // unconditionally. Writing dst_off after rsp_off here reproduces that aliasing for free
          // rather than needing a special case for reg_index == 4.
          a.mov(scratch_dst, asmjit::x86::qword_ptr(asmjit::x86::rsp, kScratchSlotOffset));
          const auto dst_off = gpr_off + static_cast<int32_t>(push_pop.reg_index) * 8;
          a.mov(asmjit::x86::qword_ptr(state, dst_off), scratch_dst);
        } else {
          // Two orderings have to hold at once here. The destination addresses through the
          // ALREADY-advanced rsp (`pop [rsp+8]` means 8 above the new one), so rsp has to be
          // committed before load_address reads it back out of state. But pop_operand_width puts
          // rsp back when the destination store faults, so it must be the OLD value again by the
          // time the store runs. Stash the advanced one, commit it for the address computation,
          // wind it back for the store, and commit it again only once the store has succeeded.
          a.mov(asmjit::x86::qword_ptr(asmjit::x86::rsp, kTargetSlotOffset), mem_addr);
          a.mov(asmjit::x86::qword_ptr(state, rsp_off), mem_addr);
          // The popped value is still sitting in the scratch slot from the read call above --
          // emit_mem_call's write path reads from that exact same slot, so it round-trips straight
          // to the memory destination with no intermediate register move.
          load_address(push_pop.mem);
          a.mov(call_target, asmjit::x86::qword_ptr(asmjit::x86::rsp, kTargetSlotOffset));
          a.sub(call_target, asmjit::imm(8));
          a.mov(asmjit::x86::qword_ptr(state, rsp_off), call_target);
          emit_mem_call(reinterpret_cast<void*>(&seven_jit_mem_write), 8, i);
          a.mov(scratch_dst, asmjit::x86::qword_ptr(asmjit::x86::rsp, kTargetSlotOffset));
          a.mov(asmjit::x86::qword_ptr(state, rsp_off), scratch_dst);
        }
      } else if (push_pop.kind == PushPopKind::kPushMem) {
        // Matches push_operand_width's ordering (reads the source operand first, then calls
        // push_width) the same way the register/immediate cases below do -- a source operand that
        // itself addresses through rsp (e.g. `push [rsp+8]`) resolves against the OLD rsp, since
        // load_address runs here before rsp is ever touched.
        load_address(push_pop.mem);
        emit_mem_call(reinterpret_cast<void*>(&seven_jit_mem_read), 8, i);
        a.mov(mem_addr, asmjit::x86::qword_ptr(state, rsp_off));
        a.sub(mem_addr, asmjit::imm(8));
        // The value read above is still sitting in the scratch slot -- the write call below reads
        // from that exact same slot, so it round-trips with no intermediate register move.
        emit_mem_call(reinterpret_cast<void*>(&seven_jit_mem_write), 8, i);
        a.mov(asmjit::x86::qword_ptr(state, rsp_off), mem_addr);
      } else {
        // Load the value to push BEFORE touching rsp -- matches push_operand_width's own ordering
        // (reads the source operand first, then calls push_width), which matters for `push rsp`
        // specifically: the OLD rsp is what gets pushed, not the post-decrement one, because the
        // interpreter reads gpr[4] before push_width ever decrements it.
        if (push_pop.kind == PushPopKind::kPushReg) {
          const auto src_off = gpr_off + static_cast<int32_t>(push_pop.reg_index) * 8;
          a.mov(scratch_dst, asmjit::x86::qword_ptr(state, src_off));
        } else {
          a.mov(scratch_dst, asmjit::imm(push_pop.imm));
        }
        // Matches push_width's ordering: rsp only moves once the slot is actually written, so an
        // aborted push leaves it exactly where it was -- same as CALL above.
        a.mov(mem_addr, asmjit::x86::qword_ptr(state, rsp_off));
        a.sub(mem_addr, asmjit::imm(8));
        a.mov(asmjit::x86::qword_ptr(asmjit::x86::rsp, kScratchSlotOffset), scratch_dst);
        emit_mem_call(reinterpret_cast<void*>(&seven_jit_mem_write), 8, i);
        a.mov(asmjit::x86::qword_ptr(state, rsp_off), mem_addr);
      }
      ++compiled;
      if (touched_memory) emit_stop_if_must_stop(compiled);
      continue;
    }

    DescribedBranch branch;
    if (classify_branch(*instrs[i], branch)) {
      switch (branch.kind) {
        case BranchKind::kJmp: {
          a.mov(scratch_dst, asmjit::imm(branch.target));
          a.mov(asmjit::x86::qword_ptr(state, rip_off), scratch_dst);
          break;
        }
        case BranchKind::kJcc: {
          // Same "hardware is the reference" trick this compiler already leans on for ALU flag
          // WRITES, applied here to a branch DECISION instead: restore guest rflags into native
          // EFLAGS and let the real hardware Jcc evaluate the SAME condition the interpreter's
          // handle_code_Jxx_* functions test directly against ctx.state.rflags. Popping guest
          // rflags into native EFLAGS means every bit of it is guest-controlled for the duration,
          // so only the bits the condition actually reads get popped: CF/PF/AF/ZF/SF/OF, plus the
          // reserved bit 1 that is architecturally always set. Everything else is masked off.
          //
          // This used to push guest rflags bit-for-bit, on the argument that TF cannot be set while
          // compiled code runs because JitExecutor checks jit_bypass_eligible() first. That check is
          // made once at block ENTRY and never re-evaluated, and POPFQ turned out to be eligible for
          // the callout bridge -- so `popfq` inlined mid-block could set guest TF, and this popfq
          // then loaded it into the REAL host EFLAGS, raising #DB inside generated code that has no
          // unwind information registered. Three guest instructions killed the host process. POPFQ
          // is no longer callout-eligible (it is in can_fault now), but an invariant this codegen
          // cannot check for itself is the wrong thing to depend on, so the mask stands on its own.
          // DF is masked out for the reason the cld below was added: left set it reverses every
          // rep movs/stos the host runs afterward, CRT internals included. The cld stays as belt and
          // braces now that the mask already clears it.
          constexpr std::uint32_t kBranchReadableFlags =
              0x001u /*CF*/ | 0x002u /*reserved, always 1*/ | 0x004u /*PF*/ | 0x010u /*AF*/ |
              0x040u /*ZF*/ | 0x080u /*SF*/ | 0x800u /*OF*/;
          // Written as literals because they are EFLAGS bit positions, not seven's own encoding --
          // but the two do coincide, and this mask is the only thing keeping guest TF, DF and AC out
          // of the host's real EFLAGS. If seven ever moved a flag, the literals would keep the wrong
          // bits and let through the ones this excludes.
          static_assert(kBranchReadableFlags ==
                            (0x002u | seven::kFlagCF | seven::kFlagPF | seven::kFlagAF |
                             seven::kFlagZF | seven::kFlagSF | seven::kFlagOF),
                        "the popfq mask no longer names exactly the flags a Jcc reads");
          static_assert((kBranchReadableFlags & 0x400u) == 0, "DF must never reach the host's EFLAGS");
          static_assert((kBranchReadableFlags & 0x100u) == 0, "TF must never reach the host's EFLAGS");
          a.mov(scratch_rflags, asmjit::x86::qword_ptr(state, rflags_off));
          a.and_(scratch_rflags, asmjit::imm(kBranchReadableFlags));
          a.push(scratch_rflags);
          a.popfq();
          a.cld();
          const auto taken = a.new_label();
          const auto done = a.new_label();
          a.j(branch.cond, taken);
          a.mov(scratch_dst, asmjit::imm(branch.fallthrough));
          a.mov(asmjit::x86::qword_ptr(state, rip_off), scratch_dst);
          a.jmp(done);
          a.bind(taken);
          a.mov(scratch_dst, asmjit::imm(branch.target));
          a.mov(asmjit::x86::qword_ptr(state, rip_off), scratch_dst);
          a.bind(done);
          break;
        }
        case BranchKind::kCall: {
          // Matches push_width's exact ordering (control_flow_internal.hpp): rsp only moves once
          // the slot is actually written, so a failed push leaves it where it was. mem_addr is
          // non-volatile across the trampoline call, so it still holds the slot afterward.
          a.mov(mem_addr, asmjit::x86::qword_ptr(state, rsp_off));
          a.sub(mem_addr, asmjit::imm(8));
          a.mov(scratch_dst, asmjit::imm(branch.fallthrough));
          a.mov(asmjit::x86::qword_ptr(asmjit::x86::rsp, kScratchSlotOffset), scratch_dst);
          emit_mem_call(reinterpret_cast<void*>(&seven_jit_mem_write), 8, i);
          a.mov(asmjit::x86::qword_ptr(state, rsp_off), mem_addr);
          a.mov(scratch_dst, asmjit::imm(branch.target));
          a.mov(asmjit::x86::qword_ptr(state, rip_off), scratch_dst);
          break;
        }
        case BranchKind::kRet: {
          // Matches pop_width's exact ordering: the read happens against the CURRENT rsp, and rsp
          // only advances after that read succeeds -- a failed pop leaves rsp untouched on the
          // fault path below, exactly like the interpreter's pop_width returning early before
          // ever touching gpr[4].
          a.mov(mem_addr, asmjit::x86::qword_ptr(state, rsp_off));
          emit_mem_call(reinterpret_cast<void*>(&seven_jit_mem_read), 8, i);
          a.mov(scratch_dst, asmjit::x86::qword_ptr(asmjit::x86::rsp, kScratchSlotOffset));
          // ret_width restores the entry rsp before faulting, which here just means checking
          // before either commit below rather than undoing them after.
          emit_canonical_target_check(i);
          a.mov(asmjit::x86::qword_ptr(state, rip_off), scratch_dst);
          a.add(mem_addr, asmjit::imm(8 + branch.ret_imm16));
          a.mov(asmjit::x86::qword_ptr(state, rsp_off), mem_addr);
          break;
        }
        case BranchKind::kJmpIndirect: {
          // Resolve the target, then just write it -- no push, nothing else to order around.
          if (branch.target_is_memory) {
            load_address(branch.target_mem);
            emit_mem_call(reinterpret_cast<void*>(&seven_jit_mem_read), 8, i);
            a.mov(scratch_dst, asmjit::x86::qword_ptr(asmjit::x86::rsp, kScratchSlotOffset));
          } else {
            const auto reg_off = gpr_off + static_cast<int32_t>(branch.target_reg_index) * 8;
            a.mov(scratch_dst, asmjit::x86::qword_ptr(state, reg_off));
          }
          emit_canonical_target_check(i);
          a.mov(asmjit::x86::qword_ptr(state, rip_off), scratch_dst);
          break;
        }
        case BranchKind::kCallIndirect: {
          // Matches call_rm_width's exact ordering (control_flow_internal.hpp): the target is
          // read FIRST -- if that faults (a memory-operand target), the stack is never touched at
          // all, matching read_near_target_width failing before push_width ever runs. Only once
          // the target is resolved does rsp get decremented and the return address pushed, same
          // ordering and same fault semantics as the direct-CALL case above.
          if (branch.target_is_memory) {
            load_address(branch.target_mem);
            emit_mem_call(reinterpret_cast<void*>(&seven_jit_mem_read), 8, i);
            a.mov(scratch_dst, asmjit::x86::qword_ptr(asmjit::x86::rsp, kScratchSlotOffset));
          } else {
            const auto reg_off = gpr_off + static_cast<int32_t>(branch.target_reg_index) * 8;
            a.mov(scratch_dst, asmjit::x86::qword_ptr(state, reg_off));
          }
          // Ahead of the push, matching call_rm_width and the SDM's order: a call to a
          // non-canonical target faults with the return address still unwritten.
          emit_canonical_target_check(i);
          // Stash the resolved target across the push's own call -- can't just reload it from
          // source afterward, since the target operand might itself read through rsp (`call
          // qword ptr [rsp]`), which the push is about to change.
          a.mov(asmjit::x86::qword_ptr(asmjit::x86::rsp, kTargetSlotOffset), scratch_dst);

          a.mov(mem_addr, asmjit::x86::qword_ptr(state, rsp_off));
          a.sub(mem_addr, asmjit::imm(8));
          a.mov(scratch_dst, asmjit::imm(branch.fallthrough));
          a.mov(asmjit::x86::qword_ptr(asmjit::x86::rsp, kScratchSlotOffset), scratch_dst);
          emit_mem_call(reinterpret_cast<void*>(&seven_jit_mem_write), 8, i);
          a.mov(asmjit::x86::qword_ptr(state, rsp_off), mem_addr);

          a.mov(scratch_dst, asmjit::x86::qword_ptr(asmjit::x86::rsp, kTargetSlotOffset));
          a.mov(asmjit::x86::qword_ptr(state, rip_off), scratch_dst);
          break;
        }
        case BranchKind::kLoopFamily: {
          // Matches loop.cpp's decrement_counter/loop_common/jcxz_common exactly: LOOP/LOOPE/LOOPNE
          // decrement the counter FIRST (write-back happens regardless of whether the branch ends
          // up taken), then check for zero; only LOOPE/LOOPNE additionally check guest rflags' ZF
          // -- a value some EARLIER instruction set, unrelated to this decrement's own result, so
          // it's read from state->rflags rather than trusted from native flags. JECXZ/JRCXZ never
          // decrement at all, and branch on the OPPOSITE polarity (taken when already zero).
          const auto taken = a.new_label();
          const auto not_taken = a.new_label();
          const auto done = a.new_label();
          const auto counter_off = gpr_off + static_cast<int32_t>(branch.counter_reg_index) * 8;
          const bool is_64 = branch.counter_width == 8;

          if (branch.loop_kind == LoopFamilyKind::kJecxz) {
            if (is_64) {
              a.mov(scratch_dst, asmjit::x86::qword_ptr(state, counter_off));
              a.test(scratch_dst, scratch_dst);
            } else {
              a.mov(scratch_dst.r32(), asmjit::x86::dword_ptr(state, counter_off));
              a.test(scratch_dst.r32(), scratch_dst.r32());
            }
            a.j(asmjit::x86::CondCode::kZ, taken);
            a.jmp(not_taken);
          } else {
            // A native 32-bit dec zero-extends into the full 64-bit register on write, same as
            // every other 32-bit destination write this compiler already relies on -- storing the
            // full 64-bit scratch_dst back either way reproduces write_register's own masking for
            // free, no separate AND needed.
            if (is_64) {
              a.mov(scratch_dst, asmjit::x86::qword_ptr(state, counter_off));
              a.dec(scratch_dst);
              a.mov(asmjit::x86::qword_ptr(state, counter_off), scratch_dst);
            } else {
              a.mov(scratch_dst.r32(), asmjit::x86::dword_ptr(state, counter_off));
              a.dec(scratch_dst.r32());
              a.mov(asmjit::x86::qword_ptr(state, counter_off), scratch_dst);
            }
            a.j(asmjit::x86::CondCode::kZ, not_taken);
            if (branch.loop_kind != LoopFamilyKind::kLoop) {
              a.test(asmjit::x86::qword_ptr(state, rflags_off), asmjit::imm(seven::kFlagZF));
              const bool want_zf = branch.loop_kind == LoopFamilyKind::kLoope;
              a.j(want_zf ? asmjit::x86::CondCode::kZ : asmjit::x86::CondCode::kNZ, not_taken);
            }
            a.jmp(taken);
          }

          a.bind(taken);
          a.mov(scratch_dst, asmjit::imm(branch.target));
          a.mov(asmjit::x86::qword_ptr(state, rip_off), scratch_dst);
          a.jmp(done);
          a.bind(not_taken);
          a.mov(scratch_dst, asmjit::imm(branch.fallthrough));
          a.mov(asmjit::x86::qword_ptr(state, rip_off), scratch_dst);
          a.bind(done);
          break;
        }
      }

      // A branch is always the last instruction this compile() call emits -- this compiler has no
      // notion of stitching what comes after it (the fallthrough, the taken target, the return
      // address) into the SAME native function; see classify_branch's doc comment. state->rip is
      // already correct at this point (set above on every path that reaches here), so the trailer
      // below just needs to report full completion and fall into the ordinary epilogue -- no
      // rip recomputation from instruction lengths, unlike a pure straight-line block.
      ++compiled;
      ends_in_branch = true;
      break;
    }

    if (classify_callout(*instrs[i])) {
      callout_instrs.push_back(*instrs[i]);
      const auto instr_ip = instrs[i]->ip();
      const auto next_rip = instr_ip + instrs[i]->length();
      emit_callout_call(&callout_instrs.back(), instr_ip, next_rip, i);
      ++compiled;
      if (touched_memory) emit_stop_if_must_stop(compiled);
      continue;
    }

    break;
  }

  if (compiled == 0) return std::nullopt;

  a.mov(asmjit::x86::rax, asmjit::imm(compiled));
  a.bind(epilogue);
  cleanup_and_return();

  if (emit_failures.failed()) return std::nullopt;

  CompiledBlock::EntryFn fn = nullptr;
  const asmjit::Error err = impl_->rt->add(&fn, &code);
  if (err != asmjit::kErrorOk || fn == nullptr) return std::nullopt;

  ++impl_->blocks_emitted;
  auto keepalive = std::make_shared<RuntimeKeepalive>();
  keepalive->rt = impl_->rt;
  keepalive->callout_instrs = std::move(callout_instrs);
  return CompiledBlock(fn, compiled, ends_in_branch, std::shared_ptr<void>(std::move(keepalive)));
}

}  // namespace seven_jit

