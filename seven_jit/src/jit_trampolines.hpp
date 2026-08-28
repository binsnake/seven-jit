#pragma once

#include <cstddef>
#include <cstdint>

#include <iced_x86/instruction.hpp>

#include "seven/memory.hpp"
#include "seven/types.hpp"

// The three functions compiled blocks call back into, plus the status bits they answer with.
// Their addresses are baked into emitted code as immediates, so they need external linkage.
namespace seven_jit::detail {

constexpr std::uint8_t kAccessOk = 1;
constexpr std::uint8_t kAccessCodeEpochMoved = 2;
constexpr std::uint8_t kAccessDeviceRan = 4;

std::uint8_t seven_jit_mem_read(seven::Memory* memory, std::uint64_t address, void* dst, std::size_t size) noexcept;
std::uint8_t seven_jit_mem_write(seven::Memory* memory, std::uint64_t address, const void* src, std::size_t size) noexcept;
std::uint8_t seven_jit_callout(seven::CpuState* state, seven::Memory* memory, const iced_x86::Instruction* instr,
                                std::uint64_t next_rip) noexcept;

}  // namespace seven_jit::detail
