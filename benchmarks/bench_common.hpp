#pragma once

#include <chrono>
#include <cstdint>
#include <string>

namespace bench {

// One benchmark's result. `matched_interpreter` is the correctness gate: every benchmark must
// verify its JIT path and the plain interpreter land on the same final CpuState (registers, and
// rflags where relevant) before its timing numbers are trusted. A benchmark that reports false
// here means something is actually wrong, not just slow -- main.cpp prints it as a failure, not a
// number to cite. Never build a benchmark that skips this check, timing something that doesn't
// even do the same thing is not a benchmark.
struct Result {
  std::string name;
  std::string description;
  std::uint64_t instructions = 0;
  double jit_ns = 0.0;
  double interp_ns = 0.0;
  bool matched_interpreter = false;

  [[nodiscard]] double jit_ns_per_instr() const noexcept {
    return jit_ns / static_cast<double>(instructions);
  }
  [[nodiscard]] double interp_ns_per_instr() const noexcept {
    return interp_ns / static_cast<double>(instructions);
  }
  [[nodiscard]] double speedup() const noexcept { return interp_ns / jit_ns; }
};

class Timer {
 public:
  void start() noexcept { start_ = std::chrono::steady_clock::now(); }
  [[nodiscard]] double stop_ns() const noexcept {
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start_).count();
  }

 private:
  std::chrono::steady_clock::time_point start_;
};

}  // namespace bench
