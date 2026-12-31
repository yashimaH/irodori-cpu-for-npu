#pragma once

#include <string>

#include "kernels.h"

namespace irodori {

// Dispatch runs on the request thread, even when packing uses the worker pool.
class NpuRequestScope {
    inline static thread_local bool enabled_ = true;
    bool previous_;

public:
    explicit NpuRequestScope(bool allow) : previous_(enabled_) { enabled_ = previous_ && allow; }
    ~NpuRequestScope() { enabled_ = previous_; }
    NpuRequestScope(const NpuRequestScope &) = delete;
    NpuRequestScope & operator=(const NpuRequestScope &) = delete;
    static bool enabled() { return enabled_; }
};

Fit npu_fit(const Precisions & p, std::string & note);
const Kernels & npu_kernels();
void npu_set_xclbin(const std::string & path);
/** Completed device calls on this thread, excluding CPU fallbacks. */
uint64_t npu_completed_gemms();
/** Products of fewer rows run on the CPU (IRODORI_NPU_MIN_ROWS). Needs an npu_fit() that ran. */
int npu_min_rows();

}  // namespace irodori
