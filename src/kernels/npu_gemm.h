#pragma once

#include <string>

#include "kernels.h"

namespace irodori {

Fit npu_fit(const Precisions & p, std::string & note);
const Kernels & npu_kernels();
void npu_set_xclbin(const std::string & path);
/** Completed device calls on this thread, excluding CPU fallbacks. */
uint64_t npu_completed_gemms();

}  // namespace irodori
