#pragma once

namespace irodori {

inline constexpr char kBackendOptions[] =
    "  --cpu                      use CPU kernels only\n"
#ifdef IRODORI_NPU
    "  --npu                      require XDNA2 for large DiT products (BFP16, DiT precision int8 or bf16)\n"
    "  --xclbin FILE              use this audio_gemm.xclbin instead of the default search path\n"
#endif
    ;

// The worker, say and serve commands, from argv[1] on.
int serve(int argc, char ** argv);

}  // namespace irodori
