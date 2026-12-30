#include "kernels-check.h"

#include <algorithm>
#include <cstdio>
#include <utility>

#include "kernels/npu_gemm.h"

namespace irodori {

bool check_npu(const Kernels & fast, const Kernels & plain, Precision p) {
    std::mt19937 g(31);
    std::normal_distribution<float> unit(0.0f, 1.0f);
    const DType type = p == Precision::F32 ? DType::F32 : p == Precision::BF16 ? DType::F16 : DType::Q8_0;
    bool ok = true;
    struct Shape {
        int in, count, rows;
    };
    for (Shape s : {Shape{1280, 1, 37}, Shape{1280, 2, 257}, Shape{3680, 1, 19}}) {
        constexpr int out = 1280;
        std::vector<float> x(s.rows * s.in), shift(s.in), scale(s.in), h(x.size()), work(x.size());
        for (float & v : x) v = unit(g);
        for (float & v : shift) v = 0.2f * unit(g);
        for (float & v : scale) v = 0.2f * unit(g);
        const RmsModulate mod{1e-6f, shift.data(), scale.data()};
        if (s.count > 1) plain.rms_norm_modulate(x.data(), s.rows, s.in, mod.eps, mod.shift, mod.scale, h.data());

        Weight source[2];
        Packed packed[2], ref[2];
        GroupWeight group[2];
        std::vector<float> bias[2], y[2];
        LinearOut outputs[2];
        for (int i = 0; i < s.count; i++) {
            source[i] = weight(type, s.in, out, 1, g);
            fast.pack(source[i].source, format_for(p, type, "weight"), packed[i]);
            plain.pack(source[i].source, format_for(Precision::F32, type, "weight"), ref[i]);
            bias[i].resize(out);
            for (float & v : bias[i]) v = 0.1f * unit(g);
            y[i].resize(s.rows * out);
            group[i] = {source[i].source, &packed[i]};
            outputs[i] = {&packed[i], bias[i].data(), y[i].data()};
        }
        fast.prepare_group(group, s.count);
        const uint64_t before = npu_completed_gemms();
        if (s.count == 1) fast.conv1d(x.data(), s.rows, packed[0], bias[0].data(), 1, y[0].data());
        else fast.linear_group(x.data(), s.rows, outputs, s.count, &mod, work.data());
        const auto calls = npu_completed_gemms() - before;
        for (int i = 0; i < s.count; i++) {
            std::vector<float> expected(y[i].size());
            plain.conv1d(s.count == 1 ? x.data() : h.data(), s.rows, ref[i], bias[i].data(), 1, expected.data());
            const double db = snr(y[i], expected);
            // Shared exponents per eight values even at f32 gave 40.09 dB and up on XDNA2 (2026-12-30).
            const bool pass = calls > 0 && db >= 38;
            std::printf("BFP16 from %-4s %d x %d x %d, output %d/%d, device calls %llu: %s SNR %s\n",
                        type_name(type), s.rows, s.in, out, i + 1, s.count, (unsigned long long) calls,
                        pass ? "ok" : "FAILED", snr_text(db).c_str());
            ok = ok && pass;
        }
        if (s.count == 2) {
            // Reuse the input buffer with fewer rounds and a different tail, including the split-activation layout.
            constexpr int start = 13, rows = 37;
            std::vector<float> slice[2];
            LinearOut shorter[2];
            for (int i = 0; i < s.count; i++) {
                slice[i].resize(rows * out);
                shorter[i] = {&packed[i], bias[i].data(), slice[i].data()};
            }
            const uint64_t previous = npu_completed_gemms();
            fast.linear_group(x.data() + start * s.in, rows, shorter, s.count, &mod, work.data());
            for (int i = 0; i < s.count; i++) {
                if (npu_completed_gemms() == previous || !std::equal(slice[i].begin(), slice[i].end(), y[i].begin() + start * out)) {
                    std::printf("FAILED: shorter NPU group did not reproduce output %d\n", i + 1);
                    ok = false;
                }
            }
            // Reversing the group must use the original CPU weights, not the stacked buffer in the wrong order.
            std::swap(outputs[0], outputs[1]);
            const uint64_t done = npu_completed_gemms();
            fast.linear_group(x.data(), s.rows, outputs, s.count, nullptr, nullptr);
            for (int i = 0; i < s.count; i++) {
                std::vector<float> separate(y[i].size());
                fast.conv1d(x.data(), s.rows, packed[i], bias[i].data(), 1, separate.data());
                if (npu_completed_gemms() != done || y[i] != separate) {
                    std::printf("FAILED: reordered NPU group differs from separate CPU calls\n");
                    ok = false;
                }
            }
        }
    }
    return ok;
}

}  // namespace irodori
