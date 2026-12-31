#include "kernels-check.h"

#include <algorithm>
#include <cstdio>
#include <thread>
#include <utility>

#include "kernels/npu_gemm.h"

namespace irodori {

namespace {

/** Layers multiplied together on the device, with their own bias, and the same weights for the plain kernels. */
struct Group {
    int in, out;
    std::vector<Weight> source;
    std::vector<Packed> packed, ref;
    std::vector<std::vector<float>> bias;

    Group(const Kernels & fast, const Kernels & plain, DType type, int in, int out, int count, std::mt19937 & g)
        : in(in), out(out), packed((size_t) count), ref((size_t) count) {
        std::normal_distribution<float> unit(0.0f, 0.1f);
        std::vector<GroupWeight> weights;
        for (int i = 0; i < count; i++) {
            source.push_back(weight(type, in, out, 1, g));
            fast.pack(source[i].source, format_for(fast.precision, type, "weight"), packed[i]);
            plain.pack(source[i].source, format_for(Precision::F32, type, "weight"), ref[i]);
            bias.emplace_back((size_t) out);
            for (float & v : bias[i]) v = unit(g);
            weights.push_back({source[i].source, &packed[i]});
        }
        fast.prepare_group(weights.data(), count);
    }

    int count() const { return (int) packed.size(); }

    std::vector<std::vector<float>> run(const Kernels & fast, const float * x, int rows, const RmsModulate * mod, bool reversed = false) const {
        std::vector<std::vector<float>> y;
        for (int i = 0; i < count(); i++) y.emplace_back((size_t) rows * out);
        std::vector<LinearOut> outs;
        for (int i = 0; i < count(); i++) outs.push_back({&packed[i], bias[i].data(), y[i].data()});
        if (reversed) std::reverse(outs.begin(), outs.end());
        std::vector<float> work((size_t) rows * in);
        if (count() == 1 && !mod) fast.conv1d(x, rows, packed[0], bias[0].data(), 1, y[0].data());
        else fast.linear_group(x, rows, outs.data(), count(), mod, work.data());
        return y;
    }
};

std::vector<float> rows_of(const std::vector<float> & x, int dim, const std::vector<int> & rows) {
    std::vector<float> picked;
    for (int r : rows) picked.insert(picked.end(), x.begin() + (size_t) r * dim, x.begin() + (size_t) (r + 1) * dim);
    return picked;
}

}  // namespace

bool check_npu(const Kernels & fast, const Kernels & plain, DType type) {
    std::mt19937 g(31);
    std::normal_distribution<float> unit(0.0f, 1.0f);
    bool ok = true;
    auto expect = [&](bool pass, const char * what) {
        if (!pass) std::printf("FAILED: %s\n", what);
        ok = ok && pass;
    };
    struct Shape {
        int in, out, count, rows;
        bool modulated;
    };
    // The DiT's four products, attn_o, the stacked q, k, v and gate, the stacked ffn_gate and ffn_up, and ffn_down. 1500
    // rows are 60 s of speech, more than one device call takes.
    for (Shape s : {Shape{1280, 1280, 1, 85, false}, Shape{1280, 1280, 4, 257, true}, Shape{1280, 3680, 2, 131, true},
                    Shape{3680, 1280, 1, 83, false}, Shape{1280, 1280, 4, 1500, true}, Shape{3680, 1280, 1, 1500, false}}) {
        // Every weight type reaches the device as BF16, so one type is enough for the long inputs.
        if (s.rows == 1500 && type != DType::Q8_0) continue;
        std::vector<float> x((size_t) s.rows * s.in), shift((size_t) s.in), scale((size_t) s.in);
        for (float & v : x) v = unit(g);
        for (float & v : shift) v = 0.2f * unit(g);
        for (float & v : scale) v = 0.2f * unit(g);
        const RmsModulate modulation{1e-6f, shift.data(), scale.data()};
        const RmsModulate * mod = s.modulated ? &modulation : nullptr;
        const Group group(fast, plain, type, s.in, s.out, s.count, g);

        const uint64_t before = npu_completed_gemms();
        const auto y = group.run(fast, x.data(), s.rows, mod);
        const auto calls = npu_completed_gemms() - before;

        // The plain kernels are slow, so a long input is compared on rows in each place of a block, and on its last.
        std::vector<int> rows;
        for (int r = 0; r < s.rows; r += s.rows > 300 ? 17 : 1) rows.push_back(r);
        if (rows.back() != s.rows - 1) rows.push_back(s.rows - 1);
        const int n = (int) rows.size();
        std::vector<float> h = rows_of(x, s.in, rows);
        if (mod) {
            const std::vector<float> raw = h;
            plain.rms_norm_modulate(raw.data(), n, s.in, mod->eps, mod->shift, mod->scale, h.data());
        }
        for (int i = 0; i < s.count; i++) {
            std::vector<float> expected((size_t) n * s.out);
            plain.conv1d(h.data(), n, group.ref[i], group.bias[i].data(), 1, expected.data());
            const double db = snr(rows_of(y[i], s.out, rows), expected);
            // BFP16 gave 40.09 dB and up on XDNA2 (2026-12-30). A set offering f32 must meet the usual f32 bound.
            const bool pass = calls > 0 && db >= (fast.precision == Precision::F32 ? 100 : 38);
            std::printf("BFP16 from %-4s %d x %d x %d, output %d/%d, device calls %llu: %s SNR %s\n",
                        type_name(type), s.rows, s.in, s.out, i + 1, s.count, (unsigned long long) calls,
                        pass ? "ok" : "FAILED", snr_text(db).c_str());
            ok = ok && pass;
        }

        if (s.rows == 257) {
            // Reuse the input buffer with fewer rounds and a different tail, including the split-activation layout.
            constexpr int start = 13, fewer = 85;
            uint64_t done = npu_completed_gemms();
            const auto slice = group.run(fast, x.data() + (size_t) start * s.in, fewer, mod);
            bool same = npu_completed_gemms() > done;
            for (int i = 0; i < s.count; i++) same = same && std::equal(slice[i].begin(), slice[i].end(), y[i].begin() + (size_t) start * s.out);
            expect(same, "a shorter NPU group did not reproduce the longer one's rows");

            // Two syntheses at once (--parallel) share the device buffers.
            std::vector<std::vector<float>> other;
            uint64_t other_calls = 0;
            std::thread second([&] {
                other = group.run(fast, x.data(), s.rows, mod);
                other_calls = npu_completed_gemms();
            });
            const auto again = group.run(fast, x.data(), s.rows, mod);
            second.join();
            expect(other_calls > 0 && again == y && other == y, "two NPU groups at once changed a result");

            // Reversing the group must use the original CPU weights, not the stacked buffer in the wrong order.
            done = npu_completed_gemms();
            const auto reversed = group.run(fast, x.data(), s.rows, nullptr, true);
            const NpuRequestScope cpu(false);
            same = npu_completed_gemms() == done;
            for (int i = 0; i < s.count; i++) {
                std::vector<float> separate((size_t) s.rows * s.out);
                fast.conv1d(x.data(), s.rows, group.packed[i], group.bias[i].data(), 1, separate.data());
                same = same && reversed[i] == separate;
            }
            expect(same && npu_completed_gemms() == done, "a reordered NPU group differs from separate CPU calls");
        }

        const int least = npu_min_rows();
        if (s.rows == 85 && least > 1 && least <= s.rows) {
            uint64_t done = npu_completed_gemms();
            const auto below = group.run(fast, x.data(), least - 1, mod);
            expect(npu_completed_gemms() == done, "fewer rows than the least ran on the device");
            group.run(fast, x.data(), least, mod);
            expect(npu_completed_gemms() > done, "the least number of rows did not run on the device");
            const NpuRequestScope cpu(false);
            done = npu_completed_gemms();
            expect(group.run(fast, x.data(), least - 1, mod) == below, "fewer rows than the least differ from the CPU's");
            group.run(fast, x.data(), s.rows, mod);
            expect(npu_completed_gemms() == done, "a CPU request ran on the device");
        }
    }
    return ok;
}

}  // namespace irodori
