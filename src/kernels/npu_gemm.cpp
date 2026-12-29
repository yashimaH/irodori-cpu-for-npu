#include "kernels/npu_gemm.h"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "gguf.h"
#include "kernels/avx512.h"
#include "parallel.h"
#include "path-env.h"

#include "xrt/experimental/xrt_ini.h"
#include "npu_utils/npu_utils.hpp"
#include "qwen3_asr_audio_gemm_seq.hpp"

namespace seqg = qwen3_asr_audio_gemm_seq;

namespace irodori {

const Kernels & avx512_kernels();

namespace {

constexpr float kLoScale = 256.0f;
constexpr uint32_t kMaxNbPerChunk = 8;  // 128 * (1024 * 8) == 2^20 (DMA y round stride limit)

std::string g_xclbin_override;
thread_local uint64_t g_completed_gemms = 0;
std::atomic<uint64_t> g_next_weight_id{1};
std::atomic<bool> g_engine_alive{false};

bool env_truthy(const char * name) {
    const char * v = std::getenv(name);
    return v && v[0] && std::strcmp(v, "0") != 0;
}

int env_int(const char * name, int fallback) {
    const char * v = std::getenv(name);
    if (!v || !v[0]) return fallback;
    const int n = std::atoi(v);
    return n > 0 ? n : fallback;
}

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline float bf16_to_f32_val(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline __m512 load_bf16_16(const uint16_t * p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(
        _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p))), 16));
}

inline __m512 round_bf16_16(__m512 v) {
    __m512i u = _mm512_castps_si512(v);
    u = _mm512_add_epi32(
        u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1))));
    return _mm512_castsi512_ps(_mm512_and_si512(u, _mm512_set1_epi32((int) 0xFFFF0000u)));
}

// Two bfp16ebs8 blocks from 16 float32 lanes (matching seqg::encode_block / qwen3_asr_audio_gemm_npu.cpp).
inline void encode2(uint8_t * o0, uint8_t * o1, const float * a, float * rest) {
    const __m512i one = _mm512_set1_epi32(1);
    __m512i u = _mm512_castps_si512(_mm512_loadu_ps(a));
    u = _mm512_srli_epi32(
        _mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), _mm512_and_si512(_mm512_srli_epi32(u, 16), one))), 16);
    const __m512i ex = _mm512_and_si512(_mm512_srli_epi32(u, 7), _mm512_set1_epi32(0xFF));
    const __m512i x1 = _mm512_set_epi32(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
    const __m512i x2 = _mm512_set_epi32(13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2);
    const __m512i x4 = _mm512_set_epi32(11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4);
    __m512i mx = _mm512_max_epi32(ex, _mm512_permutexvar_epi32(x1, ex));
    mx = _mm512_max_epi32(mx, _mm512_permutexvar_epi32(x2, mx));
    mx = _mm512_max_epi32(mx, _mm512_permutexvar_epi32(x4, mx));
    __m512i mag = _mm512_slli_epi32(_mm512_and_si512(u, _mm512_set1_epi32(0x7F)), 16);
    mag = _mm512_mask_or_epi32(mag, _mm512_test_epi32_mask(ex, ex), mag, _mm512_set1_epi32(0x800000));
    const __m512i s = _mm512_mask_sub_epi32(mag, _mm512_test_epi32_mask(u, _mm512_set1_epi32(0x8000)), _mm512_setzero_si512(), mag);
    const __m512i sh = _mm512_min_epi32(_mm512_sub_epi32(_mm512_add_epi32(mx, _mm512_set1_epi32(17)), ex), _mm512_set1_epi32(31));
    __m512i q = _mm512_srav_epi32(s, sh);
    const __m512i rem = _mm512_sub_epi32(s, _mm512_sllv_epi32(q, sh));
    const __m512i half = _mm512_sllv_epi32(one, _mm512_sub_epi32(sh, one));
    const __mmask16 up =
        _mm512_cmpgt_epi32_mask(rem, half) | (_mm512_cmpeq_epi32_mask(rem, half) & _mm512_test_epi32_mask(q, one));
    q = _mm512_min_epi32(_mm512_mask_add_epi32(q, up, q, one), _mm512_set1_epi32(127));
    alignas(16) uint8_t qb[16], eb[16];
    _mm_store_si128(reinterpret_cast<__m128i *>(qb), _mm512_cvtepi32_epi8(q));
    _mm_store_si128(reinterpret_cast<__m128i *>(eb), _mm512_cvtepi32_epi8(mx));
    o0[0] = eb[0];
    std::memcpy(o0 + 1, qb, 8);
    o1[0] = eb[8];
    std::memcpy(o1 + 1, qb + 8, 8);
    if (rest) {
        const __m512 scale = _mm512_castsi512_ps(
            _mm512_slli_epi32(_mm512_max_epi32(_mm512_sub_epi32(mx, _mm512_set1_epi32(6)), _mm512_setzero_si512()), 23));
        const __m512 val = _mm512_mul_ps(_mm512_cvtepi32_ps(q), scale);
        const __m512 a_bf = _mm512_castsi512_ps(_mm512_slli_epi32(u, 16));
        _mm512_storeu_ps(rest, _mm512_mul_ps(_mm512_sub_ps(a_bf, val), _mm512_set1_ps(kLoScale)));
    }
}

inline void encode_tail(uint8_t * hi, uint8_t * lo, const float * a, int k8, int K) {
    uint16_t v[8] = {}, w[8] = {};
    for (int i = 0; i < 8; i++) {
        if (a && 8 * k8 + i < K) v[i] = f32_to_bf16_rne(a[8 * k8 + i]);
    }
    seqg::encode_block(hi, v);
    if (!lo) return;
    for (int i = 0; i < 8; i++) {
        w[i] = f32_to_bf16_rne((bf16_to_f32_val(v[i]) - std::ldexp((float) (int8_t) hi[1 + i], (int) hi[0] - 133)) * kLoScale);
    }
    seqg::encode_block(lo, w);
}

inline int pad_k(int K) {
    const int k = (K + 127) / 128 * 128;
    return k / 128 > (int) seqg::KC_SINGLE ? (K + 511) / 512 * 512 : k;
}

inline void modulate_row_avx512(const float * xr, int dim, const RmsModulate & mod, float * yr) {
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 norm = _mm512_set1_ps(avx512::rms_scale(xr, dim, mod.eps));
    for (int i = 0; i < dim; i += 16) {
        const __mmask16 m = avx512::lanes(dim - i);
        const __m512 xv = _mm512_maskz_loadu_ps(m, xr + i);
        const __m512 sv = _mm512_add_ps(_mm512_maskz_loadu_ps(m, mod.scale + i), one);
        const __m512 sh = _mm512_maskz_loadu_ps(m, mod.shift + i);
        _mm512_mask_storeu_ps(yr + i, m, _mm512_fmadd_ps(_mm512_mul_ps(xv, norm), sv, sh));
    }
}

std::string find_xclbin() {
    namespace fs = std::filesystem;
    std::vector<fs::path> candidates;
    if (!g_xclbin_override.empty()) {
        const auto path = fs::u8path(g_xclbin_override);
        if (!fs::is_regular_file(path)) throw std::runtime_error("cannot open --xclbin " + g_xclbin_override);
        return path.string();
    }
    candidates.push_back(path_from_env("IRODORI_NPU_XCLBIN"));
#ifdef _WIN32
    wchar_t exe_buf[MAX_PATH];
    const DWORD n = GetModuleFileNameW(nullptr, exe_buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        const fs::path exe_dir = fs::path(exe_buf).parent_path();
        candidates.push_back(exe_dir / "audio_gemm.xclbin");
        candidates.push_back(exe_dir / "xclbins" / "audio_gemm.xclbin");
    }
#endif
#ifdef IRODORI_DEFAULT_XCLBIN
    candidates.push_back(fs::u8path(IRODORI_DEFAULT_XCLBIN));
#endif
    for (const fs::path & p : candidates) {
        std::error_code ec;
        if (!p.empty() && fs::is_regular_file(p, ec)) return p.string();
    }
    return "";
}

struct NpuWeightMeta {
    uint64_t id = 0;
    int in = 0;
    int out = 0;
    std::mutex bf16_mu;
    std::vector<uint16_t> bf16;  // temporary row-major [out, in] BF16 staging until packed into NPU BO

    ~NpuWeightMeta();
};

class ArrayLockGuard {
public:
#ifdef _WIN32
    explicit ArrayLockGuard(HANDLE h) : h_(h) {
        const DWORD r = WaitForSingleObject(h_, INFINITE);
        if (r == WAIT_ABANDONED) {
            std::fprintf(stderr, "npu: previous owner abandoned Global\\flm_d3_array\n");
        } else if (r != WAIT_OBJECT_0) {
            throw std::runtime_error("cannot lock Global\\flm_d3_array (Windows error " + std::to_string(GetLastError()) + ")");
        }
    }
    ~ArrayLockGuard() {
        if (!ReleaseMutex(h_)) std::fprintf(stderr, "npu: cannot release Global\\flm_d3_array (Windows error %lu)\n", GetLastError());
    }
#else
    explicit ArrayLockGuard(void *) {}
#endif
    ArrayLockGuard(const ArrayLockGuard &) = delete;
    ArrayLockGuard & operator=(const ArrayLockGuard &) = delete;

private:
#ifdef _WIN32
    HANDLE h_ = nullptr;
#endif
};

class NpuEngine {
public:
    static NpuEngine & instance() {
        static NpuEngine eng;
        return eng;
    }

    NpuEngine() { g_engine_alive.store(true, std::memory_order_release); }

    ~NpuEngine() {
        g_engine_alive.store(false, std::memory_order_release);
        groups_.clear();
        x_ = buffer<uint8_t>();
        y_ = buffer<uint16_t>();
        apps_.clear();
        io_app_.reset();
        xclbin_mgr_.reset();
        device_.reset();
#ifdef _WIN32
        if (array_mutex_) {
            CloseHandle(array_mutex_);
            array_mutex_ = nullptr;
        }
#endif
    }

    bool ensure_ready(std::string & err) {
        std::call_once(init_once_, [&]() {
            exact_a_ = env_truthy("IRODORI_NPU_EXACT") || env_truthy("IRODORI_NPU_EXACT_A");
            exact_w_ = env_truthy("IRODORI_NPU_EXACT") || env_truthy("IRODORI_NPU_EXACT_W");
            min_rows_ = env_int("IRODORI_NPU_MIN_ROWS", 16);
            prof_ = env_truthy("IRODORI_NPU_PROF");

            try {
                const std::string xclbin = find_xclbin();
                if (xclbin.empty()) {
                    throw std::runtime_error("audio_gemm.xclbin not found (set IRODORI_NPU_XCLBIN or place beside executable)");
                }
#ifdef _WIN32
                // CreateMutex asks for all access to an existing FLM mutex, even when its ACL allows waiting.
                array_mutex_ = CreateMutexExW(nullptr, L"Global\\flm_d3_array", 0, SYNCHRONIZE);
                if (!array_mutex_) {
                    throw std::runtime_error("cannot open Global\\flm_d3_array (Windows error " + std::to_string(GetLastError()) + ")");
                }
#endif
                try {
                    xrt::ini::set("Runtime.disable_residency_controller", "true");
                } catch (...) {
                    // Already initialized by XRT; non-fatal.
                }
                device_ = std::make_unique<xrt::device>(0);
                xclbin_mgr_ = std::make_unique<npu_xclbin_manager>(device_npu2, device_.get(), /*enable_preemption=*/true);
                app_mgr_ = xclbin_mgr_->register_xclbin(xclbin);
                io_app_ = std::make_unique<npu_app>(app_mgr_->create_app());
                ready_ = true;
            } catch (const std::exception & e) {
                init_err_ = e.what();
                std::fprintf(stderr, "npu: unavailable: %s\n", init_err_.c_str());
                io_app_.reset();
                app_mgr_ = nullptr;
                xclbin_mgr_.reset();
                device_.reset();
            }
        });
        if (!ready_) err = init_err_;
        return ready_;
    }

    bool exact_a() const { return exact_a_; }
    bool exact_w() const { return exact_w_; }
    int min_rows() const { return min_rows_; }

    void erase_weight_id(uint64_t id) {
        std::lock_guard<std::mutex> lock(cache_mu_);
        for (auto it = groups_.begin(); it != groups_.end();) {
            if (std::find(it->first.begin(), it->first.end(), id) != it->first.end()) {
                it = groups_.erase(it);
            } else {
                ++it;
            }
        }
    }

    struct SubOut {
        int out_idx = 0;
        int col_off = 0;
        int out_dim = 0;
    };

    struct GroupChunk {
        int N = 0;
        int K = 0;
        int n_pad = 0;
        int k_pad = 0;
        bool split_a = false;
        bool split_w = false;
        buffer<uint8_t> w;
        std::vector<SubOut> subs;
    };

    struct GroupEntry {
        int K = 0;
        std::vector<GroupChunk> chunks;
    };

    std::shared_ptr<GroupEntry> get_or_build_group(const Packed * const * ws, int n, bool release_staging) {
        std::string err;
        if (!ensure_ready(err)) return nullptr;

        std::vector<uint64_t> key;
        key.reserve((size_t) n);
        std::vector<std::shared_ptr<NpuWeightMeta>> metas;
        metas.reserve((size_t) n);
        const int K = (int) ws[0]->in;
        for (int i = 0; i < n; i++) {
            if (!ws[i] || ws[i]->k != 1 || (int) ws[i]->in != K) return nullptr;
            auto meta = std::static_pointer_cast<NpuWeightMeta>(ws[i]->extra);
            if (!meta) return nullptr;
            key.push_back(meta->id);
            metas.push_back(std::move(meta));
        }

        {
            std::lock_guard<std::mutex> lock(cache_mu_);
            const auto it = groups_.find(key);
            if (it != groups_.end()) return it->second;
        }

        // Build outside cache_mu_, locking each meta's staging buffer.
        for (const auto & meta : metas) {
            std::lock_guard<std::mutex> ml(meta->bf16_mu);
            if (meta->bf16.empty()) return nullptr;  // Staging already freed for a different grouping.
        }

        auto entry = std::make_shared<GroupEntry>();
        entry->K = K;
        const int k_pad = pad_k(K);
        const int w_mult = exact_w_ ? 2 : 1;
        const int max_n_per_chunk = (int) (kMaxNbPerChunk * seqg::BLOCK_COLS) / w_mult;

        int i = 0;
        while (i < n) {
            GroupChunk chunk;
            chunk.K = K;
            chunk.k_pad = k_pad;
            chunk.split_a = exact_a_;
            chunk.split_w = exact_w_;
            int col_off = 0;
            while (i < n) {
                const int d = metas[(size_t) i]->out;
                if (col_off > 0 && col_off + d > max_n_per_chunk) break;
                if (d > max_n_per_chunk) return nullptr;  // Single weight wider than max chunk.
                chunk.subs.push_back({i, col_off, d});
                col_off += d;
                i++;
            }
            chunk.N = col_off;
            chunk.n_pad = ((w_mult * chunk.N + 1023) / 1024) * 1024;
            pack_chunk_weights(chunk, metas);
            entry->chunks.push_back(std::move(chunk));
        }

        {
            std::lock_guard<std::mutex> lock(cache_mu_);
            auto [it, inserted] = groups_.emplace(std::move(key), entry);
            entry = it->second;
        }

        if (release_staging) {
            for (const auto & meta : metas) {
                std::lock_guard<std::mutex> ml(meta->bf16_mu);
                std::vector<uint16_t>().swap(meta->bf16);
            }
        }
        return entry;
    }

    bool run_group(const float * x, int64_t rows, const LinearOut * outs, int n, const RmsModulate * mod) {
        if (rows < min_rows_ || n <= 0) return false;
        std::vector<const Packed *> ws((size_t) n);
        for (int i = 0; i < n; i++) {
            if (!outs[i].w || !outs[i].w->extra) return false;
            ws[(size_t) i] = outs[i].w;
        }
        auto entry = get_or_build_group(ws.data(), n, /*release_staging=*/false);
        if (!entry) return false;

        std::lock_guard<std::mutex> lock(exec_mu_);
        const int M = (int) rows;
        const int K = entry->K;

        for (GroupChunk & chunk : entry->chunks) {
            const uint32_t KC = (uint32_t) (chunk.k_pad / 128);
            const uint32_t NB = (uint32_t) (chunk.n_pad / 1024);
            const bool stream = KC > seqg::KC_SINGLE;
            const int parts = chunk.split_a ? 2 : 1;
            const int cap =
                (int) (stream ? std::min(seqg::MAX_ROUNDS, seqg::MAX_QUEUE_REPEAT / KC) : seqg::MAX_ROUNDS) * 256 / parts;
            const int calls = (M + cap - 1) / cap;
            const int per = ((M + calls - 1) / calls + 15) / 16 * 16;

            using Clk = std::chrono::steady_clock;
            for (int m0 = 0; m0 < M; m0 += per) {
                const int r_cnt = std::min(per, M - m0);
                const int rows16 = (r_cnt + 15) / 16 * 16;
                const int R = (parts * rows16 + 255) / 256;
                const size_t xb = seqg::x_bytes((uint32_t) rows16, (uint32_t) chunk.k_pad);
                const size_t xr = seqg::x_bytes((uint32_t) (R * 256), (uint32_t) chunk.k_pad);
                const size_t ye = (size_t) rows16 * (size_t) chunk.n_pad;
                grow_io(xr, (size_t) R * 256 * (size_t) chunk.n_pad);

                const auto t0 = Clk::now();
                pack_x_rows(x_.data(), chunk.split_a ? x_.data() + xb : nullptr, x, K, m0, r_cnt, (int) KC, mod);
                if (xr > (size_t) parts * xb) {
                    std::memset(x_.data() + (size_t) parts * xb, 0, xr - (size_t) parts * xb);
                }
                x_.sync_to_device_bytes(xr);
                const auto t1 = Clk::now();

                {
                    ArrayLockGuard arr_guard(array_mutex_);
                    app_for((uint32_t) R, KC, NB)(y_, x_, chunk.w);
                }
                const auto t2 = Clk::now();

                y_.sync_from_device_bytes((size_t) parts * ye * sizeof(uint16_t));
                ++g_completed_gemms;
                unpack_y_rows(chunk, outs, m0, r_cnt, ye);
                const auto t3 = Clk::now();

                if (prof_) {
                    auto ms = [](Clk::duration d) { return std::chrono::duration<double, std::milli>(d).count(); };
                    std::fprintf(stderr, "[npu_gemm] M=%d K=%d N=%d R=%d KC=%u NB=%u: pack=%.2f npu=%.2f unpack=%.2f ms\n",
                                 r_cnt, K, chunk.N, R, KC, NB, ms(t1 - t0), ms(t2 - t1), ms(t3 - t2));
                }
            }
        }
        return true;
    }

private:
    using ShapeKey = std::tuple<uint32_t, uint32_t, uint32_t>;

    npu_app & app_for(uint32_t rounds, uint32_t kc, uint32_t nb) {
        const ShapeKey key{rounds, kc, nb};
        const auto it = apps_.find(key);
        if (it != apps_.end()) return *it->second;
        auto app = std::make_unique<npu_app>(app_mgr_->create_app());
        seqg::call_t call{rounds, kc, nb, nb * seqg::BLOCK_COLS, /*act=*/0};
        seqg::gen_gemm(app->seq(), call);
        return *apps_.emplace(key, std::move(app)).first->second;
    }

    void grow_io(size_t x_bytes, size_t y_elems) {
        if (x_.size() < x_bytes) x_ = io_app_->create_bo_buffer<uint8_t>(x_bytes);
        if (y_.size() < y_elems) y_ = io_app_->create_bo_buffer<uint16_t>(y_elems);
    }

    void pack_chunk_weights(GroupChunk & chunk, const std::vector<std::shared_ptr<NpuWeightMeta>> & metas) {
        const int K = chunk.K;
        const int N = chunk.N;
        const int n_pad = chunk.n_pad;
        const int k_pad = chunk.k_pad;
        const int KC = k_pad / 128;
        const size_t half_bytes = (size_t) seqg::W_HALF_WORDS * 4;
        const bool split_w = chunk.split_w;
        const int total_n = split_w ? 2 * N : N;

        // Build row lookup table mapping packed row [0..N) -> (meta_ptr, local_row).
        struct RowRef {
            const uint16_t * row = nullptr;
        };
        std::vector<RowRef> rows((size_t) N);
        for (const SubOut & sub : chunk.subs) {
            const auto & meta = metas[(size_t) sub.out_idx];
            for (int r = 0; r < sub.out_dim; r++) {
                rows[(size_t) (sub.col_off + r)].row = meta->bf16.data() + (size_t) r * (size_t) K;
            }
        }

        {
            std::lock_guard<std::mutex> lock(exec_mu_);
            chunk.w = io_app_->create_bo_buffer<uint8_t>(seqg::w_bytes((uint32_t) n_pad, (uint32_t) k_pad));
        }
        uint8_t * dst = chunk.w.data();
        std::memset(dst, 0, chunk.w.size());

        parallel_for((int64_t) n_pad, [&](int64_t n64) {
            const int n = (int) n64;
            const int nb = n / 1024;
            const int col = (n / 128) % 8;
            const int h = (n / 64) % 2;
            const int jp = (n / 16) % 4;
            const int j = (n / 8) % 2;
            const int c8 = n % 8;
            const bool is_lo = split_w && n >= N && n < total_n;
            const bool valid = n < total_n;
            const uint16_t * src_row = valid ? rows[(size_t) (is_lo ? (n - N) : n)].row : nullptr;

            for (int kc = 0; kc < KC; kc++) {
                uint8_t * ch = dst + ((((size_t) nb * 8 + (size_t) col) * (size_t) KC + (size_t) kc) * 2 + (size_t) h) * half_bytes;
                for (int kt = 0; kt < 16; kt++) {
                    uint16_t v[8] = {};
                    if (src_row) {
                        const int k0 = kc * 128 + kt * 8;
                        for (int ii = 0; ii < 8 && k0 + ii < K; ii++) v[ii] = src_row[k0 + ii];
                    }
                    uint8_t * block_dst = ch + ((size_t) (jp * 16 + kt) * 2 + (size_t) j) * 72 + (size_t) c8 * 9;
                    if (!is_lo) {
                        seqg::encode_block(block_dst, v);
                    } else {
                        uint8_t hi_e[9];
                        seqg::encode_block(hi_e, v);
                        uint16_t wv[8] = {};
                        for (int ii = 0; ii < 8; ii++) {
                            const float resid =
                                (bf16_to_f32_val(v[ii]) - std::ldexp((float) (int8_t) hi_e[1 + ii], (int) hi_e[0] - 133)) * kLoScale;
                            wv[ii] = f32_to_bf16_rne(resid);
                        }
                        seqg::encode_block(block_dst, wv);
                    }
                }
                // Bias is kept 0 in weight BO and added in FP32 during unpack.
            }
        });
        chunk.w.sync_to_device();
    }

    static void pack_x_rows(uint8_t * hi, uint8_t * lo, const float * x, int K, int m0, int r_cnt, int KC,
                            const RmsModulate * mod) {
        static constexpr size_t kBlock = (size_t) seqg::X_BLOCK_WORDS * 4;
        const int n_rb = (r_cnt + 15) / 16;
        parallel_for((int64_t) n_rb, [&](int64_t rb64) {
            const int rb = (int) rb64;
            const bool full = rb * 16 + 16 <= r_cnt;
            thread_local std::vector<float> tl_mod;
            const float * a[16];
            if (mod) {
                if ((int) tl_mod.size() < 16 * K) tl_mod.resize((size_t) 16 * (size_t) K);
                for (int i = 0; i < 16; i++) {
                    if (rb * 16 + i < r_cnt) {
                        float * dst = tl_mod.data() + (size_t) i * (size_t) K;
                        modulate_row_avx512(x + (size_t) (m0 + rb * 16 + i) * (size_t) K, K, *mod, dst);
                        a[i] = dst;
                    } else {
                        a[i] = nullptr;
                    }
                }
            } else {
                for (int i = 0; i < 16; i++) {
                    a[i] = (rb * 16 + i < r_cnt) ? (x + (size_t) (m0 + rb * 16 + i) * (size_t) K) : nullptr;
                }
            }
            alignas(64) uint8_t bh[kBlock], bl[kBlock];
            for (int kc = 0; kc < KC; kc++) {
                if (!full) {
                    std::memset(bh, 0, kBlock);
                    if (lo) std::memset(bl, 0, kBlock);
                }
                for (int i = 0; i < 16; i++) {
                    if (!a[i]) continue;
                    uint8_t * h = bh + (i / 8) * 72 + (i % 8) * 9;
                    uint8_t * l = bl + (i / 8) * 72 + (i % 8) * 9;
                    for (int kt = 0; kt < 16; kt += 2) {
                        const int k8 = kc * 16 + kt;
                        if (8 * k8 + 16 <= K) {
                            float rest[16] = {};
                            encode2(h + kt * 144, h + (kt + 1) * 144, a[i] + 8 * k8, lo ? rest : nullptr);
                            if (lo) encode2(l + kt * 144, l + (kt + 1) * 144, rest, nullptr);
                        } else {
                            encode_tail(h + kt * 144, lo ? l + kt * 144 : nullptr, a[i], k8, K);
                            encode_tail(h + (kt + 1) * 144, lo ? l + (kt + 1) * 144 : nullptr, a[i], k8 + 1, K);
                        }
                    }
                }
                std::memcpy(hi + ((size_t) rb * (size_t) KC + (size_t) kc) * kBlock, bh, kBlock);
                if (lo) std::memcpy(lo + ((size_t) rb * (size_t) KC + (size_t) kc) * kBlock, bl, kBlock);
            }
        });
    }

    void unpack_y_rows(const GroupChunk & chunk, const LinearOut * outs, int m0, int r_cnt, size_t ye) const {
        const uint16_t * y_base = y_.data();
        const int n_pad = chunk.n_pad;
        const int N = chunk.N;
        const bool split_a = chunk.split_a;
        const bool split_w = chunk.split_w;
        const __m512 inv_lo = _mm512_set1_ps(1.0f / kLoScale);

        parallel_for((int64_t) r_cnt, [&](int64_t r64) {
            const int r = (int) r64;
            const uint16_t * yh = y_base + (size_t) r * (size_t) n_pad;
            const uint16_t * yl = yh + ye;
            for (const SubOut & sub : chunk.subs) {
                const LinearOut & o = outs[sub.out_idx];
                float * dst = o.y + (size_t) (m0 + r) * (size_t) sub.out_dim;
                const float * bias = o.bias;
                const int col0 = sub.col_off;
                int c = 0;
                for (; c + 16 <= sub.out_dim; c += 16) {
                    const int n = col0 + c;
                    __m512 v = load_bf16_16(yh + n);
                    if (split_a || split_w) {
                        __m512 rest = _mm512_setzero_ps();
                        if (split_w) rest = load_bf16_16(yh + N + n);
                        if (split_a) rest = _mm512_add_ps(rest, load_bf16_16(yl + n));
                        v = round_bf16_16(_mm512_fmadd_ps(rest, inv_lo, v));
                    }
                    if (bias) v = _mm512_add_ps(v, _mm512_loadu_ps(bias + c));
                    _mm512_storeu_ps(dst + c, v);
                }
                for (; c < sub.out_dim; c++) {
                    const int n = col0 + c;
                    float v = bf16_to_f32_val(yh[n]);
                    if (split_a || split_w) {
                        float rest = 0.0f;
                        if (split_w) rest += bf16_to_f32_val(yh[N + n]);
                        if (split_a) rest += bf16_to_f32_val(yl[n]);
                        v = bf16_to_f32_val(f32_to_bf16_rne(v + rest / kLoScale));
                    }
                    if (bias) v += bias[c];
                    dst[c] = v;
                }
            }
        });
    }

    // Declaration order controls destruction order (device_ destroyed last).
    std::once_flag init_once_;
    bool ready_ = false;
    std::string init_err_;
    bool exact_a_ = false;
    bool exact_w_ = false;
    int min_rows_ = 16;
    bool prof_ = false;

    std::unique_ptr<xrt::device> device_;
    std::unique_ptr<npu_xclbin_manager> xclbin_mgr_;
    npu_app_manager * app_mgr_ = nullptr;
    std::unique_ptr<npu_app> io_app_;
    std::map<ShapeKey, std::unique_ptr<npu_app>> apps_;
    buffer<uint8_t> x_;
    buffer<uint16_t> y_;

    std::mutex cache_mu_;
    std::map<std::vector<uint64_t>, std::shared_ptr<GroupEntry>> groups_;
    std::mutex exec_mu_;

#ifdef _WIN32
    HANDLE array_mutex_ = nullptr;
#endif
};

NpuWeightMeta::~NpuWeightMeta() {
    if (g_engine_alive.load(std::memory_order_acquire) && id != 0) {
        NpuEngine::instance().erase_weight_id(id);
    }
}

void npu_pack(const Source & w, Format format, Packed & p) {
    avx512_kernels().pack(w, format, p);
    p.extra.reset();
    // Only DiT GEMMs qualify: k==1, in>=1024, out>=1024, out%16==0.
    // Use::Once layers (ModernBERT, Duration, Speaker, FastDecoder) and codec convs stay purely CPU.
    if (w.k != 1 || w.in < 1024 || w.out < 1024 || (w.out % 16) != 0) return;

    auto meta = std::make_shared<NpuWeightMeta>();
    meta->id = g_next_weight_id.fetch_add(1, std::memory_order_relaxed);
    meta->in = (int) w.in;
    meta->out = (int) w.out;
    meta->bf16.resize((size_t) w.out * (size_t) w.in);

    parallel_for(w.out, [&](int64_t r) {
        uint16_t * dst = meta->bf16.data() + (size_t) r * (size_t) w.in;
        if (w.type == DType::F32) {
            const float * src = static_cast<const float *>(w.data) + (size_t) r * (size_t) w.in;
            for (int64_t c = 0; c < w.in; c++) dst[c] = f32_to_bf16_rne(src[c]);
        } else if (w.type == DType::F16) {
            const uint16_t * src = static_cast<const uint16_t *>(w.data) + (size_t) r * (size_t) w.in;
            for (int64_t c = 0; c < w.in; c++) dst[c] = f32_to_bf16_rne(f16_to_f32(src[c]));
        } else {
            const int64_t nb = w.in / kQ8Block;
            const Q8Block * src = static_cast<const Q8Block *>(w.data) + (size_t) r * (size_t) nb;
            for (int64_t b = 0; b < nb; b++) {
                const float d = f16_to_f32(src[b].d);
                for (int j = 0; j < kQ8Block; j++) {
                    dst[b * kQ8Block + j] = f32_to_bf16_rne(d * (float) src[b].q[j]);
                }
            }
        }
    });
    p.extra = std::move(meta);
}

void npu_prepare_group(const Packed * const * ws, int n) {
    if (n <= 0) return;
    NpuEngine::instance().get_or_build_group(ws, n, /*release_staging=*/true);
}

void npu_conv1d(const float * x, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y) {
    if (w.k == 1 && w.extra) {
        const LinearOut out{&w, bias, y};
        if (NpuEngine::instance().run_group(x, t, &out, 1, nullptr)) return;
    }
    avx512_kernels().conv1d(x, t, w, bias, dilation, y);
}

void npu_linear_group(const float * x, int64_t t, const LinearOut * outs, int n, const RmsModulate * mod, float * work) {
    if (n > 0 && outs[0].w && outs[0].w->extra) {
        if (NpuEngine::instance().run_group(x, t, outs, n, mod)) return;
    }
    avx512_kernels().linear_group(x, t, outs, n, mod, work);
}

}  // namespace

void npu_set_xclbin(const std::string & path) { g_xclbin_override = path; }
uint64_t npu_completed_gemms() { return g_completed_gemms; }

Fit npu_fit(const Precisions & p, std::string & note) {
    if (env_truthy("IRODORI_NO_NPU")) {
        note = "disabled by IRODORI_NO_NPU";
        return Fit::LacksSet;
    }
    // Check AVX-512 base + fallback ISA via the existing avx512 KernelSet.
    std::string cpu_note;
    for (const KernelSet & s : kernel_sets()) {
        if (std::string(s.name) == "avx512") {
            const Fit f = s.fit(p, cpu_note);
            if (f != Fit::Runs) {
                note = cpu_note;
                return f;
            }
            break;
        }
    }
    std::string err;
    if (!NpuEngine::instance().ensure_ready(err)) {
        note = "XDNA2 NPU unavailable (" + err + ")";
        return Fit::LacksSet;
    }
    note = "XDNA2 NPU audio_gemm (BFP16 DiT) + " + cpu_note;
    if (NpuEngine::instance().exact_a() || NpuEngine::instance().exact_w()) {
        note += " [exact";
        if (NpuEngine::instance().exact_a()) note += "_a";
        if (NpuEngine::instance().exact_w()) note += "_w";
        note += "]";
    }
    return Fit::Runs;
}

const Kernels & npu_kernels() {
    static const Kernels k = [] {
        Kernels base = avx512_kernels();
        base.name = "npu";
        base.pack = npu_pack;
        base.conv1d = npu_conv1d;
        base.linear_group = npu_linear_group;
        base.prepare_group = npu_prepare_group;
        return base;
    }();
    return k;
}

}  // namespace irodori
