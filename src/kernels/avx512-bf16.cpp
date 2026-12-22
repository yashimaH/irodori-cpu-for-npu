#include <cstring>
#include "avx512-attention-bf16.h"
#include "avx512-bf16.h"

namespace irodori::avx512 {

struct Native {
    static __m256i narrow(__m512 x) {
        __m256bh bh = _mm512_cvtneps_pbh(x);
        __m256i r;
        std::memcpy(&r, &bh, sizeof(r));
        return r;
    }
    static __m512i pair(__m512 hi, __m512 lo) {
        __m512bh bh = _mm512_cvtne2ps_pbh(hi, lo);
        __m512i r;
        std::memcpy(&r, &bh, sizeof(r));
        return r;
    }
    static __m512 add(__m512 acc, __m512i a, __m512i b) {
        __m512bh ab, bb;
        std::memcpy(&ab, &a, sizeof(ab));
        std::memcpy(&bb, &b, sizeof(bb));
        return _mm512_dpbf16_ps(acc, ab, bb);
    }
};

void run_bf16(const Product & p, int64_t r_begin, int64_t r_end, int64_t t_begin, int64_t t_end, const void * zeros,
              const float * zero_scale) {
    bf16_rows<Native>(p, r_begin, r_end, t_begin, t_end, zeros, zero_scale);
}

void native_attention(const float * q, int64_t n_q, const KvSegment * segs, int n_segs, int64_t heads, int64_t head_dim,
                      float scale, float * y) {
    attention_bf16<Native>(q, n_q, segs, n_segs, heads, head_dim, scale, y);
}

}  // namespace irodori::avx512
