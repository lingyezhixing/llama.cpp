#pragma once

#include <cstdint>

// Pure shape policy for the SM70 GQA-packed attention route. No CUDA headers
// here, so tests/test-fattn-route.cpp can exercise it on any build.

struct fattn_sm70_gqa_route {
    int      cc;              // device compute capability, V100 is 700
    int      dkq;             // K->ne[0]
    int      dv;              // V->ne[0]
    int64_t  n_q;             // Q->ne[1]
    int64_t  n_kv;            // K->ne[1]
    int      n_seq;           // Q->ne[3], single sequence only
    int      gqa_ratio;       // Q->ne[2] / K->ne[2]
    bool     has_mask;
    int64_t  mask_n_kv;       // mask->ne[0]
    int64_t  mask_n_q;        // mask->ne[1]
    int64_t  mask_n_head;     // mask->ne[2]
    int64_t  mask_n_batch;    // mask->ne[3]
    bool     has_sinks;
    bool     has_kv_rows;
    bool     has_alibi;       // max_bias != 0
    float    logit_softcap;
    bool     q_f32;           // Q is F32 with nb[0] == sizeof(float)
    bool     k_f16_ok;        // K is F16, or convertible through the to_fp16 path
    bool     v_f16_ok;        // V is F16 or convertible through the to_fp16 path
    int      k_col_stride;    // in elements, must be 1
    int      v_col_stride;    // in elements, must be 1
    int      k_row_stride;    // in elements
    int      v_row_stride;    // in elements
    int64_t  min_kv;          // minimum KV length for this route
};

inline bool fattn_sm70_gqa_accepts(const fattn_sm70_gqa_route & r) {
    return r.cc == 700 &&
           r.dkq == 256 &&
           r.dv == 256 &&
           r.n_q >= 256 &&
           r.n_kv >= 1 &&
           r.n_kv >= r.min_kv &&
           r.n_seq == 1 &&
           r.gqa_ratio == 6 &&
           r.has_mask &&
           r.mask_n_kv >= r.n_kv &&
           r.mask_n_q >= r.n_q &&
           r.mask_n_head == 1 &&
           r.mask_n_batch == 1 &&
           !r.has_sinks &&
           !r.has_kv_rows &&
           !r.has_alibi &&
           r.logit_softcap == 0.0f &&
           r.q_f32 &&
           r.k_f16_ok &&
           r.v_f16_ok &&
           r.k_col_stride == 1 && r.v_col_stride == 1 &&
           r.k_row_stride >= 256 && r.k_row_stride % 8 == 0 &&
           r.v_row_stride >= 256 && r.v_row_stride % 8 == 0;
}
