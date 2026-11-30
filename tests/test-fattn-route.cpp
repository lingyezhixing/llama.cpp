#include "fattn-sm70-gqa-route.h"

#include <cstdio>
#include <cstdlib>

static int g_failures = 0;

static void expect(const char * name, fattn_sm70_gqa_route r, bool want) {
    const bool got = fattn_sm70_gqa_accepts(r);
    if (got != want) {
        std::fprintf(stderr, "route policy: %s: got %d want %d\n", name, int(got), int(want));
        ++g_failures;
    }
}

int main() {
    const fattn_sm70_gqa_route base = {
        /*cc*/ 700,
        /*dkq*/ 256,
        /*dv*/ 256,
        /*n_q*/ 1024,
        /*n_kv*/ 184320,
        /*n_seq*/ 1,
        /*gqa_ratio*/ 6,
        /*has_mask*/ true,
        /*mask_n_kv*/ 184320,
        /*mask_n_q*/ 1024,
        /*mask_n_head*/ 1,
        /*mask_n_batch*/ 1,
        /*has_sinks*/ false,
        /*has_kv_rows*/ false,
        /*has_alibi*/ false,
        /*logit_softcap*/ 0.0f,
        /*q_f32*/ true,
        /*k_f16_ok*/ true,
        /*v_f16_ok*/ true,
        /*k_col_stride*/ 1,
        /*v_col_stride*/ 1,
        /*k_row_stride*/ 256,
        /*v_row_stride*/ 256,
        /*min_kv*/ 1,
    };

    expect("accept", base, true);

    {
        auto r = base; r.cc = 750;                  expect("cc", r, false);
    }
    {
        auto r = base; r.dkq = 128;                 expect("dkq", r, false);
    }
    {
        auto r = base; r.dv = 128;                  expect("dv", r, false);
    }
    {
        auto r = base; r.n_q = 1;                   expect("n_q decode", r, false);
    }
    {
        auto r = base; r.n_q = 128;                 expect("n_q floor", r, false);
    }
    {
        auto r = base; r.n_seq = 2;                 expect("n_seq", r, false);
    }
    {
        auto r = base; r.gqa_ratio = 4;             expect("gqa", r, false);
    }
    {
        auto r = base; r.has_mask = false;          expect("no mask", r, false);
    }
    {
        auto r = base; r.mask_n_kv = r.n_kv - 1;    expect("mask kv short", r, false);
    }
    {
        auto r = base; r.mask_n_q = r.n_q - 1;      expect("mask q short", r, false);
    }
    {
        auto r = base; r.mask_n_head = 2;           expect("mask heads", r, false);
    }
    {
        auto r = base; r.mask_n_batch = 2;          expect("mask batch", r, false);
    }
    {
        auto r = base; r.has_sinks = true;          expect("sinks", r, false);
    }
    {
        auto r = base; r.has_kv_rows = true;        expect("kv rows", r, false);
    }
    {
        auto r = base; r.has_alibi = true;          expect("alibi", r, false);
    }
    {
        auto r = base; r.logit_softcap = 10.0f;     expect("softcap", r, false);
    }
    {
        auto r = base; r.q_f32 = false;             expect("q f32", r, false);
    }
    {
        auto r = base; r.k_f16_ok = false;          expect("k f16 ok", r, false);
    }
    {
        auto r = base; r.v_f16_ok = false;          expect("v f16", r, false);
    }
    {
        auto r = base; r.k_col_stride = 2;          expect("k col stride", r, false);
    }
    {
        auto r = base; r.v_col_stride = 2;          expect("v col stride", r, false);
    }
    {
        auto r = base; r.k_row_stride = 255;        expect("k row stride", r, false);
    }
    {
        auto r = base; r.v_row_stride = 255;        expect("v row stride", r, false);
    }
    {
        auto r = base; r.min_kv = 16384; r.n_kv = 16384; expect("min kv accept", r, true);
    }
    {
        auto r = base; r.min_kv = 16384; r.n_kv = 16383; expect("min kv reject", r, false);
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "route policy: %d case(s) failed\n", g_failures);
        return 1;
    }
    std::printf("route policy: 26 cases ok\n");
    return 0;
}
