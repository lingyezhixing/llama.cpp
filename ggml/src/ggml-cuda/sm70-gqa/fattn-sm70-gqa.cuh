#pragma once

#include "common.cuh"
#include "fattn-sm70-gqa-route.h"

// Opt-in switch for the SM70 GQA-packed attention route.
bool fattn_sm70_gqa_enabled();

// Default number of concurrent KV-head lanes (1..4).
int fattn_sm70_gqa_heads();

// True when the op can run on this kernel. Every rejection must live here
// so dispatch, allocation and launch agree.
bool fattn_sm70_gqa_supported(const ggml_tensor * dst, int cc);

void fattn_sm70_gqa_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
