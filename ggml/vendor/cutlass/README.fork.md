# Vendored CUTLASS for the SM70 GQA attention kernel

Origin: `NVIDIA/cutlass` commit `62750a2b75c802660e4894434dc55e839f322277`,
taken from the flash-attention-v100 submodule used by 1CatAI:

- https://github.com/zhinianqin/flash-attention-v100 at `c2eda5e6115b98c3ba4bfd181570668742eece22`
- submodule `csrc/cutlass` at the commit above

Vendored:

- `include/` (`cutlass/` and `cute/`)
- `examples/35_gemm_softmax/`

Not vendored: tests, tools, docs, the rest of `examples/`, CMake files.

License: BSD-3-Clause, see `LICENSE.txt`.

## Local modifications

1. `examples/35_gemm_softmax/gemm_with_softmax.h`: removed the standalone
   `SoftmaxApplyKernel` launch in `GemmSoftmax::run`, as in 1CatAI's
   `cmake/patches/sm70_flash_attn_d256_gqa_arch.patch`. The GQA kernel consumes
   the logits in the PV mainloop; materializing a second global probability
   matrix costs about 20% (measured: 47.5 vs 59.3 TF/s at Q=8000, 39.3 vs
   47.1 TF/s at Q=1024/KV=184K).

2. `gemm_with_softmax.h` also gained a `HasMask_` template parameter that
   selects a mask-aware epilogue visitor variant. The mask code costs ~36% of
   the QK even when the pointer is null, so the port instantiates both variants
   and uses the unmasked one for fully visible prefix blocks.

3. `GemmSoftmax::run` caches `cudaFuncSetAttribute` in a function-local static
   instead of calling it on every launch.

4. `include/cutlass/gemm/kernel/gemm.h`: forwards a stateful `TransformA`
   payload through `Params` so the PV transform can carry its row-stat
   pointers without `__device__` globals.

5. The mask-aware visitor itself lives in
   `ggml/src/ggml-cuda/sm70-gqa/fattn-sm70-gqa-visitor.h` (a copy of CUTLASS
   `epilogue_visitor_with_softmax.h` with the mask add and the ragged-N clamp),
   so the rest of this tree stays close to upstream.
