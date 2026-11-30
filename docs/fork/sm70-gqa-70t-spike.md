# SM70 GQA 70T Phase 0 spike

状态: 2026-11-29, 未提交. 目的: 在移植前确认 1CatAI 的 GQA-packed 配方在 Q=1024、KV=184K 下还剩多少, 以及 4 个 KV head 的并发空间.

## 结论

**GO, 但移植目标改为 CUTLASS screen, 不是 79T 配方.**

- 单 KV head、Q=1024/KV=183296: screen 51.9 TF/s (block 32768); 79T 配方 49.3 TF/s. Q=1024 时两者一样快, screen 还简单 5 倍.
- 2 个 KV head 并发时吞吐接近 2x (~100 TF/s), 4 个并发 ~2.4-2.6x. 单 head 只用到约 40% 的 GPU.
- 当前 FATTN 在同 shape 约 30-35 TF/s, 所以目标是把 attention 提到 2-3x.

## 参考

- 1Cat-vLLM `refs/pull/666/head` = `c3fcf449d6cc545ebc5f028338773a0c173ebddc`.
- 移植目标: `csrc/flash_attn/src/flash_fwd_d256_gqa_arch_sm70.cu`, 来自 `cmake/patches/sm70_flash_attn_d256_gqa_arch.patch` (1359 行). 这是 GQA-packed 架构本身: QK GEMM 写 FP16 logits + row stats, PV 在 A-operand transform 里做 exp/归一化, 每块一个 FP16 partial, F32 online state 折叠.
- 对照: `csrc/attention/sm70_79t/prefill.cu` (6877 行, cuBLAS QK + FP32 PV + sampled max + batched tail). 它是 1CatAI 的生产路径, 但在我们的 Q=1024 下没有更快, 不移植.
- CUTLASS: `zhinianqin/flash-attention-v100@c2eda5e6115b98c3ba4bfd181570668742eece22`, submodule `csrc/cutlass@62750a2b75c802660e4894434dc55e839f322277`.
- `gemm_with_softmax.h` 必须用 1CatAI patch 过的版本: 删掉独立的 `SoftmaxApplyKernel` launch. 不删的话 screen 在他们 shape 从 59.3T 掉到 47.5T.

## 构建 (Windows / MSVC 14.44 / CUDA 12.9)

- `screen.cu` = 从 patch 提取的 `flash_fwd_d256_gqa_arch_sm70.cu`, 只做两处形状参数化: `kRows/kPrefix/kTail` 改成 `argv[3..5]`; `#include <dlfcn.h>` 只在 `PREFIX_FULL_ENDPOINT` 下包含.
- 编译定义 (来自 1CatAI CMake): `PREFIX_QK_FULL_STATS PREFIX_QK_SKIP_APPLY QK_TB_M=128 QK_TB_N=512 QK_WARP_M=64 QK_WARP_N=128 PV_TB_M=64 PV_TB_N=256 PV_WARP_M=32 PV_WARP_N=64`.
- 必需 `-Xcompiler=/Zc:__cplusplus`: MSVC 默认 `__cplusplus=199711L`, CUTLASS 的 `cutlass::platform::is_unsigned_v` 依赖 201703L.
- 必需把 `fa/csrc/cutlass` 本身加入 include path: 源码写的是 `#include "include/cutlass/..."`.
- 不需要 `sm70_79t/include/.../mma_pipelined.h` (那是 79T 专用).

## 结果 (V100-SXM2-32GB, 300W cap, CUDA_VISIBLE_DEVICES=1)

TF/s 按 prefix 有用 FLOPs 计算: `4 * rows * prefix * 256 / ms`. 每个 run 3-5 次迭代; 单 run 内迭代时间稳定在 +-1%.

### 1CatAI shape (rows=48000, Q=8000, prefix=120000)

| kernel | block | ms | TF/s |
|---|---:|---:|---:|
| screen | 8192 | 99.45 | 59.3 |
| 79T | 24576 | 92.80 | 63.6 |

screen 的 59.3T 与公开的 60.8T 一致, 说明 harness 复现正确.

### 我们的 shape (rows=6144, Q=1024, prefix=183296)

| kernel | block | ms | TF/s |
|---|---:|---:|---:|
| screen | 8192 | 24.46 | 47.1 |
| screen | 24576 | 22.90 | 50.3 |
| screen | 32768 | 22.22 | 51.9 |
| 79T | 24576 | 23.53 | 49.0 |
| 79T | 32768 | 23.36 | 49.3 |

Q=1024 时 screen 比 79T 快约 5%, 因为 79T 的额外机制 (cuBLAS QK, 转置 score workspace, sampled max, V centering) 在这个 M 下没有收益.

### Q 扫描 (screen, 固定 KV=128000, block=24576)

| Q | rows | prefix | ms | TF/s |
|---:|---:|---:|---:|---:|
| 8000 | 48000 | 120000 | 92.80 (79T) | 63.6 |
| 4096 | 24576 | 126000 | 53.67 (79T) | 59.1 |
| 2048 | 12288 | 127000 | 31.70 (79T) | 50.4 |
| 1024 | 6144 | 126976 | 16.36 (79T) | 48.8 |

Q=1024 相对 Q=8000 单 head 掉约 23%.

### KV head 并发 (同 shape, 多进程)

| kernel | 并发 head | block | 每 head 相对单跑 | 聚合吞吐 |
|---|---:|---:|---:|---:|
| screen | 2 | 8192 | ~1.0x | ~2.0x |
| 79T | 2 | 24576 | ~0.97x | ~2.0x |
| 79T | 4 | 24576 | 1.56x | ~2.56x |
| 79T | 4 | 8192 | 1.68x | ~2.38x |

2 个 head 时每个几乎不减速; 4 个 head 时每个减速 ~1.6x, 聚合仍 2.4-2.6x. 单 head 的 PV 只有 48 个 CTA (PV_TB_M=128; screen 是 96 个 CTA at PV_TB_M=64), 80 SM 用不满.

## Workspace 估算 (screen, rows=6144)

- score workspace: `rows * block * 2`. block 8192 -> 100 MB, 24576 -> 302 MB, 32768 -> 403 MB.
- partial: `rows * 256 * 2` = 3 MB; F32 accumulator 6 MB; stats 每 tile 一块, 很小.
- 4 head 并发 + block 32768 需要 ~1.6 GB, 超过生产可用的 ~0.8 GB.
- 2 head 并发 + block 32768 需要 ~0.8 GB; 2 head + 24576 ~0.6 GB; 4 head + 8192 ~0.4 GB.

## 决策

- 移植 screen (`flash_fwd_d256_gqa_arch_sm70.cu`), 不移植 79T (`prefill.cu`).
- Port 支持 **2-4 个 KV head 并发** (2-4 stream). 实测 2 lane 是默认; 4 lane 在 184K 只再多 ~1.6%, 不值多出的 200 MB scores.
- Workspace 约束下优先 2 head + block 24576-32768, 或 4 head + block 8192; 由移植后的实测决定.
- screen 的精度 profile 是 F16 scores + F16 PV accum + F32 state. 移植后实测: F32-partial 变体 (b32) 在 8K+128 token 上与 FATTN 逐字节一致, 但慢 1.2%-4.3%, 而 F16 partial 已不低于 1CatAI 生产, 故选 F16 partial. 详见 plan Task 5.
- 数值/质量检查留到移植后的 `test-backend-ops` + PPL; 本 spike 只测速度.

## 端口结果 (2026-11-29)

移植落地后同一台 V100 上测得 (`llama-bench`, `-b 4096 -ub 1024`, replay on):

| point | FATTN | 端口 | 变化 |
|---|---:|---:|---:|
| pp1024 @ d16K | 920.13 | 912.41 | -0.8% |
| pp1024 @ d32K | 757.44 | 777.57 | +2.7% |
| pp1024 @ d64K | 572.57 | 667.64 | +16.6% |
| pp1024 @ d184K | 299.32 | 388.43 | +29.8% |

184K 下 attention 算子从 ~31T 提到 ~45T。同一会话的并发对比:

| point | 1 lane | 2 lanes | 4 lanes |
|---|---:|---:|---:|
| pp1024 @ d64K | 666.3 | 683.4 | 696.2 |
| pp1024 @ d184K | 373.6 | 430.4 | 437.1 |

单 lane 的 184K 在另一次会话是 388.4, 会话间约 +-4%.

和 spike 的参考对比:

- 同一个 screen harness 在 Q=1024/KV=184K、block 8192 是 47.5T; 端口 45T, 已经到 95%.
- screen 在 block 32768 是 51.9T, 端口还有 block size 这一档 (~8%).
- 70T 是 Q=8192 的数字; 我们在 Q=1024 下的单 head 上限约 52T, 剩下的差距要靠 2-4 个 KV head 并发 (spike 实测 2 head 2.0x).

当前默认 2 lane (`LLAMA_SM70_GQA_HEADS=1|2|4`), row stats 已从 `__device__`
全局改成 kernel 参数, CUDA graph 捕获时自动退回 1 lane. 进程内 2 lane 的
端到端收益是 +2.6% @64K / +15.2% @184K, 低于 spike 里多进程 2.0x 的算子
收益: 两条 lane 基本同相位, 真正重叠的主要是 PV 尾巴; 4 lane 只再多 1-2%.

移植中真正卡住的两处:

1. QK visitor 里的 mask 代码即使不执行也让 QK 慢 36%. 编译期拆成 masked/unmasked 两个 visitor 解决.
2. ragged N (kv=17/113) 的最后一个 8 元素 access 会读到 mask 行外并污染 max/sum; 需要逐元素 clamp, 最后一列 block 还要按 32 列 pad (CUTLASS K residue 的非对齐读).
