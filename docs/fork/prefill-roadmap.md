# V100 27B Prefill 路线图

状态: draft, 2026-11-29. 本文只记录方向、顺序、证据和验收门, 不代表已开始实现.

目标机器: Tesla V100-SXM2-32GB (sm70), Windows 11, CUDA 12.9.
目标模型: `E:\models\LLM\GGUF\Qwen3.8-27B\Qwen3.8-27B-UD-Q6_K.gguf` (qwen35 hybrid, 27B dense, D256, GQA 24/4, 16 full-attention layers + 49 GDN layers).
模型选择: `Qwen3.8-27B-OpenCode-UD-Q6_K.gguf` 与本模型的张量精度结构完全一致, 但前者经过后训练. 本文的 PPL `4.3572 +- 0.013` 质量门是对着 `Qwen3.8-27B-UD-Q6_K.gguf` 记录的, 所以开发/验收继续用非 OpenCode 版本, 保持基线连续. 生产若使用 OpenCode 版本, 最后单独做一次等价性/质量 smoke.
生产配置: `-c 184320 -b 4096 -ub 1024 -fa on -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 3 --kv-tree`, `GGML_CUDA_GDN_REPLAY=1`.
生产显存: 约 31.2 GB / 32 GB, 长期稳定. `ub` 已无提升空间.

---

## 1. 结论

在 `ub=1024` 和 31.2 GB 显存已经锁死的前提下, 唯一还能带来 20% 以上端到端提升的方向是**长上下文 attention 内核**, 不是 GEMM、融合或反量化小项.

优先级:

1. **1CatAI GQA-packed 70T attention**: 目标 184K 端到端 +25% 到 +35%.
2. **FA3/FA4 ping-pong**: 在 WS1 内核上继续重叠 MMA 与 softmax, 目标再 +8% 到 +12%.
3. **kBlockN=64 / 8 累加链**: 理论上 kernel 1.5x 到 1.8x, 但布局风险高, 放在 WS1 之后.
4. **GDN chunked prefill (TileLang)**: 独立小项, 目标 +3% 到 +4%; 但必须解决 ReplaySSM 兼容.
5. **CUTLASS GEMM 128x256**: 目标 +2% 到 +5%, 低风险小项.
6. **跨 ubatch 反量化复用**: 目标 +5% 到 +10%, 但要改图执行/调度, 最后做.

WS1 是主项目. WS2/WS3 是 WS1 内核的后续优化. WS4 可并行. WS5/WS6 是 attention 之后的二线选项.

---

## 2. 基线: 50% MFU 花在哪

### 2.1 数字口径

- 1100 tok/s x 54 GFLOP/token = 59.4 TFLOPS.
- V100 FP16 峰值 125 TFLOPS.
- 59.4 / 125 = 47.5%, 即常说的 "约 50% MFU".
- `nvidia-smi` 的 99%-100% 是 "至少有一个 warp 在跑", 不是 tensor core 有效利用率. 两个数字不矛盾.

### 2.2 归档实测的 kernel 占比 (ub512)

| 场景 | GEMM | attention | 反量化 | GDN | 其他 |
|---|---:|---:|---:|---:|---:|
| pp4096 d0 | 58.8% | 3.3% | 18.9% | 7.5% | 11.4% |
| pp32768 | 49.7% | 18.5% | 15.9% | 6.4% | 9.5% |
| pp4096 @depth32K | 41.4% | 32.0% | 13.4% | 5.3% | 7.9% |

来源: `docs/fork/benchmarks.md`, `docs/fork/archive/v100-collab/RESULTS.md` T10.

### 2.3 放到生产配置 (ub1024, 184K)

- 反量化占比随 ub 近似反比下降: ub512 约 19%, ub1024 约 9%-10%, ub2048 约 5%. 但 ub 已经锁死, 不再作为路线图项.
- attention 占比随深度上升: 8K 约 10%, 32K 约 20%, 100K 约 45%-50%, 184K 约 50%-60%.
- GEMM 约 77-91 TF/s (62%-73% 峰值), 已接近 cuBLAS 在这组形状的墙.
- GDN 稳定 6%-7.5%.
- 当前 FATTN (stream-K + PB=2) 在 depth32K 约 29.5 -> 34.5 TF/s, 184K 约 30-35 TF/s, 需 nsys 最终确认.

结论: 184K 下 attention 是最大单项, 且只有它还有 2x 级空间.

### 2.4 关于 98%

- DeepGEMM-Ascend 的 99.8% 是单个 dense GEMM: M=4096, N=7168, K=16384, BF16, 431/432 TF; FP4 是 1701/1730 = 98.3%.
- FlashMLA 的 93% 是 attention 算子.
- DeepSeek V3/R1 在昇腾上 16K token 拼 batch 的端到端 prefill 是 1622 tok/s/card, 远不到 98%.
- 所以不要把 98% 当作 27B 单卡端到端 prefill 的目标.

---

## 3. 路线图总表

| # | 工作流 | 预期端到端收益 | 工作量 | 风险 | 依赖 | 顺序 |
|---|---|---:|---|---|---|---|
| WS1 | 1CatAI GQA-packed 70T attention | +25% 到 +35% @184K; +10% 到 +15% @32K | 1-2 周 | 高: CUTLASS/布局/Windows | 无 | 1 |
| WS2 | FA3/FA4 ping-pong | +8% 到 +12% @184K (在 WS1 之上) | 3-7 天 | 高: 调度重写 | WS1 | 2 |
| WS3 | kBlockN=64 / 8 累加链 | kernel 1.5x 到 1.8x, e2e 待测 | 1-2 周 | 很高: 布局重推 | WS1 | 3 |
| WS4 | GDN chunked prefill (TileLang) | +3% 到 +4% | 3-5 天 | 中: 数值/ReplaySSM | 无 | 4 (可并行) |
| WS5 | CUTLASS GEMM 128x256 | +2% 到 +5% | 3-5 天 | 低: bitwise 可验证 | 无 | 5 |
| WS6 | 跨 ubatch 反量化复用 | +5% 到 +10% | 1-2 周 | 高: 改图调度 | 无 | 6 |

排序理由:

- WS1 是唯一有公开实测、能在 184K 给出 20% 以上收益的单点.
- WS2/WS3 都改同一个 attention kernel, 不应与 WS1 并行.
- WS4 与 attention 无关, 可以在 WS1 的 spike 之后并行.
- WS5/WS6 收益小或改动大, 放在后面.

---

## 4. WS1: 1CatAI GQA-packed 70T

### 4.1 为什么是它

我们的形状:

- Qwen3.8-27B, D=256.
- 24 个 q head, 4 个 kv head, GQA = 6:1.
- 16 层 full attention.
- 184K 上下文时 attention 约占 prefill 的 50%-60%.

当前 FATTN 的瓶颈:

- 每个 q head 单独做 QK/PV, K/V 被重复读取.
- Per-warp 独立 accumulator 链只有 4 条, 实测只有 38.7% 峰值.
- `sm70-attn` 的消融: 4 链 = 38.7%, 8 链 = 97% (microbenchmark), 133 ms MMA + 225 ms glue, 完全不重叠, ceiling 225 ms (1.59x, 76.9 TF/s).

1CatAI 的 GQA 架构:

- 把 6 个共享同一 KV head 的 q head 打包到 GEMM 的 M 维.
- ub1024 时 M = 6 x 1024 = 6144, QK/PV 都变成宽 GEMM.
- QK: M=6144, N=KV block, K=256.
- PV: M=6144, N=256, K=KV block.
- 每个 KV block 只保留一个可复用 block partial, 用 online accumulator 折叠.
- 当前 Q block 的 causal triangle 用精确 dense tail 单独算, 再与 prefix 状态合并.
- K/V 只读一遍, 6 个 q head 共享; accumulator 链从 4 条提升到 8 条以上.

### 4.2 公开代差

| 方案 | attention TF/s | 状态 | 关键设计 |
|---|---:|---|---|
| 1CatAI v1.3.0 D256 Split-D / N32 | 46.6-47.1 | 旧 | 2-warp split-D, N32; `sm70-attn` 实测 48.4 |
| 1CatAI 1.5.0 GQA-packed | 60.8 | 1.5.0 默认长 prefill | 6 个 GQA 头打包; KV40K-128K operator +30%-36% |
| 1CatAI PR #666 FP32 QK/PV | 69.982-71.111 | draft/质量门未闭环 | TP1/2/4 本地头布局; Hkv4 = 69.982T |
| 1CatAI r5 FP16 QK / FP32 PV | 75.296-76.625 | 历史更快路径 | QK 降到 FP16 |
| 1CatAI PR #315 79T | 78.85-79.41 | 质量失败 | half2 多项式 exp; 256K 32 个 token ID 全零 |

关键细节:

- `Hkv4` 就是单卡 TP1 的本地形状, 即 24 q head / 4 kv head, 与我们的单卡完全一致.
- 70T 是 **FP32 QK/PV 累加** 的 PR #666 路线; 它是 draft, 不是 1.5.0 的生产默认.
- 1CatAI 1.5.0 的 262K 冷 prefill: TTFT 132.334 s vs 174.343 s, input 1980.8 vs 1503.5 tok/s (+31.7%). 这是 TP4 + 多项改动的整机结果, 不是单卡保证.
- 1CatAI 1.5.3 的 27B 稠密模型, 4xV100 每卡 32K prefill 约 1010 tok/s, 64K 约 892 tok/s. 公开 V100 栈在长上下文也是 900-1000 t/s/card 量级.

### 4.3 预期收益 (我们的配置)

假设当前 attention 30-35 TF/s, 目标 70 TF/s, 约 2.0-2.3x:

| 上下文 | attention 占比 | 端到端加速 |
|---|---:|---:|
| 8K | 约 10% | +5% 到 +8% |
| 32K | 约 20% | +10% 到 +15% |
| 100K | 约 45% | +22% 到 +28% |
| 184K | 约 50%-60% | +25% 到 +35% |

注意: 70T 是 1CatAI 在 Q=8192 下的 operator 数字. 我们的 Q=1024 会打折扣; GQA packing 把 M 拉到 6144, 理论上能补回来, 但必须用 spike 验证.

### 4.4 精度策略: 测, 不要预设

不做"当前 profile 一定最高精度"的假设. 当前 FATTN 本身也可能是某个更高精度版本的削减版; 目标是在**保持高精度的同时尽可能加速**, 具体用测量决定.

Port 时准备三个候选 profile:

| profile | 说明 |
|---|---|
| **A: 当前 profile** | 保持当前 FATTN 的数值路径; 安全基线 |
| **B: 70T profile** | 1CatAI 70T 的输入/中间/输出精度; 速度候选 |
| **B-F32-partial** | 70T 调度, 但 block partial 用 F32; 精度/速度折中 |

策略:

- Phase 0 spike 同时测 A、B、B-F32-partial 的速度和 workspace.
- 谁快不是唯一标准; 先保证高精度, 再用质量门筛选.
- 如果 A 和 B-F32-partial 的速度接近, 优先 B-F32-partial 或 A.
- B 只有在明显更快且质量门通过时才晋升.
- 不用 75T/79T 作为"更快"的备选; 79T 已质量失败, 75T 精度让步更大.
- 不把 70T 当成"已经上生产所以没问题": 1CatAI 生产默认是 60.8T, 70T 是 draft; 需要自己的质量门.

**落地结果 (2026-11-29):** 选了 60.8T screen 的数值路径, 即 F16 scores +
F16 PV 累加 + F16 block partial + F32 跨块 state, 最终写 F32 (reference 写
F16). F32-partial 变体 (b32) 实测在 8K+128 token 上与 FATTN 逐字节一致, 但
pp8192 慢 1.2%, pp1024 @ d64K 慢 4.3%; 由于需求只是"不低于 1CatAI 生产",
b32 已删除. 详见 `docs/fork/plans/2026-11-29-sm70-gqa-70t.md` Task 5.

**后续落地 (2026-11-30):** KV 类型扩展到所有带 `to_fp16` 的缓存类型, 用整块
F16 mirror, 但 mirror 改成按 head 做: 每 head 94MB/lane, 用完复用, 不再整块
377MB. q8_0 K/V 在 184K、2 lane 下可用 (426.1 tok/s), K cache 的 177MB 真正
省下来了. 2 lane 并发成为默认: pp1024 d64K 666.3 -> 683.4, d184K 373.6 ->
430.4; 4 lane 只再多 1-2%, 不值多出的 scores. 路由增加 16K 最小 KV 阈值,
短 prefill 回退 FATTN: 从 0 完整 prefill 下 pp32768 +5.1%, pp65536 +12.7%,
pp131072 +23.4%, pp2048/8192 与 FATTN 持平. per-block dequant 仍是进一步
缩小 94MB mirror 的备选, 原型已挂起.

### 4.5 Phase 0: 可行性 spike

目的: 在投入 1-2 周移植前, 确认 Q=1024/KV=184K 下 GQA 路线还剩多少, 以及三个 profile 的折中.

Shape:

- Q = 1024
- KV = 184320
- Hq = 24, Hkv = 4, D = 256
- causal, f16 K, q8_0 V
- 单 V100

Harness:

- standalone CUDA/CUTLASS, 不依赖 llama.cpp.
- 参考 1CatAI PR #286 / PR #666 的 `flash_fwd_d256_gqa_arch_sm70.cu` 和 PV 路径.
- 可以借用 `sm70-attn` 的 CMake/Windows 构建模板.

指标:

- ms/layer, TF/s.
- workspace bytes.
- 相对 FP32 reference 的 max abs / rel L2.
- 峰值显存.

Go/No-Go:

- **>= 55 TF/s** 且 workspace <= 0.8 GB: 立项移植.
- 45-55 TF/s: 只做 sm70-attn 48T 的简单移植, 或重新评估.
- < 45 TF/s: 放弃 WS1, 转 WS4/WS5.

### 4.6 移植阶段

#### Phase 1: 宿主集成 (2-3 天)

新增:

- `ggml/src/ggml-cuda/sm70-gqa/fattn-sm70-gqa.cu`
- `ggml/src/ggml-cuda/sm70-gqa/fattn-sm70-gqa.cuh`

修改:

- `ggml/src/ggml-cuda/fattn.cu`: dispatch.
- `ggml/src/ggml-cuda/CMakeLists.txt`: 编译单元.
- 如需要, `ggml/src/ggml-cuda/ggml-cuda.cu`: workspace/op 支持.

接口:

- 输入: ggml 的 Q/K/V tensor, mask, 现有 `launch_fattn` 参数.
- 输出: `dst` 与现有 FATTN 相同的 layout.
- 环境变量: `LLAMA_SM70_GQA=1` opt-in; `LLAMA_SM70_GQA_DEBUG=1` 打印路由.
- 默认: 关闭, 回退现有 FATTN.

Dispatch 条件:

- Volta (sm70).
- D=256.
- prefill, Q >= 256; decode 回退.
- GQA 6 (24/4); 其他 GQA 先回退.
- 必须有 mask 且 `mask->ne[2] == 1`; 无 ALiBi, softcap, sinks, kv_rows.
- K/V 类型: f16 直接读, q8_0/q4_0 走按 head 的 F16 mirror.
- 不满足则回退.

#### Phase 2: 设备 kernel (3-7 天)

- 移植 GQA-packed QK/PV.
- 6 个 q head 打包到 M 维.
- 每个 KV block 一个 partial; 最终只保留 F16 partial (B-F32-partial 测过并删除).
- Mask 在 QK epilogue 里直接加, prefix 和当前 Q block 的三角部分走同一条路径, 不单独做 tail, 也不做跨 kernel merge. 原因见 10.3.
- 先做 70T 调度, 不做 75T/79T.
- Workspace: 在 Q=1024/KV=184K 下估算并限制; 1CatAI 的 750 MiB 是 Q=8000 的数字, 我们的 Q=1024 应显著更小, 但仍需实测.

#### Phase 3: 正确性与数值 (2-3 天)

- `test-backend-ops` 的 `FLASH_ATTN_EXT`: f16, q8_0, GQA 6, 多种 mask, ragged KV, ubatch-sized Q.
- 与现有 FATTN 的 logits/输出对比; 允许重结合, 不允许静默错位.
- 质量门见 4.7.

#### Phase 4: 端到端验收 (2-3 天)

- 同 session A/B: 8K, 32K, 100K, 184K.
- 目标: 184K >= +15%, 32K >= +8%, 8K 不回归.
- VRAM: 峰值 <= 31.5 GB; 不允许 OOM.
- 与 MTP/KV tree/ReplaySSM 的交互: 至少一次 184K + MTP3 + tree 的 smoke.
- 如果 184K 收益 < 15%, 不晋升默认, 保留 opt-in.

### 4.7 质量门

| 门 | 条件 |
|---|---|
| PPL | `4.3572 +- 0.013` |
| 200-token greedy | 逐字节或仅 near-tie (<0.05 nats); 记录 flip 数 |
| 184K retrieval | 答案正确, 不截断 |
| agent/code smoke | 10-20 条, 与 A 对照, 不出现语义退化 |
| 确定性 | 同 seed 两次运行一致或仅 near-tie |
| 数值正确性 | `FLASH_ATTN_EXT` 全绿; max/mean 误差在 FP16 输出舍入范围内 |

任一门失败, 回退 A 或 B-F32-partial.

### 4.8 风险与回退

| 风险 | 影响 | 缓解 |
|---|---|---|
| CUTLASS/布局在 MSVC 上编译失败 | 阻塞 | 先用 sm70-attn 的 CMake/Windows 模板; 必要时 WSL/Linux 只做 spike |
| Q=1024 下达不到 70T | 收益缩水 | Phase 0 spike 先决; 不达标就停 |
| Workspace 超过显存 | OOM | 按 Q=1024 缩小 block/partial; typed OOM fallback 到 stock |
| 全 mask KV block 数值错误 (NaN / 行被清零) | 静默错误 | 单独测试 causal 早期 ubatch; online update 对 `-inf` max 做保护 |
| 与 MTP/KV tree 的 view/stride 不兼容 | 崩溃/错误 | 复用 sm70-attn 的 KV type/strides 处理; 先只支持单序列 prefill |
| Windows TCC/WDDM | 性能抖动 | 检查 `driver_model.current`; 尽量 TCC |
| 功耗限制 < 300W | 70T 降到约 54T | 检查 `nvidia-smi -q -d POWER`; 不要为跑分改生产功耗 |

---

## 5. WS2: FA3/FA4 ping-pong

思路:

- `sm70-attn` 实测 133 ms MMA + 225 ms softmax/staging, 完全串行, 总计 358 ms.
- 理论 ceiling: 225 ms (1.59x, 76.9 TF/s), 需要 two-block ping-pong.
- 两个 warpgroup/两个 block 交替: 一个做 QK/PV MMA, 另一个做 softmax/staging.
- 用 double-buffered K/V, 让下一块的 load 躲在当前块的 MMA 后面.

预期:

- 在 WS1 的 70T 基础上, kernel 再 +10%-20%, 端到端 +8%-12% @184K.
- 如果 WS1 已经通过 CUTLASS 的 pipelining 实现了大部分重叠, 剩余收益会更小.

风险:

- Volta 没有 cp.async/wgmma, 只能用 double-buffered smem 和同步; 调度空间比 Hopper 小.
- 需要重写 inner loop, 风险高; 必须保留 WS1 的 fallback.
- 先做 microbenchmark, 再改生产 kernel.

---

## 6. WS3: kBlockN=64 / 8 累加链

思路:

- 当前 QK tile 是 kBlockN=32, 每 warp 只有 4 条独立 accumulator 链.
- kBlockN=64 可以把链数翻倍到 8, 同时把 per-key 固定成本减半.
- `sm70-attn` 估计: 358 ms -> 约 200 ms (1.8x kernel), 但需要重推:
  - pitch-68 的 `SmemLayoutK`
  - TT swizzle 的 `SmemLayoutV`
  - `load_v_fragment_tt` 的 `(k & 0x1e) << 6` alias 问题

预期:

- 如果成功, kernel 1.5x-1.8x, 端到端 +15%-25% @184K.
- 但 WS1 的 GQA packing 已经通过更宽的 M 提升了链数; kBlockN=64 的边际收益可能降到 +5%-10%.
- 放在 WS1/WS2 之后, 先用 microbenchmark 验证, 再决定是否进生产.

风险:

- 布局重推和数值验证成本高; 容易出静默错误.
- 不建议作为第一个项目.

---

## 7. WS4: GDN chunked prefill (TileLang)

现状:

- GDN 占 prefill 6%-7.5%, 当前 kernel 约 0.826 ms/layer (ub512).
- 归档 T03 的手写 chunked GDN 失败: 1.6-4.6 ms vs 0.826 ms.
- 公开 V100 fork 使用 TileLang 生成的 D=128, chunk=64 GDN chunked prefill 内核, 只在 prefill 生效.
- 该内核使用 half 精度、91 KB smem、`gdn_chunk_direct_kernel` / `tilelang_fused_chunk_gdr_fwd_kernel`.

**关键约束**: 当前 `gated_delta_net.cu` 明确写着 "the chunked MMA path does not write records; keep it off while replay is active". 生产 `GGML_CUDA_GDN_REPLAY=1`, 184K 关掉会 OOM. 公开 TileLang GDN chunk 不写 ReplaySSM records, 所以直接 port 进来在生产配置下**不会被调用**.

结论:

- 要么先做 replay-aware 版本, 要么暂时不做 WS4.
- 不要先 land 一个非 replay 版本; 那就是无用修改.
- 如果做成 replay-aware, 预期 +3%-4%.

---

## 8. WS5: CUTLASS GEMM 128x256

现状:

- 主 GEMM 走 dequant + cuBLAS, 约 77-91 TF/s.
- 归档 D1: CUTLASS f16 128x256x32, M=8000 时比 cuBLAS +3.5%-5.7%, bitwise.
- 当时因为 "只有 ub>=2048 才有意义" 被暂缓; 现在 ub=1024, 收益可能更小.

预期:

- 端到端 +2%-5%.
- 如果 WS1 把 attention 降下来, GEMM 占比会上升, 这项的相对价值会提高.
- 需要 vendor CUTLASS, 替换主 GEMM 路径; 保持 bitwise.

风险:

- 低: 纯 fp16 GEMM, 可 bitwise 验证.
- 工作量 3-5 天; 放在 WS1 之后.

---

## 9. WS6: 跨 ubatch 反量化复用

现状:

- ub1024 下反量化约占 9%-10%.
- 每个 ubatch 都会把同一层的 Q6_K/Q5_K 权重重反量化一次.
- 如果按层处理多个 ubatch, 可以只反量化一次, 把 9%-10% 压到 2%-3%.

难点:

- 需要 layer-major 执行: 对每一层, 先处理所有 ubatch, 再进入下一层.
- 需要保存所有 ubatch 的激活/GDN 状态/KV; 显存和调度复杂度高.
- 会改变图执行、KV cache、MTP、KV tree 的交互.
- 不是 kernel 级改动, 是 runtime 级改动.

预期:

- 端到端 +5%-10% (ub1024).
- 如果 WS1 把 attention 时间减半, 反量化的相对占比会上升, 这项的价值会增加.
- 放在最后; 先确认 WS1-WS5 的收益.

---

## 10. WS1 后的优化去留与清理

### 10.1 当前分支实际存在的 V100 计算优化

最终 archive 的 V100 计算优化只在 `b7c695f31` 一个 commit 里, 只有 4 个文件:

| 优化 | 文件 | 作用 | WS1 后状态 |
|---|---|---|---|
| Q4_K/Q5_K/Q6_K 向量化反量化 | `convert.cu`, `dequantize.cuh` | 所有 GEMM 的权重反量化 | **仍然需要** |
| FATTN stream-K + KV split PB=2 | `fattn-common.cuh` | D256 长上下文 prefill 的 FA 调度 | 长 prefix 被 GQA 取代; tail/fallback/其他 shape 仍用 |
| sm70 D256 ncols=64 配置 | `fattn-mma-f16.cuh` | D256 prefill 的 MMA 配置 | 同上 |
| sm70 128x128 ncols=64 配置 | `fattn-mma-f16.cuh` | 其他 D/模型的配置 | 保留 |

T19-L 已经把 GDN vec4 和 silu vec4 退役. 最终 archive 的 HEAD 不包含它们.

### 10.2 逐项去留

| 项 | WS1 后 | 处理 |
|---|---|---|
| K-quant 向量化反量化 | 所有 GEMM 仍用 | **保留** |
| FATTN stream-K + PB=2 | 长 prefix 不走; tail/fallback/其他模型仍可能走 | **保留**, 标记为 tail/fallback |
| sm70 D256 ncols=64 配置 | 同上 | **保留** |
| `GGML_CUDA_FATTN_STREAM_K/BLOCKS/PB` | 只影响 FATTN fallback/tail | 保留代码; 从生产文档降级为 fallback 调参 |
| ReplaySSM / GDN replay | 184K 生产必需 | **保留** |
| KV tree / range API / MTP / server | 与 attention 无关 | **保留** |
| sm70-attn 48T port | 如果 WS1 成功, 不需要 | **不要 land**; 先 land 会变死代码 |
| 1CatAI 60.8T FP16-logits path | 被 70T 取代 | **不要 land** |
| 1CatAI 75T / 79T | 精度/质量让步 | **不要 land** |
| GDN TileLang chunk | 与 ReplaySSM 冲突 | 先做 replay-aware, 否则不 land |
| CUTLASS GEMM / 跨 ubatch | 独立 | 单独 commit / 最后做 |

### 10.3 避免重复代码的 port 结构

- 新 kernel: `ggml/src/ggml-cuda/sm70-gqa/fattn-sm70-gqa.cu/.cuh`, 一个 mask-aware 的 GQA-packed kernel, 覆盖整个 KV 范围.
- Prefix 与当前 Q block 的三角部分用同一条路径: mask 在 QK epilogue 里加, 没有第二套 tail, 也没有跨 kernel merge.
- FATTN 完全不动, 只作为 fallback 和 correctness oracle.

原因:

- 1CatAI 的 merge 依赖每行的 `(max, sum, 未归一化 accumulator)`. llama.cpp 的 FATTN 只输出归一化结果, 只在 stream-K fixup 时写 `dst_meta`, 因此拿不到 merge 需要的 tail state.
- 当前 Q block 的三角部分在 184K 下不到总 KV 工作的 1%, 而 kernel 本来就要读 mask 才能正确处理 causal/SWA, 所以在同一 kernel 里算更简单.

这样:

- 现有 FATTN 不需要改, 也不会变成死代码.
- 不需要 port 1CatAI 的第二套 dense tail, 也不需要 merge kernel.
- 新代码集中在一个 backend 文件.

执行计划: `docs/fork/plans/2026-11-29-sm70-gqa-70t.md`.

### 10.4 代码与 commit 卫生

- **不要修改** `fattn-common.cuh` 和 `fattn-mma-f16.cuh` 的现有 FATTN 逻辑; 新 kernel 走独立 dispatch. 如果必须加 hook, 只加最小分支.
- **一个 CMake option**: `GGML_CUDA_SM70_GQA`; 一个 env: `LLAMA_SM70_GQA`. 不要为每个 shape 加 env.
- **一个 backend**: 不要同时 land 48T/60.8T/70T/75T 多套. 只 land 70T 调度 + A/B/B-F32-partial 作为内部 profile, 不做多套文件.
- **vendor 最小集**: 只 vendor 必要 CUTLASS/CuTe 头文件, 单独一个 "vendor: CUTLASS subset for SM70 attention" commit.
- **测试单独 commit**: `test-backend-ops` 的 FLASH_ATTN_EXT 用例 + route policy 用例.
- **文档单独 commit**: benchmarks/acceptance 结果; 不提交临时 nsys/sqlite 日志.

建议 commit 序列:

1. `docs: add V100 prefill roadmap` (本文).
2. `vendor: add minimal CUTLASS/CuTe headers for SM70 GQA attention`.
3. `ggml-cuda: add SM70 GQA packed attention kernel` (新文件, 不含 dispatch).
4. `ggml-cuda: route D256 GQA prefill to the SM70 GQA kernel` (dispatch + env + CMake).
5. `tests: add SM70 GQA attention route and correctness cases`.
6. `docs: record SM70 GQA acceptance results`.
7. 可选, 单独: `ggml-cuda: retire superseded FATTN long-context tuning` (只有 WS1 默认、fallback 策略确定、且有 A/B 证据时才做).

### 10.5 事后清理触发条件

只有当下面全部成立时, 才考虑删除旧 FATTN 的 fork 专属长上下文调优:

- WS1 已经是 D256 prefill 的默认路径, 且经过至少一次完整验收.
- 旧 FATTN 仅作为 fallback, 且 fallback 的 184K 性能可以接受.
- 有 A/B 证明删除后 fallback 没有不可接受的回归.
- 删除是**单独 commit**, 不混在 WS1 功能里.

否则, 保留旧 FATTN. 它只占很少代码, 但它是 OOM、特殊 mask、其他模型、其他 head_dim 的安全网.

---

## 11. 统一验收协议

所有 WS 共用:

1. **构建**: Windows/MSVC Release, CUDA 12.9, `CMAKE_CUDA_ARCHITECTURES=70-real;89-real`.
2. **正确性**: `test-backend-ops -b CUDA0 -o FLASH_ATTN_EXT` (或对应 op); 新 kernel 必须有 route policy test.
3. **质量**: 见 4.7; PPL + 200-token + 184K retrieval + agent/code smoke + 确定性.
4. **性能**: 同 session 交替 A/B, 至少 2 轮; 一个 27B 进程独占 V100; 跑完确认显存归零.
5. **显存**: 峰值 <= 31.5 GB; 不允许 OOM; 记录 workspace.
6. **集成**: MTP3 + KV tree + ReplaySSM 至少一次 184K smoke.
7. **文档**: 每次 A/B 记录到 `docs/fork/benchmarks.md` 或本路线图日志; 失败项记录到 `docs/fork/pitfalls.md`.

测量注意:

- 单点噪声约 +-0.5%, 热漂移可达 1%+; 不要跨 session 比较.
- 不要同时跑两个 27B 进程; 20.46 GiB 模型加 KV 放不下.
- nsys 只在新 kernel 验收时用; 生产 A/B 用 llama-bench/llama-server 的 prompt eval.
- 184K 冷 prefill 很慢, 一次 A/B 可能要几分钟; 安排独占时间.

---

## 12. 参考与链接

### 本仓库

- `docs/fork/benchmarks.md`: 已验证数字.
- `docs/fork/history.md`: T01-T32 历史与裁决.
- `docs/fork/pitfalls.md`: 不要重试的项.
- `docs/fork/archive/v100-collab/RESULTS.md`: 原始结果.
- `docs/fork/archive/v100-collab/TASKS/T01-cublas-efficiency.md`, `T10-attention-recon.md`, `T14-ub-adopt.md`, `T18-fa-mma-rewrite.md`.

### 外部项目

- 1CatAI/1Cat-vLLM: https://github.com/1CatAI/1Cat-vLLM
  - PR #286: GQA-packed wide QK/PV, 60.8T, 1.30-1.36x at KV40K-128K.
  - PR #666: FP32 QK/PV + wider local head layouts, 69.982-71.111T; 262K TTFT 132.334s vs 174.343s.
  - PR #315: 79T experimental, 256K quality fail, do not use.
  - `docs/design/sm70_tp_shape_coverage.md`: r5/r6/r7/r8 numbers.
- fishlikeX/sm70-attn: https://github.com/fishlikeX/sm70-attn
  - D256 split-D port, 48.4T at 174K.
  - `docs/sm70-attn-d256-prefill-limit.md`: 133 ms MMA + 225 ms glue, ceiling 1.59x.
  - `docs/sm70-perf-inventory.md`: single-card +10.7% @22K to +48.1% @174K vs stock.
- Encoded404/beellama-QoL-v100.cpp: clean split-D patch, at best parity on V100; not a win.
- 1115714829/llama.cpp-v100: public V100 fork; 2.0.2; 27B 2xV100 2116 t/s, 8-card MoE 11,240 t/s.
- deepseek-ai/DeepGEMM-Ascend: 99.8% single GEMM microbenchmark.
- `arxiv 2609.12923`: "Dissecting GPU Utilization for LLM Inference on Nvidia Hopper"; metric denominators.

### 关键数字速查

| 项 | 值 |
|---|---:|
| V100 FP16 峰值 | 125 TFLOPS |
| 当前端到端 | 1100 tok/s = 59.4 TF = 47.5% |
| 当前 attention | 约 30-35 TF/s |
| sm70-attn D256 | 48.4 TF/s |
| 1CatAI GQA default | 60.8 TF/s |
| 1CatAI FP32 QK/PV | 69.982-71.111 TF/s |
| 1CatAI FP16 QK | 75.296-76.625 TF/s |
| sm70-attn kernel ceiling | 76.9 TF/s (1.59x) |
| DeepGEMM-Ascend | 99.8% single GEMM, M=4096/N=7168/K=16384 |

---

## 13. 当前决策与下一步

已定:

- 顺序: WS1 -> WS2 -> WS3 -> WS4 -> WS5 -> WS6.
- WS1 重点是 GQA-packed attention, 70T 调度; 精度用 A/B/B-F32-partial 实测决定, 不预设当前 profile 最高.
- 先做 Phase 0 spike, 不直接移植.
- 开发/验收模型: `Qwen3.8-27B-UD-Q6_K.gguf`; PPL `4.3572 +- 0.013` 基线来自该模型. `Qwen3.8-27B-OpenCode-UD-Q6_K.gguf` 只做最终生产等价性/质量 smoke.
- 不换到 1Cat-vLLM; 保留 KV tree/ReplaySSM/MTP/Windows.
- 保持高精度的同时尽可能加速; 质量门和速度门一起看.

下一步:

- [ ] 写 Phase 0 spike 的可执行任务: harness, shape, A/B/B-F32-partial, 指标, 构建, 验收.
- [ ] 白天独占 V100 跑 spike; 记录 TF/s/workspace/数值.
- [ ] 如果 >= 55T, 写 WS1 的详细移植计划.
- [ ] 如果 < 45T, 切到 WS4/WS5, 或只做 sm70-attn 48T 的简单移植.

开放问题:

- 184K 下 attention 的真实占比: 需要 nsys 确认.
- 生产 GPU 的 power cap 是否 300W: `nvidia-smi -q -d POWER`.
- Windows 下 CUTLASS 构建: 用 sm70-attn 模板还是 WSL.
- 70T 路线的 workspace 在 31.2 GB 生产配置下是否放得下.
- B 的 block partial 精度: B-default vs B-F32-partial, 用速度和 4.7 质量门决定.
