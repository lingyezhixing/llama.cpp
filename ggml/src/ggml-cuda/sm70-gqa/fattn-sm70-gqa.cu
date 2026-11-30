#include "common.cuh"
#include "fattn-sm70-gqa.cuh"
#include "fattn-common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

#include "cutlass/cutlass.h"
#include "cutlass/device_kernel.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/kernel/default_gemm.h"
#include "cutlass/gemm/kernel/gemm.h"
#include "cutlass/gemm/threadblock/mma_pipelined.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/numeric_conversion.h"
#include "gemm_with_softmax.h"

namespace {

using Element = cutlass::half_t;

#ifndef QK_TB_M
#define QK_TB_M 128
#endif
#ifndef QK_TB_N
#define QK_TB_N 512
#endif
#ifndef QK_WARP_M
#define QK_WARP_M 64
#endif
#ifndef QK_WARP_N
#define QK_WARP_N 128
#endif

using QKLayoutA = cutlass::layout::RowMajor;
using QKLayoutB = cutlass::layout::ColumnMajor;
using QKThreadblockShape = cutlass::gemm::GemmShape<QK_TB_M, QK_TB_N, 32>;
using QKWarpShape = cutlass::gemm::GemmShape<QK_WARP_M, QK_WARP_N, 32>;
using QKInstructionShape = cutlass::gemm::GemmShape<8, 8, 4>;
using QKOutputOp = cutlass::epilogue::thread::LinearCombination<
    Element, 8, Element, Element, cutlass::epilogue::thread::ScaleType::OnlyAlphaScaling>;
// HasMask is a compile-time switch: the mask code costs ~36% of the QK even
// when the pointer is null, so prefix blocks use the unmasked variant.
template <bool HasMask>
using QKGemmT = cutlass::GemmSoftmax<
    Element,
    QKLayoutA,
    Element,
    QKLayoutB,
    Element,
    Element,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm70,
    QKThreadblockShape,
    QKWarpShape,
    QKInstructionShape,
    QKOutputOp,
    2,
    cutlass::MatrixShape<1, 1024>,
    /*AlignmentA=*/8,
    /*AlignmentB=*/8,
    /*AlignmentSoftmax=*/8,
    /*ElementNorm=*/float,
    /*ElementSum=*/float,
    /*ElementSoftmax=*/Element,
    HasMask>;

using QKGemm       = QKGemmT<false>;
using QKGemmMasked = QKGemmT<true>;

#ifndef PV_TB_M
#define PV_TB_M 64
#endif
#ifndef PV_TB_N
#define PV_TB_N 256
#endif
#ifndef PV_WARP_M
#define PV_WARP_M 32
#endif
#ifndef PV_WARP_N
#define PV_WARP_N 64
#endif

using PVLayout = cutlass::layout::RowMajor;
using PVAccumulator = Element;
using PVThreadblockShape = cutlass::gemm::GemmShape<PV_TB_M, PV_TB_N, 32>;
using PVWarpShape = cutlass::gemm::GemmShape<PV_WARP_M, PV_WARP_N, 32>;
using PVInstructionShape = cutlass::gemm::GemmShape<8, 8, 4>;
using PVSwizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
using PVOutputOp = cutlass::epilogue::thread::LinearCombination<
    Element, 8, PVAccumulator, float, cutlass::epilogue::thread::ScaleType::OnlyAlphaScaling>;

constexpr int kPVAlignment = 8;

using PVDefaultKernel = typename cutlass::gemm::kernel::DefaultGemm<
    Element,
    PVLayout,
    kPVAlignment,
    Element,
    PVLayout,
    kPVAlignment,
    Element,
    PVLayout,
    PVAccumulator,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm70,
    PVThreadblockShape,
    PVWarpShape,
    PVInstructionShape,
    PVOutputOp,
    PVSwizzle,
    2,
    false,
    cutlass::arch::OpMultiplyAdd>::GemmKernel;

using PVDefaultMma = typename PVDefaultKernel::Mma;
using PVIteratorA = typename PVDefaultMma::IteratorA;
using PVIteratorB = typename PVDefaultMma::IteratorB;
using PVSmemIteratorA = typename PVDefaultMma::SmemIteratorA;
using PVSmemIteratorB = typename PVDefaultMma::SmemIteratorB;

struct ExpRowSumTransformA {
  struct Params {
    float const * row_max;
    float const * row_inv_sum;
    int rows;
  };

  using InputFragment = typename PVIteratorA::Fragment;
  using OutputFragment = cutlass::Array<
      typename PVSmemIteratorA::Element, InputFragment::kElements>;
  using ThreadMap = typename PVIteratorA::ThreadMap;
  static constexpr int kAccessesPerVector =
      PVIteratorA::UnderlyingIterator::kAccessesPerVector;
  static constexpr int kContiguousIterations =
      ThreadMap::Iterations::kContiguous;
  static constexpr int kStridedIterations = ThreadMap::Iterations::kStrided;

  float row_max[kStridedIterations];
  float row_inv_sum[kStridedIterations];

  CUTLASS_DEVICE
  ExpRowSumTransformA(Params const & params) {
    auto thread_offset = ThreadMap::initial_offset(threadIdx.x);
#pragma unroll
    for (int s = 0; s < kStridedIterations; ++s) {
      int row = blockIdx.x * PVThreadblockShape::kM
          + thread_offset.strided() + s * ThreadMap::Delta::kStrided;
      row_max[s] = row < params.rows ? params.row_max[row] : 0.0f;
      row_inv_sum[s] = row < params.rows ? params.row_inv_sum[row] : 0.0f;
    }
  }

  CUTLASS_DEVICE
  OutputFragment operator()(InputFragment const& input) {
    OutputFragment output;
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr int kElementsPerAccess = PVIteratorA::AccessType::kElements;
    auto const* input_access =
        reinterpret_cast<typename PVIteratorA::AccessType const*>(&input);
    auto* output_access =
        reinterpret_cast<typename PVIteratorA::AccessType*>(&output);
#pragma unroll
    for (int s = 0; s < kStridedIterations; ++s) {
#pragma unroll
      for (int c = 0; c < kContiguousIterations; ++c) {
#pragma unroll
        for (int v = 0; v < kAccessesPerVector; ++v) {
          int index = v + kAccessesPerVector * (c + s * kContiguousIterations);
          typename PVIteratorA::AccessType transformed;
#pragma unroll
          for (int e = 0; e < kElementsPerAccess; ++e) {
            float value = static_cast<float>(input_access[index][e]);
            float weight = 0.0f;
            if (row_max[s] > -1.0e30f && isfinite(row_inv_sum[s])) {
              weight = exp2f((value - row_max[s]) * kLog2E) * row_inv_sum[s];
            }
            transformed[e] = Element(weight);
          }
          output_access[index] = transformed;
        }
      }
    }
    return output;
  }
};

using PVTransformB = cutlass::NumericArrayConverter<
    typename PVSmemIteratorB::Element,
    typename PVIteratorB::Element,
    PVIteratorB::Fragment::kElements>;
using PVMma = cutlass::gemm::threadblock::MmaPipelined<
    typename PVDefaultMma::Shape,
    PVIteratorA,
    PVSmemIteratorA,
    PVIteratorB,
    PVSmemIteratorB,
    PVAccumulator,
    PVLayout,
    typename PVDefaultMma::Policy,
    ExpRowSumTransformA,
    PVTransformB>;
using PVKernel = cutlass::gemm::kernel::Gemm<
    PVMma, typename PVDefaultKernel::Epilogue, PVSwizzle, false>;

void check(cudaError_t result, char const* operation) {
  if (result != cudaSuccess) {
    GGML_ABORT("fattn-sm70-gqa: %s: %s", operation, cudaGetErrorString(result));
  }
}

void check(cutlass::Status status, char const* operation) {
  if (status != cutlass::Status::kSuccess) {
    GGML_ABORT("fattn-sm70-gqa: %s: CUTLASS status %d", operation, int(status));
  }
}

struct PVLauncher {
  typename PVKernel::Params params;
  dim3 grid;
  dim3 block;
  int smem_bytes;

  PVLauncher(Element* scores, int scores_ld, Element* value, Element* output,
             int rows, int k, int v_ld, ExpRowSumTransformA::Params const & transform) {
    cutlass::gemm::GemmCoord problem(rows, 256, k);
    PVSwizzle swizzle;
    auto tiled_shape = swizzle.get_tiled_shape(
        problem,
        {PVThreadblockShape::kM, PVThreadblockShape::kN,
         PVThreadblockShape::kK},
        1);
    params = typename PVKernel::Params(
        problem,
        tiled_shape,
        {scores, PVLayout(scores_ld)},
        {value, PVLayout(v_ld)},
        {output, PVLayout(256)},
        {output, PVLayout(256)},
        typename PVOutputOp::Params(1.0f, 0.0f),
        nullptr);
    params.transform_A = transform;
    grid = swizzle.get_grid_shape(tiled_shape);
    block = dim3(PVKernel::kThreadCount, 1, 1);
    smem_bytes = int(sizeof(typename PVKernel::SharedStorage));
    if (smem_bytes >= 48 * 1024) {
      static const cudaError_t attr_result = cudaFuncSetAttribute(
          cutlass::Kernel<PVKernel>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          smem_bytes);
      check(attr_result, "set PV dynamic shared memory");
    }
  }

  void launch(cudaStream_t stream) const {
    cutlass::Kernel<PVKernel><<<grid, block, smem_bytes, stream>>>(params);
  }
};

}  // namespace

int fattn_sm70_gqa_min_kv() {
    static const int min_kv = []() {
        const char * env = getenv("LLAMA_SM70_GQA_MIN_KV");
        const int n = env != nullptr ? atoi(env) : 16384;
        return std::max(0, n);
    }();
    return min_kv;
}

int fattn_sm70_gqa_heads() {
    static const int heads = []() {
        const char * env = getenv("LLAMA_SM70_GQA_HEADS");
        const int n = env != nullptr ? atoi(env) : 2;
        return std::max(1, std::min(n, 4));
    }();
    return heads;
}

bool fattn_sm70_gqa_enabled() {
    static const bool enabled = []() {
        const char * env = getenv("LLAMA_SM70_GQA");
        return env != nullptr && atoi(env) != 0;
    }();
    return enabled;
}

namespace {

constexpr int kBlockN = 8192;

// Private streams for the extra KV-head lanes. They never alias the
// scheduler's streams, so a concurrent graph node cannot share them.
cudaStream_t side_stream(int device, int lane) {
    static cudaStream_t streams[GGML_CUDA_MAX_DEVICES][3] = {};
    GGML_ASSERT(lane >= 1 && lane <= 3);
    cudaStream_t & res = streams[device][lane - 1];
    if (res == nullptr) {
        check(cudaStreamCreateWithFlags(&res, cudaStreamNonBlocking), "create side stream");
    }
    return res;
}

__global__ void pack_q_kernel(
        const float * __restrict__ q,
        half        * __restrict__ q16,
        const int64_t q_nb1, const int64_t q_nb2,
        const int head0, const int rows, const int heads_per_group) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * 256) {
        return;
    }
    const int row = idx / 256;
    const int d   = idx - row * 256;
    const int t   = row / heads_per_group;
    const int h   = row - t * heads_per_group;
    q16[idx] = __float2half_rn(q[t * q_nb1 + (head0 + h) * q_nb2 + d]);
}

__global__ void prepare_prefix_update(
        float const * __restrict__ block_max,
        float const * __restrict__ block_inv_sum,
        float       * __restrict__ prefix_max,
        float       * __restrict__ prefix_sum,
        float       * __restrict__ old_scales,
        float       * __restrict__ block_scales,
        int rows, bool initialize) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    constexpr float kLog2E = 1.4426950408889634f;
    float next_max = block_max[row];
    float inv_sum = block_inv_sum[row];
    float next_mass = (isfinite(inv_sum) && inv_sum > 0.0f) ? 1.0f / inv_sum : 0.0f;
    if (initialize) {
        old_scales[row] = 0.0f;
        block_scales[row] = next_mass;
        prefix_max[row] = next_max;
        prefix_sum[row] = next_mass;
        return;
    }
    float old_max = prefix_max[row];
    float global_max = fmaxf(old_max, next_max);
    float old_scale = isfinite(old_max) ? exp2f((old_max - global_max) * kLog2E) : 0.0f;
    float block_scale = next_mass * (isfinite(next_max) ? exp2f((next_max - global_max) * kLog2E) : 0.0f);
    old_scales[row] = old_scale;
    block_scales[row] = block_scale;
    prefix_max[row] = global_max;
    prefix_sum[row] = prefix_sum[row] * old_scale + block_scale;
}

__global__ void apply_prefix_update_half2(
        half const * __restrict__ block_output,
        float      * __restrict__ prefix_accumulator,
        float const* __restrict__ old_scales,
        float const* __restrict__ block_scales,
        int rows, bool initialize) {
    int pair = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int kPairsPerRow = 128;
    if (pair >= rows * kPairsPerRow) {
        return;
    }
    int row = pair / kPairsPerRow;
    auto const * block2 = reinterpret_cast<half2 const *>(block_output);
    auto       * accum2 = reinterpret_cast<float2 *>(prefix_accumulator);
    float2 block_value = __half22float2(block2[pair]);
    float2 old_value = initialize ? make_float2(0.0f, 0.0f) : accum2[pair];
    float old_scale = old_scales[row];
    float block_scale = block_scales[row];
    accum2[pair] = make_float2(
        fmaf(old_value.x, old_scale, block_value.x * block_scale),
        fmaf(old_value.y, old_scale, block_value.y * block_scale));
}

__global__ void fill_scores_pad_kernel(
        half * __restrict__ scores, int ld, int rows, int col0, int col1) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = col1 - col0;
    if (idx >= rows * n) {
        return;
    }
    const int row = idx / n;
    const int col = col0 + idx - row * n;
    scores[(int64_t) row * ld + col] = __float2half(-INFINITY);
}

__global__ void copy_v_pad_kernel(
        const half * __restrict__ v, int v_ld, int width, int width_up,
        half * __restrict__ out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width_up * 256) {
        return;
    }
    const int row = idx / 256;
    const int d = idx - row * 256;
    out[idx] = row < width ? v[(int64_t) row * v_ld + d] : __float2half(0.0f);
}

__global__ void finalize_scatter_kernel(
        float const * __restrict__ acc,
        float const * __restrict__ sum,
        float       * __restrict__ dst,
        const int rows, const int head0, const int heads_per_group,
        const int64_t dst_head_stride, const int64_t dst_token_stride) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * 256) {
        return;
    }
    const int row = idx / 256;
    const int d   = idx - row * 256;
    const int t   = row / heads_per_group;
    const int h   = row - t * heads_per_group;
    const float inv = sum[row] > 0.0f ? 1.0f / sum[row] : 0.0f;
    dst[t * dst_token_stride + (head0 + h) * dst_head_stride + d] = acc[idx] * inv;
}

}  // namespace

bool fattn_sm70_gqa_supported(const ggml_tensor * dst, int cc) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    if (!Q || !K || !V || !mask) {
        return false;
    }
    if (dst->src[4] != nullptr || dst->src[5] != nullptr) {
        return false;
    }
    if (mask->type != GGML_TYPE_F16) {
        return false;
    }

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    fattn_sm70_gqa_route r = {};
    r.cc  = cc;
    r.dkq = int(K->ne[0]);
    r.dv  = int(V->ne[0]);
    r.n_q = Q->ne[1];
    r.n_kv = K->ne[1];
    r.n_seq = int(Q->ne[3]);
    r.gqa_ratio = int(Q->ne[2] / K->ne[2]);
    r.has_mask = true;
    r.mask_n_kv = mask->ne[0];
    r.mask_n_q = mask->ne[1];
    r.mask_n_head = mask->ne[2];
    r.mask_n_batch = mask->ne[3];
    r.has_sinks = false;
    r.has_kv_rows = false;
    r.has_alibi = max_bias != 0.0f;
    r.logit_softcap = logit_softcap;
    r.q_f32 = Q->type == GGML_TYPE_F32 && Q->nb[0] == sizeof(float);

    const size_t k_ts = ggml_type_size(K->type);
    const size_t v_ts = ggml_type_size(V->type);

    // F16 is read in place; any other type is dequantized per head into a
    // dense F16 mirror through the strided to_fp16 path.
    r.k_f16_ok = K->type == GGML_TYPE_F16
        ? K->nb[0] == sizeof(half)
        : (ggml_get_to_fp16_nc_cuda(K->type) != nullptr && K->nb[0] == k_ts);
    r.v_f16_ok = V->type == GGML_TYPE_F16
        ? V->nb[0] == sizeof(half)
        : (ggml_get_to_fp16_nc_cuda(V->type) != nullptr && V->nb[0] == v_ts);

    r.k_col_stride = K->type == GGML_TYPE_F16 ? int(K->nb[0] / sizeof(half)) : 1;
    r.v_col_stride = V->type == GGML_TYPE_F16 ? int(V->nb[0] / sizeof(half)) : 1;
    r.k_row_stride = K->type == GGML_TYPE_F16 ? int(K->nb[1] / sizeof(half)) : 256;
    r.v_row_stride = V->type == GGML_TYPE_F16
        ? int(V->nb[1] / v_ts * ggml_blck_size(V->type))
        : 256;
    r.min_kv = fattn_sm70_gqa_min_kv();

    return fattn_sm70_gqa_accepts(r);
}

void fattn_sm70_gqa_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int64_t n_q = Q->ne[1];
    const int64_t n_kv = K->ne[1];
    const int64_t n_head = Q->ne[2];
    const int64_t n_kv_head = K->ne[2];
    const int gqa = int(n_head / n_kv_head);

    const bool causal = ggml_flash_attn_ext_get_causal(dst);
    const int rows = int(n_q * gqa);
    const int rows_up = (rows + 127) & ~127;
    const int blocks = int((n_kv + kBlockN - 1) / kBlockN);
    // The softmax stats are written per QK threadblock column tile, not per
    // 1024-wide softmax slab (the epilogue uses blockIdx.y * M).
    const int qk_tiles = (kBlockN + int(QKThreadblockShape::kN) - 1) / int(QKThreadblockShape::kN);

    float scale = 0.0f;
    memcpy(&scale, dst->op_params, sizeof(scale));

    cudaStream_t stream = ctx.stream();

    const bool k_f16 = K->type == GGML_TYPE_F16;
    const bool v_f16 = V->type == GGML_TYPE_F16;

    // Per-head F16 mirrors. A head is dequantized into a dense 256-wide
    // buffer and reused for the next head on the same lane.
    const size_t head_elems = (size_t) 256 * n_kv;
    const int64_t k_s01 = K->nb[1] / ggml_type_size(K->type);
    const int64_t v_s01 = V->nb[1] / ggml_type_size(V->type);

    // A KV head is independent of the others: separate K/V slices, separate
    // output heads. Run up to four lanes, each with its own workspace.
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    check(cudaStreamIsCapturing(stream, &capture), "check stream capture");
    const int lanes = capture == cudaStreamCaptureStatusNone
        ? std::min(fattn_sm70_gqa_heads(), int(n_kv_head))
        : 1;

    char * sm70_extra = (char *) dst->data + GGML_PAD(ggml_nbytes(dst), 128);
    half * k_mirror = (half *) sm70_extra;
    half * v_mirror = k_mirror + (k_f16 ? 0 : (size_t) lanes * head_elems);

    ggml_cuda_pool & pool = ctx.pool();
    const size_t row_dim_stride = (size_t) rows_up * 256;
    const size_t scores_stride = (size_t) rows_up * kBlockN;
    const size_t stats_stride  = (size_t) qk_tiles * rows_up;
    const size_t rows_stride   = (size_t) rows_up;
    const size_t vpad_stride   = (size_t) kBlockN * 256;

    ggml_cuda_pool_alloc<half>  q16(pool);     q16.alloc(lanes * row_dim_stride);
    ggml_cuda_pool_alloc<half>  scores(pool);  scores.alloc(lanes * scores_stride);
    ggml_cuda_pool_alloc<float> qk_max(pool);  qk_max.alloc(lanes * stats_stride);
    ggml_cuda_pool_alloc<float> qk_sum(pool);  qk_sum.alloc(lanes * stats_stride);
    ggml_cuda_pool_alloc<half>  partial(pool); partial.alloc(lanes * row_dim_stride);
    ggml_cuda_pool_alloc<float> acc(pool);     acc.alloc(lanes * row_dim_stride);
    ggml_cuda_pool_alloc<float> pmax(pool);    pmax.alloc(lanes * rows_stride);
    ggml_cuda_pool_alloc<float> psum(pool);    psum.alloc(lanes * rows_stride);
    ggml_cuda_pool_alloc<float> oscale(pool);  oscale.alloc(lanes * rows_stride);
    ggml_cuda_pool_alloc<float> bscale(pool);  bscale.alloc(lanes * rows_stride);
    // CUTLASS's K residue path reads at k = K % 32, which is not 16-byte
    // aligned. Pad the last block to a 32-column multiple instead.
    ggml_cuda_pool_alloc<half>  vpad(pool);    vpad.alloc(lanes * vpad_stride);

    const int64_t q_nb1 = Q->nb[1] / sizeof(float); // token stride
    const int64_t q_nb2 = Q->nb[2] / sizeof(float); // head stride
    const int64_t d_head  = dst->nb[1] / sizeof(float);
    const int64_t d_token = dst->nb[2] / sizeof(float);

    const int threads = 256;
    const int pack_blocks = (rows * 256 + threads - 1) / threads;
    const int upd_blocks  = (rows + threads - 1) / threads;
    const int pair_blocks = (rows * 128 + threads - 1) / threads;
    const int64_t q_start = n_kv - n_q;

    for (int kvh = 0; kvh < n_kv_head; kvh += lanes) {
        const int group = std::min(lanes, int(n_kv_head) - kvh);
        const bool parallel = group > 1;

        cudaEvent_t fork = nullptr;
        cudaEvent_t done[4] = {};
        if (parallel) {
            check(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming), "create fork event");
            check(cudaEventRecord(fork, stream), "record fork event");
            for (int lane = 1; lane < group; ++lane) {
                check(cudaEventCreateWithFlags(&done[lane], cudaEventDisableTiming), "create done event");
                check(cudaStreamWaitEvent(side_stream(ctx.device, lane), fork, 0), "wait fork event");
            }
        }

        for (int lane = 0; lane < group; ++lane) {
            const int head = kvh + lane;
            cudaStream_t s = lane == 0 ? stream : side_stream(ctx.device, lane);

            half  * q16_l    = q16.get()     + (size_t) lane * row_dim_stride;
            half  * scores_l = scores.get()  + (size_t) lane * scores_stride;
            float * qk_max_l = qk_max.get()  + (size_t) lane * stats_stride;
            float * qk_sum_l = qk_sum.get()  + (size_t) lane * stats_stride;
            half  * partial_l = partial.get() + (size_t) lane * row_dim_stride;
            float * acc_l    = acc.get()     + (size_t) lane * row_dim_stride;
            float * pmax_l   = pmax.get()    + (size_t) lane * rows_stride;
            float * psum_l   = psum.get()    + (size_t) lane * rows_stride;
            float * oscale_l = oscale.get()  + (size_t) lane * rows_stride;
            float * bscale_l = bscale.get()  + (size_t) lane * rows_stride;
            half  * vpad_l   = vpad.get()    + (size_t) lane * vpad_stride;

            const int head0 = head * gqa;

            const half * K_head;
            int qk_b_ld;
            if (k_f16) {
                K_head = (const half *) ((const char *) K->data + head * K->nb[2]);
                qk_b_ld = int(K->nb[1] / sizeof(half));
            } else {
                half * k_buf = k_mirror + (size_t) lane * head_elems;
                to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(K->type);
                GGML_ASSERT(to_fp16 != nullptr && k_buf != nullptr);
                to_fp16((const char *) K->data + head * K->nb[2], k_buf, 256, n_kv, 1, 1, k_s01, 0, 0, s);
                K_head = k_buf;
                qk_b_ld = 256;
            }

            const half * V_head;
            int v_ld;
            if (v_f16) {
                V_head = (const half *) ((const char *) V->data + head * V->nb[2]);
                v_ld = int(V->nb[1] / sizeof(half));
            } else {
                half * v_buf = v_mirror + (size_t) lane * head_elems;
                to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(V->type);
                GGML_ASSERT(to_fp16 != nullptr && v_buf != nullptr);
                to_fp16((const char *) V->data + head * V->nb[2], v_buf, 256, n_kv, 1, 1, v_s01, 0, 0, s);
                V_head = v_buf;
                v_ld = 256;
            }

            pack_q_kernel<<<pack_blocks, threads, 0, s>>>(
                (const float *) Q->data, q16_l, q_nb1, q_nb2, head0, rows, gqa);

            const Element * qk_b = (const Element *) K_head;
            check(cudaMemsetAsync(q16_l + (size_t) rows * 256, 0,
                                  (size_t) (rows_up - rows) * 256 * sizeof(half), s), "zero q pad");

            for (int block = 0; block < blocks; ++block) {
                const int begin = block * kBlockN;
                const int width = int(std::min<int64_t>(kBlockN, n_kv - begin));

                // A causal prefill has a fully visible prefix: skip the all-zero
                // mask for blocks that end before the first query position.
                const bool prefix_visible = causal && q_start > 0 && begin + width <= q_start;

                typename QKGemmMasked::EpilogueVisitor::FattnSm70GqaMask m;
                m.ptr = prefix_visible ? nullptr : (const cutlass::half_t *) mask->data;
                m.row_stride = mask->nb[1] / sizeof(half);
                m.n_q = int(n_q);
                m.heads_per_group = gqa;
                m.kv_base = begin;
                m.aligned16 = (mask->nb[1] % 16 == 0) &&
                              (reinterpret_cast<uintptr_t>(mask->data) % 16 == 0) &&
                              ((begin * sizeof(half)) % 16 == 0);

                // Fixed aligned LD: ragged widths (kv=17/113) must not change the
                // row stride, CUTLASS vector loads require 8-element alignment.
                constexpr int kScoresLd = kBlockN;
                // The masked visitor also carries the ragged-N clamp; the unmasked
                // one is only safe for full, 8-aligned column counts.
                const bool use_masked_qk = m.ptr != nullptr || (width % 8) != 0;
                if (use_masked_qk) {
                    QKGemmMasked qk;
                    typename QKGemmMasked::Arguments args(
                        {rows_up, width, 256},
                        1,
                        {(Element *) q16_l, QKLayoutA(256)},
                        {(Element *) qk_b + (int64_t) begin * qk_b_ld, QKLayoutB(qk_b_ld)},
                        {(Element *) scores_l, typename QKGemmMasked::LayoutC(kScoresLd)},
                        {(Element *) scores_l, typename QKGemmMasked::LayoutC(kScoresLd)},
                        {Element(scale), Element(0.0f)},
                        {qk_max_l, typename QKGemmMasked::LayoutN(rows_up)},
                        {qk_sum_l, typename QKGemmMasked::LayoutS(rows_up)},
                        {(Element *) scores_l, typename QKGemmMasked::LayoutSoft(kScoresLd)},
                        0, 0, 0, 0, 0, 0, 0, m);
                    check(qk.initialize(args), "qk initialize");
                    check(qk(s), "qk run");
                } else {
                    QKGemm qk;
                    typename QKGemm::Arguments args(
                        {rows_up, width, 256},
                        1,
                        {(Element *) q16_l, QKLayoutA(256)},
                        {(Element *) qk_b + (int64_t) begin * qk_b_ld, QKLayoutB(qk_b_ld)},
                        {(Element *) scores_l, typename QKGemm::LayoutC(kScoresLd)},
                        {(Element *) scores_l, typename QKGemm::LayoutC(kScoresLd)},
                        {Element(scale), Element(0.0f)},
                        {qk_max_l, typename QKGemm::LayoutN(rows_up)},
                        {qk_sum_l, typename QKGemm::LayoutS(rows_up)},
                        {(Element *) scores_l, typename QKGemm::LayoutSoft(kScoresLd)},
                        0, 0, 0, 0, 0, 0, 0,
                        typename QKGemm::EpilogueVisitor::FattnSm70GqaMask{});
                    check(qk.initialize(args), "qk initialize");
                    check(qk(s), "qk run");
                }

                const half * pv_v = V_head + (int64_t) begin * v_ld;
                int pv_k = width;
                const int width_up = (width + 31) & ~31;
                if (width_up != width) {
                    const int pad_threads = 256;
                    const int pad_blocks = (rows_up * (width_up - width) + pad_threads - 1) / pad_threads;
                    fill_scores_pad_kernel<<<pad_blocks, pad_threads, 0, s>>>(
                        scores_l, kScoresLd, rows_up, width, width_up);
                    const int v_blocks = (width_up * 256 + pad_threads - 1) / pad_threads;
                    copy_v_pad_kernel<<<v_blocks, pad_threads, 0, s>>>(
                        pv_v, int(v_ld), width, width_up, vpad_l);
                    pv_v = vpad_l;
                    pv_k = width_up;
                }

                const int pv_b_ld = (width_up != width) ? 256 : int(v_ld);
                PVLauncher pv((Element *) scores_l, kScoresLd,
                              (Element *) pv_v,
                              (Element *) partial_l, rows_up, pv_k, pv_b_ld,
                              ExpRowSumTransformA::Params{qk_max_l, qk_sum_l, rows});
                pv.launch(s);

                prepare_prefix_update<<<upd_blocks, threads, 0, s>>>(
                    qk_max_l, qk_sum_l, pmax_l, psum_l,
                    oscale_l, bscale_l, rows, block == 0);
                apply_prefix_update_half2<<<pair_blocks, threads, 0, s>>>(
                    (const half *) partial_l, acc_l, oscale_l, bscale_l, rows, block == 0);
            }

            finalize_scatter_kernel<<<pack_blocks, threads, 0, s>>>(
                acc_l, psum_l, (float *) dst->data, rows, head0, gqa, d_head, d_token);

            if (lane > 0) {
                check(cudaEventRecord(done[lane], s), "record done event");
            }
        }

        if (parallel) {
            for (int lane = 1; lane < group; ++lane) {
                check(cudaStreamWaitEvent(stream, done[lane], 0), "wait done event");
                check(cudaEventDestroy(done[lane]), "destroy done event");
            }
            check(cudaEventDestroy(fork), "destroy fork event");
        }
    }
}
