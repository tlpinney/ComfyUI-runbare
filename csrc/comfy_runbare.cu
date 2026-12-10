// csrc/comfy_runbare.cu — Standard CUDA C++ FP8 Tensor Core + fused RMSNorm/AdaLN backend
// for ComfyUI-runbare (MIT OR Apache-2.0, https://runbare.dev).
//
// Build locally for your GPU architecture:
//   ./build.sh
// or manually:
//   nvcc -O3 -arch=native --shared -Xcompiler -fPIC csrc/comfy_runbare.cu -lcublasLt -o libcomfy_runbare.so

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublasLt.h>
#include <stdint.h>
#include <math.h>
#include <unordered_map>

static __device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__global__ void k_rmsnorm_bf16_vec8(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16*       __restrict__ Y,
    int D, float eps)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid  = tid >> 5;

    const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)row * D);
    const uint4* wp = reinterpret_cast<const uint4*>(W);
    uint4*       yp = reinterpret_cast<uint4*>(Y + (size_t)row * D);
    int d8 = D >> 3;

    float ss = 0.0f;
    for (int i = tid; i < d8; i += 256) {
        uint4 v = __ldg(xp + i);
        __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
        }
    }
    ss = warp_sum(ss);
    __shared__ float sWarp[8];
    if (lane == 0) sWarp[wid] = ss;
    __syncthreads();

    if (wid == 0) {
        float tot = warp_sum((lane < 8) ? sWarp[lane] : 0.0f);
        if (lane == 0) sWarp[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float inv = sWarp[0];

    for (int i = tid; i < d8; i += 256) {
        uint4 xv = __ldg(xp + i);
        uint4 wv = __ldg(wp + i);
        __nv_bfloat162* xb = reinterpret_cast<__nv_bfloat162*>(&xv);
        __nv_bfloat162* wb = reinterpret_cast<__nv_bfloat162*>(&wv);
        uint4 outv;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&outv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xb[j]);
            float2 wf = __bfloat1622float2(wb[j]);
            ob[j] = __floats2bfloat162_rn(xf.x * inv * wf.x, xf.y * inv * wf.y);
        }
        yp[i] = outv;
    }
}

__global__ void k_adaln_mod_bf16_vec8(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ scale,
    const __nv_bfloat16* __restrict__ shift,
    __nv_bfloat16*       __restrict__ Y,
    int D, float eps)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid  = tid >> 5;

    const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)row * D);
    const uint4* sp = reinterpret_cast<const uint4*>(scale);
    const uint4* hp = reinterpret_cast<const uint4*>(shift);
    uint4*       yp = reinterpret_cast<uint4*>(Y + (size_t)row * D);
    int d8 = D >> 3;

    float sum = 0.0f, sum2 = 0.0f;
    for (int i = tid; i < d8; i += 256) {
        uint4 v = __ldg(xp + i);
        __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            sum  += f.x + f.y;
            sum2 = fmaf(f.x, f.x, fmaf(f.y, f.y, sum2));
        }
    }
    sum  = warp_sum(sum);
    sum2 = warp_sum(sum2);
    __shared__ float sM[8], sV[8];
    if (lane == 0) { sM[wid] = sum; sV[wid] = sum2; }
    __syncthreads();

    if (wid == 0) {
        float tM = warp_sum((lane < 8) ? sM[lane] : 0.0f) / (float)D;
        float tV = warp_sum((lane < 8) ? sV[lane] : 0.0f) / (float)D - tM * tM;
        if (lane == 0) { sM[0] = tM; sV[0] = rsqrtf(fmaxf(tV, 0.0f) + eps); }
    }
    __syncthreads();
    float mean = sM[0], inv = sV[0];

    for (int i = tid; i < d8; i += 256) {
        uint4 xv = __ldg(xp + i);
        uint4 sv = __ldg(sp + i);
        uint4 hv = __ldg(hp + i);
        __nv_bfloat162* xb = reinterpret_cast<__nv_bfloat162*>(&xv);
        __nv_bfloat162* sb = reinterpret_cast<__nv_bfloat162*>(&sv);
        __nv_bfloat162* hb = reinterpret_cast<__nv_bfloat162*>(&hv);
        uint4 outv;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&outv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xb[j]);
            float2 sf = __bfloat1622float2(sb[j]);
            float2 hf = __bfloat1622float2(hb[j]);
            float y0 = (xf.x - mean) * inv * (1.0f + sf.x) + hf.x;
            float y1 = (xf.y - mean) * inv * (1.0f + sf.y) + hf.y;
            ob[j] = __floats2bfloat162_rn(y0, y1);
        }
        yp[i] = outv;
    }
}

__global__ void k_bf16_to_fp8_e4m3_vec8(
    const __nv_bfloat16* __restrict__ X,
    __nv_fp8_e4m3*       __restrict__ Q,
    float inv_scale,
    size_t n8)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n8) return;
    uint4 xv = __ldg(reinterpret_cast<const uint4*>(X) + idx);
    __nv_bfloat162* xb = reinterpret_cast<__nv_bfloat162*>(&xv);
    uint2 out;
    __nv_fp8_e4m3* qb = reinterpret_cast<__nv_fp8_e4m3*>(&out);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(xb[j]);
        qb[2 * j + 0] = __nv_fp8_e4m3(f.x * inv_scale);
        qb[2 * j + 1] = __nv_fp8_e4m3(f.y * inv_scale);
    }
    reinterpret_cast<uint2*>(Q)[idx] = out;
}

struct LtFp8Plan {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
    cublasLtMatmulAlgo_t algo;
    bool valid = false;
};

static cublasLtHandle_t g_lt = nullptr;
static void*  g_ws = nullptr;
static size_t g_wsBytes = 32ULL * 1024 * 1024;
static __nv_fp8_e4m3* g_xFp8 = nullptr;
static size_t g_xFp8Cap = 0;
static std::unordered_map<uint64_t, LtFp8Plan> g_plans;

static void ensure_lt() {
    if (!g_lt) {
        cublasLtCreate(&g_lt);
        cudaMalloc(&g_ws, g_wsBytes);
    }
}

static LtFp8Plan& get_fp8_plan(int M, int N, int K, const float* d_scaleW, const float* d_scaleX) {
    uint64_t key = ((uint64_t)(uint32_t)M << 36) ^ ((uint64_t)(uint32_t)N << 18) ^ (uint64_t)(uint32_t)K;
    auto it = g_plans.find(key);
    if (it != g_plans.end()) {
        cublasLtMatmulDescSetAttribute(it->second.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scaleW, sizeof(d_scaleW));
        cublasLtMatmulDescSetAttribute(it->second.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scaleX, sizeof(d_scaleX));
        return it->second;
    }

    LtFp8Plan p;
    cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opA = CUBLAS_OP_T;
    cublasOperation_t opB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scaleW, sizeof(d_scaleW));
    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scaleX, sizeof(d_scaleX));

    cublasLtMatrixLayoutCreate(&p.layA, CUDA_R_8F_E4M3, K, N, K);
    cublasLtMatrixLayoutCreate(&p.layB, CUDA_R_8F_E4M3, K, M, K);
    cublasLtMatrixLayoutCreate(&p.layC, CUDA_R_16BF, N, M, N);

    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &g_wsBytes, sizeof(g_wsBytes));

    cublasLtMatmulHeuristicResult_t heur;
    int returned = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(g_lt, p.desc, p.layA, p.layB, p.layC, p.layC, pref, 1, &heur, &returned);
    cublasLtMatmulPreferenceDestroy(pref);
    if (st == CUBLAS_STATUS_SUCCESS && returned > 0) {
        p.algo = heur.algo;
        p.valid = true;
    }
    auto [ins, _] = g_plans.emplace(key, p);
    return ins->second;
}

extern "C" {

void runbare_rmsnorm_bf16(const void* x, const void* w, void* y, int M, int D, float eps, void* stream) {
    k_rmsnorm_bf16_vec8<<<M, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)y, D, eps);
}

void runbare_adaln_bf16(const void* x, const void* scale, const void* shift, void* y, int M, int D, float eps, void* stream) {
    k_adaln_mod_bf16_vec8<<<M, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)scale, (const __nv_bfloat16*)shift, (__nv_bfloat16*)y, D, eps);
}

int runbare_fp8_linear_bf16(
    const void* x_bf16,
    const void* w_fp8,
    const float* d_scale_x,
    const float* d_scale_w,
    float inv_scale_x,
    void* y_bf16,
    int M, int N, int K,
    void* stream)
{
    ensure_lt();
    size_t elems = (size_t)M * K;
    if (elems > g_xFp8Cap) {
        if (g_xFp8) cudaFree(g_xFp8);
        cudaMalloc(&g_xFp8, elems * sizeof(__nv_fp8_e4m3));
        g_xFp8Cap = elems;
    }
    size_t n8 = elems >> 3;
    int blocks = (int)((n8 + 255) >> 8);
    k_bf16_to_fp8_e4m3_vec8<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x_bf16, g_xFp8, inv_scale_x, n8);

    LtFp8Plan& p = get_fp8_plan(M, N, K, d_scale_w, d_scale_x);
    if (!p.valid) return -1;

    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(
        g_lt, p.desc, &alpha,
        w_fp8, p.layA,
        g_xFp8, p.layB,
        &beta,
        y_bf16, p.layC,
        y_bf16, p.layC,
        &p.algo, g_ws, g_wsBytes, (cudaStream_t)stream);
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (int)st;
}

} // extern "C"
