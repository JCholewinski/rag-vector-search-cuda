#pragma once

// Kernele i narzędzia wspólne dla brute-force i IVF na GPU.

#include <climits>
#include <cstdint>
#include <stdexcept>
#include <string>

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#define CUDA_CHECK(call)                                                                              \
    do {                                                                                              \
        cudaError_t err_ = (call);                                                                    \
        if (err_ != cudaSuccess)                                                                      \
            throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(err_) + " w " #call); \
    } while (0)

#define CUBLAS_CHECK(call)                                                                                \
    do {                                                                                                  \
        cublasStatus_t st_ = (call);                                                                      \
        if (st_ != CUBLAS_STATUS_SUCCESS)                                                                 \
            throw std::runtime_error("cuBLAS: blad " + std::to_string(static_cast<int>(st_)) + " w " #call); \
    } while (0)

// Kernele są static: każdy plik .cu dostaje własną kopię (bez konfliktu przy linkowaniu).
// Nie używamy tu anonimowej przestrzeni nazw, bo nvcc + MSVC myli ją wtedy z tą z pliku .cu.
namespace gpu {

static constexpr int kBlock = 256;  // wątki w bloku (8 warpów)
static constexpr unsigned kFull = 0xffffffffu;

static __device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(kFull, v, off);
    return v;
}

// Iloczyn skalarny wiersza x z wektorem s (w pamięci współdzielonej), liczony przez cały warp.
// Wynik zwraca każdy wątek warpu.
static __device__ __forceinline__ float warp_dot(const float* __restrict__ x, const float* s, int d, int lane) {
    float acc = 0.0f;
    if ((d & 3) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* s4 = reinterpret_cast<const float4*>(s);
        for (int j = lane; j < d / 4; j += 32) {
            float4 a = __ldg(x4 + j);
            float4 b = s4[j];
            acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    } else {
        for (int j = lane; j < d; j += 32) acc += __ldg(x + j) * s[j];
    }
    return warp_sum(acc);
}

// Kwadraty norm wierszy: jeden warp na wiersz.
static __global__ void row_norms_kernel(const float* __restrict__ rows, int n, int d, float* __restrict__ norms) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    for (int row = warp; row < n; row += nwarps) {
        const float* x = rows + static_cast<size_t>(row) * d;
        float acc = 0.0f;
        for (int j = lane; j < d; j += 32) {
            float v = x[j];
            acc += v * v;
        }
        acc = warp_sum(acc);
        if (lane == 0) norms[row] = acc;
    }
}

// Odległości zapytania do wszystkich wierszy: zapytanie raz wczytane do pamięci współdzielonej bloku,
// każdy warp liczy iloczyn skalarny jednego wiersza (odczyty float4, redukcja przez shuffle).
// Pamięć współdzielona: d * sizeof(float).
static __global__ void l2_dist_kernel(const float* __restrict__ rows, const float* __restrict__ norms,
                               const float* __restrict__ q, float qnorm, int n, int d, float* __restrict__ dist) {
    extern __shared__ float4 smem4[];
    float* sq = reinterpret_cast<float*>(smem4);
    for (int i = threadIdx.x; i < d; i += blockDim.x) sq[i] = q[i];
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    for (int row = warp; row < n; row += nwarps) {
        float s = warp_dot(rows + static_cast<size_t>(row) * d, sq, d, lane);
        if (lane == 0) dist[row] = qnorm + norms[row] - 2.0f * s;
    }
}

static __global__ void iota_kernel(int32_t* out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) out[i] = i;
}

// Porządek jak na CPU: odległość, przy remisie mniejszy indeks.
static __device__ __forceinline__ bool better(float a, int32_t ai, float b, int32_t bi) {
    return a < b || (a == b && ai < bi);
}

// Jeden etap selekcji top-K. Warp dostaje ciągły fragment danych; każdy wątek trzyma w rejestrach
// posortowaną listę K najlepszych ze swoich elementów, potem warp scala 32 listy w K wyników
// (K rund: minimum po warpie przez shuffle, zwycięski wątek zdejmuje głowę swojej listy).
// ids == nullptr oznacza, że identyfikatorem jest pozycja w tablicy. Puste miejsca: (inf, INT_MAX).
template <int K>
static __global__ void warp_topk_kernel(const float* __restrict__ dist, const int32_t* __restrict__ ids, int m, int nw,
                                 float* __restrict__ out_dist, int32_t* __restrict__ out_ids) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp >= nw) return;  // cały warp wychodzi razem

    const int begin = static_cast<int>(static_cast<long long>(m) * warp / nw);
    const int end = static_cast<int>(static_cast<long long>(m) * (warp + 1) / nw);

    float bd[K];
    int32_t bi[K];
#pragma unroll
    for (int j = 0; j < K; ++j) {
        bd[j] = CUDART_INF_F;
        bi[j] = INT_MAX;
    }

    for (int p = begin + lane; p < end; p += 32) {
        const float v = dist[p];
        const int32_t id = ids ? ids[p] : p;
        if (better(v, id, bd[K - 1], bi[K - 1])) {
            bd[K - 1] = v;
            bi[K - 1] = id;
#pragma unroll
            for (int j = K - 1; j > 0; --j) {
                if (better(bd[j], bi[j], bd[j - 1], bi[j - 1])) {
                    float tv = bd[j]; bd[j] = bd[j - 1]; bd[j - 1] = tv;
                    int32_t ti = bi[j]; bi[j] = bi[j - 1]; bi[j - 1] = ti;
                }
            }
        }
    }

    for (int r = 0; r < K; ++r) {
        float v = bd[0];
        int32_t id = bi[0];
        int src = lane;
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(kFull, v, off);
            const int32_t oid = __shfl_xor_sync(kFull, id, off);
            const int osrc = __shfl_xor_sync(kFull, src, off);
            if (better(ov, oid, v, id) || (ov == v && oid == id && osrc < src)) {
                v = ov;
                id = oid;
                src = osrc;
            }
        }
        if (lane == 0) {
            out_dist[warp * K + r] = v;
            out_ids[warp * K + r] = id;
        }
        if (lane == src) {
#pragma unroll
            for (int j = 0; j < K - 1; ++j) {
                bd[j] = bd[j + 1];
                bi[j] = bi[j + 1];
            }
            bd[K - 1] = CUDART_INF_F;
            bi[K - 1] = INT_MAX;
        }
    }
}

static inline int topk_width(int k) { return k <= 8 ? 8 : (k <= 16 ? 16 : 32); }

// Bufory pośrednie selekcji: 2 x max_warps * 32 elementów.
static inline int topk_candidate_capacity(int max_warps) { return max_warps * 32; }

// Wielostopniowa selekcja: każdy etap zmniejsza liczbę kandydatów ok. 32/K razy, aż zostanie jeden warp.
// Wynik (K najlepszych, posortowanych) trafia do out_dist/out_ids.
template <int K>
static void run_topk_stages(const float* dist, const int32_t* ids, int m, int max_warps, float* const cand_dist[2],
                     int32_t* const cand_ids[2], float* out_dist, int32_t* out_ids) {
    const float* in_d = dist;
    const int32_t* in_i = ids;
    int buf = 0;
    while (true) {
        int nw = (m + 1023) / 1024;  // ok. 32 elementy na wątek
        if (nw < 1) nw = 1;
        if (nw > max_warps) nw = max_warps;
        float* od = nw == 1 ? out_dist : cand_dist[buf];
        int32_t* oi = nw == 1 ? out_ids : cand_ids[buf];
        const int blocks = (nw * 32 + kBlock - 1) / kBlock;
        warp_topk_kernel<K><<<blocks, kBlock>>>(in_d, in_i, m, nw, od, oi);
        CUDA_CHECK(cudaGetLastError());
        if (nw == 1) break;
        in_d = od;
        in_i = oi;
        m = nw * K;
        buf ^= 1;
    }
}

static inline void run_topk(int k, const float* dist, const int32_t* ids, int m, int max_warps, float* const cand_dist[2],
                     int32_t* const cand_ids[2], float* out_dist, int32_t* out_ids) {
    switch (topk_width(k)) {
        case 8: run_topk_stages<8>(dist, ids, m, max_warps, cand_dist, cand_ids, out_dist, out_ids); break;
        case 16: run_topk_stages<16>(dist, ids, m, max_warps, cand_dist, cand_ids, out_dist, out_ids); break;
        default: run_topk_stages<32>(dist, ids, m, max_warps, cand_dist, cand_ids, out_dist, out_ids); break;
    }
}

static inline int sm_count() {
    int dev = 0, sms = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    return sms;
}

}  // namespace gpu
