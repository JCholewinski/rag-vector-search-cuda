#include "gpu/bruteforce_gpu.h"

#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>

#include <cub/cub.cuh>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace {

#define CUDA_CHECK(call)                                                                              \
    do {                                                                                              \
        cudaError_t err_ = (call);                                                                    \
        if (err_ != cudaSuccess)                                                                      \
            throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(err_) + " w " #call); \
    } while (0)

#define CUBLAS_CHECK(call)                                                                       \
    do {                                                                                         \
        cublasStatus_t st_ = (call);                                                             \
        if (st_ != CUBLAS_STATUS_SUCCESS)                                                        \
            throw std::runtime_error("cuBLAS: blad " + std::to_string(static_cast<int>(st_)) + " w " #call); \
    } while (0)

constexpr int kBlock = 256;  // wątki w bloku (8 warpów)
constexpr unsigned kFull = 0xffffffffu;

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(kFull, v, off);
    return v;
}

// Iloczyn skalarny wiersza x z wektorem s (w pamięci współdzielonej), liczony przez cały warp.
// Wynik zwraca każdy wątek warpu.
__device__ __forceinline__ float warp_dot(const float* __restrict__ x, const float* s, int d, int lane) {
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
__global__ void row_norms_kernel(const float* __restrict__ base, int n, int d, float* __restrict__ norms) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    for (int row = warp; row < n; row += nwarps) {
        const float* x = base + static_cast<size_t>(row) * d;
        float acc = 0.0f;
        for (int j = lane; j < d; j += 32) {
            float v = x[j];
            acc += v * v;
        }
        acc = warp_sum(acc);
        if (lane == 0) norms[row] = acc;
    }
}

// Własny kernel odległości: zapytanie raz wczytane do pamięci współdzielonej bloku,
// każdy warp liczy iloczyn skalarny jednego wiersza bazy (odczyty float4, redukcja przez shuffle).
__global__ void l2_dist_kernel(const float* __restrict__ base, const float* __restrict__ norms,
                               const float* __restrict__ q, float qnorm, int n, int d, float* __restrict__ dist) {
    extern __shared__ float4 smem4[];
    float* sq = reinterpret_cast<float*>(smem4);
    for (int i = threadIdx.x; i < d; i += blockDim.x) sq[i] = q[i];
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    for (int row = warp; row < n; row += nwarps) {
        float s = warp_dot(base + static_cast<size_t>(row) * d, sq, d, lane);
        if (lane == 0) dist[row] = qnorm + norms[row] - 2.0f * s;
    }
}

// Odległości z iloczynów skalarnych policzonych przez cuBLAS.
__global__ void dist_from_dots_kernel(const float* __restrict__ dots, const float* __restrict__ norms, float qnorm,
                                      int n, float* __restrict__ dist) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        dist[i] = qnorm + norms[i] - 2.0f * dots[i];
}

__global__ void iota_kernel(int32_t* out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) out[i] = i;
}

// Porządek jak na CPU: odległość, przy remisie mniejszy indeks.
__device__ __forceinline__ bool better(float a, int32_t ai, float b, int32_t bi) {
    return a < b || (a == b && ai < bi);
}

// Jeden etap selekcji top-K. Warp dostaje ciągły fragment danych; każdy wątek trzyma w rejestrach
// posortowaną listę K najlepszych ze swoich elementów, potem warp scala 32 listy w K wyników
// (K rund: minimum po warpie przez shuffle, zwycięski wątek zdejmuje głowę swojej listy).
// ids == nullptr oznacza, że identyfikatorem jest pozycja w tablicy.
template <int K>
__global__ void warp_topk_kernel(const float* __restrict__ dist, const int32_t* __restrict__ ids, int m, int nw,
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

int topk_width(int k) { return k <= 8 ? 8 : (k <= 16 ? 16 : 32); }

template <int K>
void run_topk_stages(const float* dist, int n, int max_warps, float* const cand_dist[2], int32_t* const cand_ids[2],
                     float* out_dist, int32_t* out_ids) {
    const float* in_d = dist;
    const int32_t* in_i = nullptr;
    int m = n;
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

cudaEvent_t ev(void* p) { return static_cast<cudaEvent_t>(p); }
cublasHandle_t handle(void* p) { return static_cast<cublasHandle_t>(p); }

}  // namespace

GpuInfo gpu_info() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    int mem_clock_khz = 0, bus_width = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&bus_width, cudaDevAttrGlobalMemoryBusWidth, dev));
    GpuInfo info;
    info.name = prop.name;
    info.sms = prop.multiProcessorCount;
    info.mem_gb = static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0);
    info.peak_bw_gbs = 2.0 * mem_clock_khz * 1e3 * (bus_width / 8.0) / 1e9;
    return info;
}

BruteForceGPU::BruteForceGPU(const Matrix& base, int max_k) : n_(base.n), d_(base.d), max_k_(max_k) {
    if (max_k_ < 1 || max_k_ > n_) throw std::runtime_error("BruteForceGPU: k musi byc z przedzialu 1..n");
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms_, cudaDevAttrMultiProcessorCount, dev));

    for (auto& e : events_) {
        cudaEvent_t x;
        CUDA_CHECK(cudaEventCreate(&x));
        e = x;
    }
    cublasHandle_t h;
    CUBLAS_CHECK(cublasCreate(&h));
    cublas_ = h;

    const size_t base_bytes = static_cast<size_t>(n_) * d_ * sizeof(float);
    cudaError_t err = cudaMalloc(&d_base_, base_bytes);
    if (err != cudaSuccess) {
        throw std::runtime_error("Za malo pamieci karty na baze (" + std::to_string(base_bytes >> 20) +
                                 " MB), zmniejsz --n");
    }
    CUDA_CHECK(cudaMalloc(&d_norms_, n_ * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q_, d_ * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dots_, n_ * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dist_, n_ * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sorted_dist_, n_ * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_iota_, n_ * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sorted_ids_, n_ * sizeof(int32_t)));
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, sort_tmp_bytes_, d_dist_, d_sorted_dist_, d_iota_,
                                               d_sorted_ids_, n_));
    CUDA_CHECK(cudaMalloc(&d_sort_tmp_, sort_tmp_bytes_));
    cand_cap_ = sms_ * 32 * 32;  // maks. liczba warpów w etapie selekcji razy K = 32
    for (int b = 0; b < 2; ++b) {
        CUDA_CHECK(cudaMalloc(&d_cand_dist_[b], cand_cap_ * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cand_ids_[b], cand_cap_ * sizeof(int32_t)));
    }
    CUDA_CHECK(cudaMalloc(&d_out_dist_, 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_ids_, 32 * sizeof(int32_t)));

    CUDA_CHECK(cudaEventRecord(ev(events_[0])));
    CUDA_CHECK(cudaMemcpy(d_base_, base.data.data(), base_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(ev(events_[1])));
    row_norms_kernel<<<sms_ * 8, kBlock>>>(d_base_, n_, d_, d_norms_);
    CUDA_CHECK(cudaGetLastError());
    iota_kernel<<<sms_ * 8, kBlock>>>(d_iota_, n_);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev(events_[2])));
    CUDA_CHECK(cudaEventSynchronize(ev(events_[2])));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev(events_[0]), ev(events_[1])));
    upload_ms_ = ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev(events_[1]), ev(events_[2])));
    norms_ms_ = ms;
}

BruteForceGPU::~BruteForceGPU() {
    cudaFree(d_base_);
    cudaFree(d_norms_);
    cudaFree(d_q_);
    cudaFree(d_dots_);
    cudaFree(d_dist_);
    cudaFree(d_sorted_dist_);
    cudaFree(d_iota_);
    cudaFree(d_sorted_ids_);
    cudaFree(d_sort_tmp_);
    for (int b = 0; b < 2; ++b) {
        cudaFree(d_cand_dist_[b]);
        cudaFree(d_cand_ids_[b]);
    }
    cudaFree(d_out_dist_);
    cudaFree(d_out_ids_);
    if (cublas_) cublasDestroy(handle(cublas_));
    for (auto& e : events_)
        if (e) cudaEventDestroy(ev(e));
}

void BruteForceGPU::dist_own(float qnorm) {
    const size_t smem = static_cast<size_t>(d_) * sizeof(float);
    l2_dist_kernel<<<sms_ * 8, kBlock, smem>>>(d_base_, d_norms_, d_q_, qnorm, n_, d_, d_dist_);
    CUDA_CHECK(cudaGetLastError());
}

void BruteForceGPU::dist_cublas(float qnorm) {
    // Baza w pamięci wierszami (n x d) to dla cuBLAS (kolumnowo) macierz A o wymiarach d x n.
    // Potrzebne iloczyny q.x_i to A^T q.
    const float one = 1.0f, zero = 0.0f;
    CUBLAS_CHECK(cublasSgemv(handle(cublas_), CUBLAS_OP_T, d_, n_, &one, d_base_, d_, d_q_, 1, &zero, d_dots_, 1));
    dist_from_dots_kernel<<<sms_ * 8, kBlock>>>(d_dots_, d_norms_, qnorm, n_, d_dist_);
    CUDA_CHECK(cudaGetLastError());
}

void BruteForceGPU::topk_own(int k) {
    const int max_warps = sms_ * 32;
    switch (topk_width(k)) {
        case 8: run_topk_stages<8>(d_dist_, n_, max_warps, d_cand_dist_, d_cand_ids_, d_out_dist_, d_out_ids_); break;
        case 16: run_topk_stages<16>(d_dist_, n_, max_warps, d_cand_dist_, d_cand_ids_, d_out_dist_, d_out_ids_); break;
        default: run_topk_stages<32>(d_dist_, n_, max_warps, d_cand_dist_, d_cand_ids_, d_out_dist_, d_out_ids_); break;
    }
}

void BruteForceGPU::topk_sort(int /*k*/) {
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(d_sort_tmp_, sort_tmp_bytes_, d_dist_, d_sorted_dist_, d_iota_,
                                               d_sorted_ids_, n_));
}

void BruteForceGPU::search(const float* q, int k, DistMethod dm, TopkMethod tm, int32_t* out_ids, float* out_dists,
                           GpuTimes* times) {
    if (k < 1 || k > max_k_) throw std::runtime_error("BruteForceGPU::search: zle k");
    if (tm == TopkMethod::Own && k > 32) throw std::runtime_error("Wlasna selekcja top-k obsluguje k <= 32");

    double qn = 0.0;
    for (int i = 0; i < d_; ++i) qn += static_cast<double>(q[i]) * q[i];

    CUDA_CHECK(cudaEventRecord(ev(events_[0])));
    CUDA_CHECK(cudaMemcpy(d_q_, q, d_ * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(ev(events_[1])));
    if (dm == DistMethod::Own) dist_own(static_cast<float>(qn)); else dist_cublas(static_cast<float>(qn));
    CUDA_CHECK(cudaEventRecord(ev(events_[2])));
    if (tm == TopkMethod::Own) topk_own(k); else topk_sort(k);
    CUDA_CHECK(cudaEventRecord(ev(events_[3])));
    const float* res_d = tm == TopkMethod::Own ? d_out_dist_ : d_sorted_dist_;
    const int32_t* res_i = tm == TopkMethod::Own ? d_out_ids_ : d_sorted_ids_;
    CUDA_CHECK(cudaMemcpy(out_ids, res_i, k * sizeof(int32_t), cudaMemcpyDeviceToHost));
    if (out_dists) CUDA_CHECK(cudaMemcpy(out_dists, res_d, k * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(ev(events_[4])));
    CUDA_CHECK(cudaEventSynchronize(ev(events_[4])));

    for (int i = 0; i < k; ++i)
        if (out_ids[i] == INT_MAX) out_ids[i] = -1;

    if (times) {
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev(events_[0]), ev(events_[1])));
        times->h2d_ms = ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev(events_[1]), ev(events_[2])));
        times->dist_ms = ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev(events_[2]), ev(events_[3])));
        times->topk_ms = ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev(events_[3]), ev(events_[4])));
        times->d2h_ms = ms;
    }
}

void BruteForceGPU::last_distances(std::vector<float>& out) const {
    out.resize(n_);
    CUDA_CHECK(cudaMemcpy(out.data(), d_dist_, n_ * sizeof(float), cudaMemcpyDeviceToHost));
}
