#include "gpu/bruteforce_gpu.h"

#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>

#include <cub/cub.cuh>

#include "gpu/kernels.cuh"

using namespace gpu;

namespace {

// Odległości z iloczynów skalarnych policzonych przez cuBLAS.
__global__ void dist_from_dots_kernel(const float* __restrict__ dots, const float* __restrict__ norms, float qnorm,
                                      int n, float* __restrict__ dist) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        dist[i] = qnorm + norms[i] - 2.0f * dots[i];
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
    cand_cap_ = topk_candidate_capacity(sms_ * 32);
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
    run_topk(k, d_dist_, nullptr, n_, sms_ * 32, d_cand_dist_, d_cand_ids_, d_out_dist_, d_out_ids_);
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
