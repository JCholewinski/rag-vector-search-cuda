#include "gpu/ivf_gpu.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>

#include <cub/cub.cuh>
#include <curand.h>

#include "common/timer.h"
#include "gpu/kernels.cuh"

using namespace gpu;

#define CURAND_CHECK(call)                                                                                \
    do {                                                                                                  \
        curandStatus_t st_ = (call);                                                                      \
        if (st_ != CURAND_STATUS_SUCCESS)                                                                 \
            throw std::runtime_error("cuRAND: blad " + std::to_string(static_cast<int>(st_)) + " w " #call); \
    } while (0)

namespace {

// Kopiowanie wybranych wierszy: dst[i] = src[idx[i]] (warp na wiersz).
__global__ void gather_rows_kernel(const float* __restrict__ src, const int32_t* __restrict__ idx, int m, int d,
                                   float* __restrict__ dst) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    for (int i = warp; i < m; i += nwarps) {
        const float* s = src + static_cast<size_t>(idx[i]) * d;
        float* t = dst + static_cast<size_t>(i) * d;
        for (int j = lane; j < d; j += 32) t[j] = s[j];
    }
}

__global__ void gather_floats_kernel(const float* __restrict__ src, const int32_t* __restrict__ idx, int m,
                                     float* __restrict__ dst) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < m; i += gridDim.x * blockDim.x) dst[i] = src[idx[i]];
}

// Najbliższy centroid dla wierszy kawałka. G (m x K, wierszami) zawiera iloczyny x.c z cublasSgemm.
// ||x||^2 jest stałe dla danego x, więc do argmin wystarczy ||c||^2 - 2 x.c; remis: mniejszy indeks.
__global__ void argmin_kernel(const float* __restrict__ G, const float* __restrict__ cnorms,
                              const float* __restrict__ xnorms, int row0, int m, int K, int32_t* __restrict__ assign,
                              float* __restrict__ mind) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    for (int i = warp; i < m; i += nwarps) {
        const float* g = G + static_cast<size_t>(i) * K;
        float best = CUDART_INF_F;
        int bj = INT_MAX;
        for (int j = lane; j < K; j += 32) {
            const float v = cnorms[j] - 2.0f * g[j];
            if (v < best) {  // j rośnie w obrębie wątku, więc przy remisie zostaje mniejszy
                best = v;
                bj = j;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(kFull, best, off);
            const int oj = __shfl_xor_sync(kFull, bj, off);
            if (ov < best || (ov == best && oj < bj)) {
                best = ov;
                bj = oj;
            }
        }
        if (lane == 0) {
            assign[row0 + i] = bj;
            mind[row0 + i] = xnorms[row0 + i] + best;
        }
    }
}

__global__ void count_kernel(const int32_t* __restrict__ assign, int n, int32_t* __restrict__ counts) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        atomicAdd(&counts[assign[i]], 1);
}

// Nowe centroidy jako średnie klastrów: blok na klaster, wątki po współrzędnych.
// order to indeksy wierszy posortowane według klastra (stabilnie, czyli rosnąco w klastrze, jak na CPU).
__global__ void update_centroids_kernel(const float* __restrict__ X, const int32_t* __restrict__ order,
                                        const int32_t* __restrict__ offsets, int d, float* __restrict__ cent) {
    const int j = blockIdx.x;
    const int begin = offsets[j];
    const int end = offsets[j + 1];
    if (begin == end) return;  // pusty klaster obsługuje host
    const float inv = 1.0f / static_cast<float>(end - begin);
    for (int t = threadIdx.x; t < d; t += blockDim.x) {
        float acc = 0.0f;
        for (int p = begin; p < end; ++p) acc += X[static_cast<size_t>(order[p]) * d + t];
        cent[static_cast<size_t>(j) * d + t] = acc * inv;
    }
}

// Odległości zapytania do wektorów z wybranych list. Listy są "sklejone": pozycja v należy do listy p,
// dla której lprefix[p] <= v < lprefix[p+1]. Warp na wektor, zapytanie w pamięci współdzielonej.
__global__ void ivf_scan_kernel(const float* __restrict__ vecs, const float* __restrict__ norms,
                                const int32_t* __restrict__ ids, const float* __restrict__ q, float qnorm, int d,
                                const int32_t* __restrict__ lmeta, int nprobe, int total, float* __restrict__ out_d,
                                int32_t* __restrict__ out_i) {
    extern __shared__ float4 smem4[];
    float* sq = reinterpret_cast<float*>(smem4);
    for (int i = threadIdx.x; i < d; i += blockDim.x) sq[i] = q[i];
    __syncthreads();

    const int32_t* lstart = lmeta;
    const int32_t* lprefix = lmeta + nprobe;
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    for (int v = warp; v < total; v += nwarps) {
        int lo = 0, hi = nprobe;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (lprefix[mid] <= v) lo = mid; else hi = mid;
        }
        const int pos = lstart[lo] + (v - lprefix[lo]);
        const float s = warp_dot(vecs + static_cast<size_t>(pos) * d, sq, d, lane);
        if (lane == 0) {
            out_d[v] = qnorm + norms[pos] - 2.0f * s;
            out_i[v] = ids[pos];
        }
    }
}

cudaEvent_t ev(void* p) { return static_cast<cudaEvent_t>(p); }
cublasHandle_t handle(void* p) { return static_cast<cublasHandle_t>(p); }

int bits_for(int k) {
    int b = 1;
    while ((1 << b) < k) ++b;
    return b;
}

template <typename T>
T* dalloc(size_t count) {
    T* p = nullptr;
    cudaError_t err = cudaMalloc(&p, count * sizeof(T));
    if (err != cudaSuccess) {
        throw std::runtime_error("Za malo pamieci karty (" + std::to_string((count * sizeof(T)) >> 20) +
                                 " MB): " + cudaGetErrorString(err));
    }
    return p;
}

// Bufory używane tylko w czasie budowy.
struct BuildBuffers {
    float* train_own = nullptr;
    float* keys = nullptr;
    float* keys_sorted = nullptr;
    int32_t* iota = nullptr;
    int32_t* perm = nullptr;
    float* xnorms = nullptr;
    float* bnorms = nullptr;
    int32_t* assign = nullptr;
    int32_t* assign_sorted = nullptr;
    float* mind = nullptr;
    float* G = nullptr;
    int32_t* counts = nullptr;
    int32_t* offsets = nullptr;
    float* sum = nullptr;
    void* tmp = nullptr;
    ~BuildBuffers() {
        cudaFree(train_own); cudaFree(keys); cudaFree(keys_sorted); cudaFree(iota); cudaFree(perm);
        cudaFree(xnorms); if (bnorms != xnorms) cudaFree(bnorms); cudaFree(assign); cudaFree(assign_sorted);
        cudaFree(mind); cudaFree(G); cudaFree(counts); cudaFree(offsets); cudaFree(sum); cudaFree(tmp);
    }
};

}  // namespace

IVFIndexGPU::IVFIndexGPU() {
    for (auto& e : events_) {
        cudaEvent_t x;
        CUDA_CHECK(cudaEventCreate(&x));
        e = x;
    }
    cublasHandle_t h;
    CUBLAS_CHECK(cublasCreate(&h));
    cublas_ = h;
}

IVFIndexGPU::~IVFIndexGPU() {
    release();
    if (cublas_) cublasDestroy(handle(cublas_));
    for (auto& e : events_)
        if (e) cudaEventDestroy(ev(e));
}

void IVFIndexGPU::release() {
    cudaFree(d_vecs_); cudaFree(d_norms_); cudaFree(d_ids_); cudaFree(d_cent_); cudaFree(d_cnorms_);
    cudaFree(d_q_); cudaFree(d_cdist_); cudaFree(d_cdist_sorted_); cudaFree(d_ciota_); cudaFree(d_cids_sorted_);
    cudaFree(d_csort_tmp_); cudaFree(d_lmeta_); cudaFree(d_cand_dist_); cudaFree(d_cand_ids_);
    for (int b = 0; b < 2; ++b) {
        cudaFree(d_stage_dist_[b]);
        cudaFree(d_stage_ids_[b]);
        d_stage_dist_[b] = nullptr;
        d_stage_ids_[b] = nullptr;
    }
    cudaFree(d_out_dist_); cudaFree(d_out_ids_);
    d_vecs_ = d_norms_ = d_cent_ = d_cnorms_ = d_q_ = d_cdist_ = d_cdist_sorted_ = d_cand_dist_ = d_out_dist_ = nullptr;
    d_ids_ = d_ciota_ = d_cids_sorted_ = d_lmeta_ = d_cand_ids_ = d_out_ids_ = nullptr;
    d_csort_tmp_ = nullptr;
}

IVFGpuBuildStats IVFIndexGPU::build(const Matrix& base, const IVFGpuParams& p) {
    release();
    n_ = base.n;
    d_ = base.d;
    nlist_ = p.nlist;
    sms_ = sm_count();
    if (nlist_ < 1 || nlist_ > n_) throw std::runtime_error("IVF GPU: liczba list musi byc z przedzialu 1..n");
    const int nt = (p.train_n > 0 && p.train_n < n_) ? p.train_n : n_;
    if (nlist_ > nt) throw std::runtime_error("IVF GPU: liczba list wieksza niz zbior uczacy");
    const int grid = sms_ * 8;
    const size_t row_bytes = static_cast<size_t>(d_) * sizeof(float);

    IVFGpuBuildStats st;
    BuildBuffers b;

    // Baza na kartę.
    Timer t;
    d_vecs_ = dalloc<float>(static_cast<size_t>(n_) * d_);
    CUDA_CHECK(cudaMemcpy(d_vecs_, base.data.data(), static_cast<size_t>(n_) * row_bytes, cudaMemcpyHostToDevice));
    st.upload_s = t.s();

    Timer total;
    t.reset();
    d_cent_ = dalloc<float>(static_cast<size_t>(nlist_) * d_);
    d_cnorms_ = dalloc<float>(nlist_);
    b.keys = dalloc<float>(n_);
    b.keys_sorted = dalloc<float>(n_);
    b.iota = dalloc<int32_t>(n_);
    b.perm = dalloc<int32_t>(n_);
    b.assign = dalloc<int32_t>(n_);
    b.assign_sorted = dalloc<int32_t>(n_);
    b.mind = dalloc<float>(n_);
    b.counts = dalloc<int32_t>(nlist_ + 1);
    b.offsets = dalloc<int32_t>(nlist_ + 1);
    b.sum = dalloc<float>(1);
    const int chunk = std::max(1, std::min(n_, static_cast<int>((size_t(256) << 20) / (size_t(nlist_) * sizeof(float)))));
    b.G = dalloc<float>(static_cast<size_t>(chunk) * nlist_);

    size_t tmp_bytes = 0, need = 0;
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, need, b.keys, b.keys_sorted, b.iota, b.perm, n_));
    tmp_bytes = std::max(tmp_bytes, need);
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, need, b.assign, b.assign_sorted, b.iota, b.perm, n_));
    tmp_bytes = std::max(tmp_bytes, need);
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, need, b.counts, b.offsets, nlist_ + 1));
    tmp_bytes = std::max(tmp_bytes, need);
    CUDA_CHECK(cub::DeviceReduce::Sum(nullptr, need, b.mind, b.sum, n_));
    tmp_bytes = std::max(tmp_bytes, need);
    b.tmp = dalloc<char>(tmp_bytes);

    iota_kernel<<<grid, kBlock>>>(b.iota, n_);
    CUDA_CHECK(cudaGetLastError());

    curandGenerator_t gen;
    CURAND_CHECK(curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT));
    CURAND_CHECK(curandSetPseudoRandomGeneratorSeed(gen, p.seed));

    // Losowa permutacja m indeksów: losowe klucze z cuRAND posortowane razem z 0..m-1.
    auto random_perm = [&](int m) {
        CURAND_CHECK(curandGenerateUniform(gen, b.keys, m));
        size_t bytes = tmp_bytes;
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(b.tmp, bytes, b.keys, b.keys_sorted, b.iota, b.perm, m));
    };

    // Zbiór uczący: cała baza albo losowa próbka nt wektorów.
    const float* d_train = d_vecs_;
    if (nt < n_) {
        random_perm(n_);
        b.train_own = dalloc<float>(static_cast<size_t>(nt) * d_);
        gather_rows_kernel<<<grid, kBlock>>>(d_vecs_, b.perm, nt, d_, b.train_own);
        CUDA_CHECK(cudaGetLastError());
        d_train = b.train_own;
    }
    // Start: nlist różnych losowych wektorów zbioru uczącego.
    random_perm(nt);
    gather_rows_kernel<<<grid, kBlock>>>(d_train, b.perm, nlist_, d_, d_cent_);
    CUDA_CHECK(cudaGetLastError());
    CURAND_CHECK(curandDestroyGenerator(gen));

    b.xnorms = dalloc<float>(nt);
    row_norms_kernel<<<grid, kBlock>>>(d_train, nt, d_, b.xnorms);
    CUDA_CHECK(cudaGetLastError());

    const float one = 1.0f, zero = 0.0f;
    auto assign_all = [&](const float* X, int m, const float* xnorms) {
        row_norms_kernel<<<grid, kBlock>>>(d_cent_, nlist_, d_, d_cnorms_);
        CUDA_CHECK(cudaGetLastError());
        for (int r0 = 0; r0 < m; r0 += chunk) {
            const int mc = std::min(chunk, m - r0);
            // G (mc x nlist, wierszami) = X_kawałek * C^T; dla cuBLAS (kolumnowo) to C^T X o wymiarach nlist x mc.
            CUBLAS_CHECK(cublasSgemm(handle(cublas_), CUBLAS_OP_T, CUBLAS_OP_N, nlist_, mc, d_, &one, d_cent_, d_,
                                     X + static_cast<size_t>(r0) * d_, d_, &zero, b.G, nlist_));
            argmin_kernel<<<grid, kBlock>>>(b.G, d_cnorms_, xnorms, r0, mc, nlist_, b.assign, b.mind);
            CUDA_CHECK(cudaGetLastError());
        }
    };
    auto group = [&](int m) {
        size_t bytes = tmp_bytes;
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(b.tmp, bytes, b.assign, b.assign_sorted, b.iota, b.perm, m, 0,
                                                   bits_for(nlist_)));
        CUDA_CHECK(cudaMemset(b.counts, 0, (nlist_ + 1) * sizeof(int32_t)));
        count_kernel<<<grid, kBlock>>>(b.assign, m, b.counts);
        CUDA_CHECK(cudaGetLastError());
        bytes = tmp_bytes;
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(b.tmp, bytes, b.counts, b.offsets, nlist_ + 1));
    };

    std::mt19937_64 rng(p.seed + 7);
    std::uniform_int_distribution<int> any_row(0, nt - 1);
    offsets_.resize(nlist_ + 1);

    for (int it = 0; it < p.iters; ++it) {
        Timer ta;
        assign_all(d_train, nt, b.xnorms);
        size_t bytes = tmp_bytes;
        CUDA_CHECK(cub::DeviceReduce::Sum(b.tmp, bytes, b.mind, b.sum, nt));
        float inertia = 0.0f;
        CUDA_CHECK(cudaMemcpy(&inertia, b.sum, sizeof(float), cudaMemcpyDeviceToHost));
        st.kmeans_assign_s += ta.s();
        st.inertia.push_back(inertia);

        Timer tu;
        group(nt);
        update_centroids_kernel<<<nlist_, kBlock>>>(d_train, b.perm, b.offsets, d_, d_cent_);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(offsets_.data(), b.offsets, (nlist_ + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        int reseeds = 0;
        for (int j = 0; j < nlist_; ++j) {
            if (offsets_[j] == offsets_[j + 1]) {
                const int r = any_row(rng);
                CUDA_CHECK(cudaMemcpy(d_cent_ + static_cast<size_t>(j) * d_, d_train + static_cast<size_t>(r) * d_,
                                      row_bytes, cudaMemcpyDeviceToDevice));
                ++reseeds;
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        st.kmeans_update_s += tu.s();
        st.empty_reseeds += reseeds;
        if (p.verbose) {
            std::printf("  iteracja %2d: inertia = %.6f, puste klastry = %d\n", it + 1, inertia, reseeds);
            std::fflush(stdout);
        }
    }
    st.train_s = t.s();

    // Końcowe przypisanie całej bazy i porządek list.
    t.reset();
    if (nt == n_) {
        b.bnorms = b.xnorms;
    } else {
        b.bnorms = dalloc<float>(n_);
        row_norms_kernel<<<grid, kBlock>>>(d_vecs_, n_, d_, b.bnorms);
        CUDA_CHECK(cudaGetLastError());
    }
    assign_all(d_vecs_, n_, b.bnorms);
    group(n_);
    CUDA_CHECK(cudaMemcpy(offsets_.data(), b.offsets, (nlist_ + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());
    st.assign_s = t.s();

    // Listy w ciągłej pamięci. Druga kopia bazy (3 GB) nie zmieściłaby się na karcie obok pierwszej,
    // więc wektory układamy w RAM według porządku policzonego na GPU i nadpisujemy nimi bazę na karcie.
    t.reset();
    d_ids_ = b.perm;  // indeksy wektorów posortowane według listy
    b.perm = nullptr;
    d_norms_ = dalloc<float>(n_);
    gather_floats_kernel<<<grid, kBlock>>>(b.bnorms, d_ids_, n_, d_norms_);
    CUDA_CHECK(cudaGetLastError());
    std::vector<int32_t> ids(n_);
    CUDA_CHECK(cudaMemcpy(ids.data(), d_ids_, n_ * sizeof(int32_t), cudaMemcpyDeviceToHost));
    const int stage_rows = 16384;
    float* staging = nullptr;
    CUDA_CHECK(cudaMallocHost(&staging, static_cast<size_t>(stage_rows) * row_bytes));
    for (int pos0 = 0; pos0 < n_; pos0 += stage_rows) {
        const int rows = std::min(stage_rows, n_ - pos0);
        for (int r = 0; r < rows; ++r)
            std::memcpy(staging + static_cast<size_t>(r) * d_, base.row(ids[pos0 + r]), row_bytes);
        CUDA_CHECK(cudaMemcpy(d_vecs_ + static_cast<size_t>(pos0) * d_, staging, static_cast<size_t>(rows) * row_bytes,
                              cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaFreeHost(staging));
    row_norms_kernel<<<grid, kBlock>>>(d_cent_, nlist_, d_, d_cnorms_);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    st.lists_s = t.s();
    st.total_s = total.s();

    // Bufory wyszukiwania.
    d_q_ = dalloc<float>(d_);
    d_cdist_ = dalloc<float>(nlist_);
    d_cdist_sorted_ = dalloc<float>(nlist_);
    d_ciota_ = dalloc<int32_t>(nlist_);
    d_cids_sorted_ = dalloc<int32_t>(nlist_);
    iota_kernel<<<grid, kBlock>>>(d_ciota_, nlist_);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, csort_tmp_bytes_, d_cdist_, d_cdist_sorted_, d_ciota_,
                                               d_cids_sorted_, nlist_));
    d_csort_tmp_ = dalloc<char>(csort_tmp_bytes_);
    d_lmeta_ = dalloc<int32_t>(2 * nlist_ + 1);
    d_cand_dist_ = dalloc<float>(n_);
    d_cand_ids_ = dalloc<int32_t>(n_);
    const int cap = topk_candidate_capacity(sms_ * 32);
    for (int k = 0; k < 2; ++k) {
        d_stage_dist_[k] = dalloc<float>(cap);
        d_stage_ids_[k] = dalloc<int32_t>(cap);
    }
    d_out_dist_ = dalloc<float>(32);
    d_out_ids_ = dalloc<int32_t>(32);
    h_probe_.resize(nlist_);
    h_lmeta_.resize(2 * nlist_ + 1);
    CUDA_CHECK(cudaDeviceSynchronize());
    return st;
}

void IVFIndexGPU::search(const float* q, int k, int nprobe, int32_t* out_ids, float* out_dists, IVFGpuTimes* times) {
    if (k < 1 || k > 32) throw std::runtime_error("IVF GPU: k musi byc z przedzialu 1..32");
    nprobe = std::max(1, std::min(nprobe, nlist_));
    double qn = 0.0;
    for (int i = 0; i < d_; ++i) qn += static_cast<double>(q[i]) * q[i];
    const size_t smem = static_cast<size_t>(d_) * sizeof(float);

    CUDA_CHECK(cudaEventRecord(ev(events_[0])));
    CUDA_CHECK(cudaMemcpy(d_q_, q, d_ * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(ev(events_[1])));

    // 1. Odległości do centroidów i wybór nprobe najbliższych list.
    const int cgrid = std::max(1, std::min(sms_ * 8, (nlist_ + 7) / 8));
    l2_dist_kernel<<<cgrid, kBlock, smem>>>(d_cent_, d_cnorms_, d_q_, static_cast<float>(qn), nlist_, d_, d_cdist_);
    CUDA_CHECK(cudaGetLastError());
    size_t bytes = csort_tmp_bytes_;
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(d_csort_tmp_, bytes, d_cdist_, d_cdist_sorted_, d_ciota_,
                                               d_cids_sorted_, nlist_));
    CUDA_CHECK(cudaMemcpy(h_probe_.data(), d_cids_sorted_, nprobe * sizeof(int32_t), cudaMemcpyDeviceToHost));
    int total = 0;
    for (int pidx = 0; pidx < nprobe; ++pidx) {
        const int j = h_probe_[pidx];
        h_lmeta_[pidx] = offsets_[j];
        h_lmeta_[nprobe + pidx] = total;
        total += offsets_[j + 1] - offsets_[j];
    }
    h_lmeta_[2 * nprobe] = total;
    CUDA_CHECK(cudaMemcpy(d_lmeta_, h_lmeta_.data(), (2 * nprobe + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(ev(events_[2])));

    // 2. Dokładne odległości do wektorów z wybranych list.
    if (total > 0) {
        const int sgrid = std::max(1, std::min(sms_ * 8, (total + 7) / 8));
        ivf_scan_kernel<<<sgrid, kBlock, smem>>>(d_vecs_, d_norms_, d_ids_, d_q_, static_cast<float>(qn), d_, d_lmeta_,
                                                 nprobe, total, d_cand_dist_, d_cand_ids_);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaEventRecord(ev(events_[3])));

    // 3. k najmniejszych.
    if (total > 0) run_topk(k, d_cand_dist_, d_cand_ids_, total, sms_ * 32, d_stage_dist_, d_stage_ids_, d_out_dist_,
                            d_out_ids_);
    CUDA_CHECK(cudaEventRecord(ev(events_[4])));
    if (total > 0) {
        CUDA_CHECK(cudaMemcpy(out_ids, d_out_ids_, k * sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (out_dists) CUDA_CHECK(cudaMemcpy(out_dists, d_out_dist_, k * sizeof(float), cudaMemcpyDeviceToHost));
    } else {
        for (int i = 0; i < k; ++i) out_ids[i] = INT_MAX;
    }
    CUDA_CHECK(cudaEventRecord(ev(events_[5])));
    CUDA_CHECK(cudaEventSynchronize(ev(events_[5])));
    for (int i = 0; i < k; ++i) {
        if (out_ids[i] == INT_MAX) {
            out_ids[i] = -1;
            if (out_dists) out_dists[i] = 0.0f;
        }
    }

    if (times) {
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev(events_[0]), ev(events_[1])));
        times->h2d_ms = ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev(events_[1]), ev(events_[2])));
        times->probe_ms = ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev(events_[2]), ev(events_[3])));
        times->scan_ms = ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev(events_[3]), ev(events_[4])));
        times->topk_ms = ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev(events_[4]), ev(events_[5])));
        times->d2h_ms = ms;
    }
}
