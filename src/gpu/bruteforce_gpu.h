#pragma once

// Interfejs bez typów CUDA, żeby programy w zwykłym C++ mogły go używać.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "common/io.h"

enum class DistMethod { Own, Cublas };  // własny kernel albo cublasSgemv
enum class TopkMethod { Own, Sort };    // własna selekcja częściowa albo pełne sortowanie (CUB)

// Czasy jednego zapytania [ms], mierzone zdarzeniami CUDA.
struct GpuTimes {
    double h2d_ms = 0.0;   // kopiowanie zapytania na kartę
    double dist_ms = 0.0;  // odległości do wszystkich wektorów bazy
    double topk_ms = 0.0;  // wybór k najmniejszych
    double d2h_ms = 0.0;   // kopiowanie wyniku do pamięci RAM
};

struct GpuInfo {
    std::string name;
    int sms = 0;
    double mem_gb = 0.0;
    double peak_bw_gbs = 0.0;  // teoretyczna przepustowość pamięci karty
};

GpuInfo gpu_info();

// Wyszukiwanie dokładne na GPU: baza w pamięci karty, zapytania po jednym.
class BruteForceGPU {
public:
    BruteForceGPU(const Matrix& base, int max_k);
    ~BruteForceGPU();
    BruteForceGPU(const BruteForceGPU&) = delete;
    BruteForceGPU& operator=(const BruteForceGPU&) = delete;

    void search(const float* q, int k, DistMethod dm, TopkMethod tm, int32_t* out_ids, float* out_dists,
                GpuTimes* times = nullptr);

    // Odległości z ostatniego zapytania (do sprawdzania poprawności).
    void last_distances(std::vector<float>& out) const;

    double upload_ms() const { return upload_ms_; }
    double norms_ms() const { return norms_ms_; }

private:
    void dist_own(float qnorm);
    void dist_cublas(float qnorm);
    void topk_own(int k);
    void topk_sort(int k);

    int n_ = 0;
    int d_ = 0;
    int max_k_ = 0;
    int sms_ = 0;
    double upload_ms_ = 0.0;
    double norms_ms_ = 0.0;

    float* d_base_ = nullptr;     // n x d
    float* d_norms_ = nullptr;    // n
    float* d_q_ = nullptr;        // d
    float* d_dots_ = nullptr;     // n (cuBLAS)
    float* d_dist_ = nullptr;     // n
    float* d_sorted_dist_ = nullptr;
    int32_t* d_iota_ = nullptr;
    int32_t* d_sorted_ids_ = nullptr;
    void* d_sort_tmp_ = nullptr;
    size_t sort_tmp_bytes_ = 0;
    float* d_cand_dist_[2] = {nullptr, nullptr};  // kandydaci kolejnych etapów selekcji
    int32_t* d_cand_ids_[2] = {nullptr, nullptr};
    int cand_cap_ = 0;
    float* d_out_dist_ = nullptr;  // wynik (k)
    int32_t* d_out_ids_ = nullptr;
    void* cublas_ = nullptr;   // cublasHandle_t
    void* events_[5] = {};     // cudaEvent_t
};
