#pragma once

// Interfejs bez typów CUDA, żeby programy w zwykłym C++ mogły go używać.

#include <cstdint>
#include <vector>

#include "common/io.h"

struct IVFGpuParams {
    int nlist = 1024;      // liczba klastrów (list odwróconych)
    int iters = 20;        // iteracje k-średnich
    int train_n = 0;       // ile wektorów do uczenia k-średnich; 0 = cała baza
    unsigned long long seed = 1234;
    bool verbose = true;
};

struct IVFGpuBuildStats {
    double upload_s = 0.0;        // kopiowanie bazy na kartę (osobno, CPU tego nie robi)
    double train_s = 0.0;         // k-średnie razem
    double kmeans_assign_s = 0.0; // część train_s: przypisania (cublasSgemm + argmin)
    double kmeans_update_s = 0.0; // część train_s: aktualizacje centroidów
    double assign_s = 0.0;        // przypisanie całej bazy do końcowych centroidów
    double lists_s = 0.0;         // ułożenie wektorów listami (porządek z GPU, kopiowanie przez RAM)
    double total_s = 0.0;         // budowa bez upload_s
    std::vector<double> inertia;
    int empty_reseeds = 0;
};

// Czasy jednego zapytania [ms], mierzone zdarzeniami CUDA.
struct IVFGpuTimes {
    double h2d_ms = 0.0;    // zapytanie na kartę
    double probe_ms = 0.0;  // odległości do centroidów i wybór nprobe list
    double scan_ms = 0.0;   // odległości do wektorów z wybranych list
    double topk_ms = 0.0;   // wybór k najmniejszych
    double d2h_ms = 0.0;    // wynik do RAM
};

class IVFIndexGPU {
public:
    IVFIndexGPU();
    ~IVFIndexGPU();
    IVFIndexGPU(const IVFIndexGPU&) = delete;
    IVFIndexGPU& operator=(const IVFIndexGPU&) = delete;

    IVFGpuBuildStats build(const Matrix& base, const IVFGpuParams& p);

    // Jedno zapytanie; k <= 32.
    void search(const float* q, int k, int nprobe, int32_t* out_ids, float* out_dists, IVFGpuTimes* times = nullptr);

    int nlist() const { return nlist_; }
    int list_size(int j) const { return offsets_[j + 1] - offsets_[j]; }

private:
    void release();

    int n_ = 0, d_ = 0, nlist_ = 0, sms_ = 0;
    std::vector<int32_t> offsets_;  // nlist + 1, kopia w RAM
    std::vector<int32_t> h_probe_;  // wybrane listy (RAM)
    std::vector<int32_t> h_lmeta_;  // początki i sumy prefiksowe wybranych list (RAM)

    float* d_vecs_ = nullptr;      // baza; po budowie ułożona listami
    float* d_norms_ = nullptr;     // normy w kolejności list
    int32_t* d_ids_ = nullptr;     // oryginalny indeks wektora na każdej pozycji
    float* d_cent_ = nullptr;      // centroidy nlist x d
    float* d_cnorms_ = nullptr;
    float* d_q_ = nullptr;
    float* d_cdist_ = nullptr, *d_cdist_sorted_ = nullptr;
    int32_t* d_ciota_ = nullptr, *d_cids_sorted_ = nullptr;
    void* d_csort_tmp_ = nullptr;
    size_t csort_tmp_bytes_ = 0;
    int32_t* d_lmeta_ = nullptr;   // [0, nprobe): początki list, [nprobe, 2*nprobe+1): sumy prefiksowe
    float* d_cand_dist_ = nullptr; // odległości kandydatów (do n)
    int32_t* d_cand_ids_ = nullptr;
    float* d_stage_dist_[2] = {nullptr, nullptr};
    int32_t* d_stage_ids_[2] = {nullptr, nullptr};
    float* d_out_dist_ = nullptr;
    int32_t* d_out_ids_ = nullptr;
    void* cublas_ = nullptr;
    void* events_[6] = {};
};
