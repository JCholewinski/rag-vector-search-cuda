#pragma once

#include <cstdint>
#include <vector>

#include "common/io.h"

struct IVFParams {
    int nlist = 1024;      // liczba klastrów (list odwróconych)
    int iters = 20;        // iteracje k-średnich
    int train_n = 0;       // ile wektorów do uczenia k-średnich; 0 = cała baza
    uint64_t seed = 1234;
    bool verbose = true;
};

struct IVFBuildStats {
    double train_s = 0.0;   // k-średnie
    double assign_s = 0.0;  // przypisanie wszystkich wektorów bazy do końcowych centroidów
    double lists_s = 0.0;   // ułożenie wektorów w listach
    double total_s = 0.0;
    double kmeans_assign_s = 0.0;  // część train_s: kroki przypisania
    double kmeans_update_s = 0.0;  // część train_s: aktualizacje centroidów
    std::vector<double> inertia;
    int empty_reseeds = 0;
};

// Indeks IVF na CPU: centroidy z k-średnich i wektory bazy ułożone listami w ciągłej pamięci.
class IVFIndexCPU {
public:
    IVFBuildStats build(const Matrix& base, const IVFParams& p);

    // Jedno zapytanie: nprobe najbliższych centroidów, potem dokładne przeszukanie ich list.
    void search(const float* q, int k, int nprobe, int32_t* out_ids, float* out_dists) const;

    int nlist() const { return centroids_.n; }
    int list_size(int j) const { return offsets_[j + 1] - offsets_[j]; }

private:
    int d_ = 0;
    Matrix centroids_;
    std::vector<float> cnorms_;
    std::vector<int32_t> offsets_;  // nlist + 1; lista j to pozycje offsets_[j] .. offsets_[j+1]
    std::vector<int32_t> ids_;      // oryginalny indeks wektora na każdej pozycji
    std::vector<float> vecs_;       // wektory w kolejności list (n x d)
    std::vector<float> norms_;      // kwadraty norm w kolejności list
};
