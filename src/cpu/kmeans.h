#pragma once

#include <cstdint>
#include <vector>

#include "common/io.h"

struct KMeansParams {
    int k = 1024;              // liczba klastrów
    int iters = 20;            // stała liczba iteracji (łatwiej porównać czasy CPU i GPU)
    uint64_t seed = 1234;      // ziarno losowania centroidów startowych
    bool verbose = true;
};

struct KMeansResult {
    Matrix centroids;
    std::vector<double> inertia;  // suma kwadratów odległości do najbliższego centroidu, po każdym przypisaniu
    int empty_reseeds = 0;        // ile razy pusty klaster dostał nowy, losowy centroid
    double assign_ms = 0.0;       // łączny czas kroków przypisania
    double update_ms = 0.0;       // łączny czas aktualizacji centroidów
};

// Klasyczny algorytm Lloyda z odległością euklidesową.
//  - start: k różnych, losowo wybranych wektorów x,
//  - przypisanie: najbliższy centroid, przy remisie mniejszy indeks,
//  - aktualizacja: średnia wektorów klastra (sumowanie w double),
//  - pusty klaster: centroid zastępowany losowym wektorem x.
KMeansResult kmeans_cpu(const Matrix& x, const KMeansParams& p);

// Indeks najbliższego centroidu dla każdego wiersza x.
// xnorms i cnorms to kwadraty norm; min_dist (opcjonalnie) dostaje odległość do niego.
void assign_nearest(const Matrix& x, const std::vector<float>& xnorms, const Matrix& c,
                    const std::vector<float>& cnorms, std::vector<int32_t>& assign,
                    std::vector<float>* min_dist = nullptr);

// Sortowanie przez zliczanie: order to indeksy wierszy pogrupowane według klastra,
// klaster j zajmuje order[offsets[j] .. offsets[j+1]). Wewnątrz klastra kolejność rosnąca.
void group_by_cluster(const std::vector<int32_t>& assign, int k, std::vector<int32_t>& offsets,
                      std::vector<int32_t>& order);
