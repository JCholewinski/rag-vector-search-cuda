#include "cpu/kmeans.h"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

#include "common/timer.h"
#include "cpu/distance.h"

void assign_nearest(const Matrix& x, const std::vector<float>& xnorms, const Matrix& c,
                    const std::vector<float>& cnorms, std::vector<int32_t>& assign,
                    std::vector<float>* min_dist) {
    const int n = x.n;
    const int d = x.d;
    const int k = c.n;
    // Kafelek wektorów x zostaje w pamięci podręcznej, a każdy centroid czytamy raz na kafelek.
    const int kTile = 32;
    const int ntiles = (n + kTile - 1) / kTile;
    assign.resize(n);
    if (min_dist) min_dist->resize(n);

#pragma omp parallel
    {
        float best[kTile];
        int32_t best_j[kTile];
#pragma omp for schedule(dynamic, 4)
        for (int t = 0; t < ntiles; ++t) {
            const int i0 = t * kTile;
            const int i1 = std::min(n, i0 + kTile);
            for (int i = i0; i < i1; ++i) {
                best[i - i0] = std::numeric_limits<float>::infinity();
                best_j[i - i0] = 0;
            }
            for (int j = 0; j < k; ++j) {
                const float* cj = c.row(j);
                for (int i = i0; i < i1; ++i) {
                    // ||x||^2 jest stałe dla danego x, więc do argmin wystarczy ||c||^2 - 2 x.c
                    float v = cnorms[j] - 2.0f * dot(x.row(i), cj, d);
                    if (v < best[i - i0]) {
                        best[i - i0] = v;
                        best_j[i - i0] = j;
                    }
                }
            }
            for (int i = i0; i < i1; ++i) {
                assign[i] = best_j[i - i0];
                if (min_dist) (*min_dist)[i] = xnorms[i] + best[i - i0];
            }
        }
    }
}

void group_by_cluster(const std::vector<int32_t>& assign, int k, std::vector<int32_t>& offsets,
                      std::vector<int32_t>& order) {
    offsets.assign(k + 1, 0);
    for (int32_t a : assign) ++offsets[a + 1];
    for (int j = 0; j < k; ++j) offsets[j + 1] += offsets[j];
    order.resize(assign.size());
    std::vector<int32_t> pos(offsets.begin(), offsets.end() - 1);
    for (size_t i = 0; i < assign.size(); ++i) order[pos[assign[i]]++] = static_cast<int32_t>(i);
}

KMeansResult kmeans_cpu(const Matrix& x, const KMeansParams& p) {
    const int n = x.n;
    const int d = x.d;
    const int k = p.k;
    if (k <= 0 || k > n) throw std::runtime_error("kmeans: liczba klastrow musi byc z przedzialu 1..n");

    std::mt19937_64 rng(p.seed);
    KMeansResult res;
    res.centroids.n = k;
    res.centroids.d = d;
    res.centroids.data.resize(static_cast<size_t>(k) * d);

    // Start: k różnych wektorów (częściowe tasowanie Fishera-Yatesa).
    std::vector<int32_t> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    for (int j = 0; j < k; ++j) {
        std::uniform_int_distribution<int> pick(j, n - 1);
        std::swap(perm[j], perm[pick(rng)]);
        std::copy(x.row(perm[j]), x.row(perm[j]) + d, res.centroids.row(j));
    }

    const std::vector<float> xnorms = squared_norms(x);
    std::vector<int32_t> assign, offsets, order;
    std::vector<float> min_dist;
    std::uniform_int_distribution<int> any_row(0, n - 1);

    for (int it = 0; it < p.iters; ++it) {
        // Krok 1: przypisanie do najbliższego centroidu.
        Timer t;
        const std::vector<float> cnorms = squared_norms(res.centroids);
        assign_nearest(x, xnorms, res.centroids, cnorms, assign, &min_dist);
        res.assign_ms += t.ms();

        double inertia = 0.0;
        for (float v : min_dist) inertia += v;
        res.inertia.push_back(inertia);

        // Krok 2: nowe centroidy jako średnie klastrów.
        t.reset();
        group_by_cluster(assign, k, offsets, order);
#pragma omp parallel
        {
            std::vector<double> acc(d);
#pragma omp for schedule(dynamic, 8)
            for (int j = 0; j < k; ++j) {
                const int begin = offsets[j];
                const int end = offsets[j + 1];
                if (begin == end) continue;
                std::fill(acc.begin(), acc.end(), 0.0);
                for (int pidx = begin; pidx < end; ++pidx) {
                    const float* row = x.row(order[pidx]);
                    for (int t2 = 0; t2 < d; ++t2) acc[t2] += row[t2];
                }
                float* cj = res.centroids.row(j);
                const double inv = 1.0 / (end - begin);
                for (int t2 = 0; t2 < d; ++t2) cj[t2] = static_cast<float>(acc[t2] * inv);
            }
        }
        int reseeds = 0;
        for (int j = 0; j < k; ++j) {
            if (offsets[j] == offsets[j + 1]) {
                const int r = any_row(rng);
                std::copy(x.row(r), x.row(r) + d, res.centroids.row(j));
                ++reseeds;
            }
        }
        res.empty_reseeds += reseeds;
        res.update_ms += t.ms();

        if (p.verbose) {
            std::printf("  iteracja %2d: inertia = %.6f, puste klastry = %d\n", it + 1, inertia, reseeds);
            std::fflush(stdout);
        }
    }
    return res;
}
