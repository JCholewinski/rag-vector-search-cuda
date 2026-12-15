#include "cpu/ivf.h"

#include <algorithm>
#include <numeric>
#include <random>
#include <stdexcept>

#include "common/timer.h"
#include "cpu/distance.h"
#include "cpu/kmeans.h"
#include "cpu/topk.h"

IVFBuildStats IVFIndexCPU::build(const Matrix& base, const IVFParams& p) {
    IVFBuildStats st;
    Timer total;
    d_ = base.d;

    // Zbiór uczący: cała baza albo losowa próbka train_n wektorów.
    Timer t;
    Matrix sample;
    const Matrix* train = &base;
    if (p.train_n > 0 && p.train_n < base.n) {
        std::mt19937_64 rng(p.seed + 1);
        std::vector<int32_t> perm(base.n);
        std::iota(perm.begin(), perm.end(), 0);
        for (int i = 0; i < p.train_n; ++i) {
            std::uniform_int_distribution<int> pick(i, base.n - 1);
            std::swap(perm[i], perm[pick(rng)]);
        }
        std::sort(perm.begin(), perm.begin() + p.train_n);
        sample.n = p.train_n;
        sample.d = base.d;
        sample.data.resize(static_cast<size_t>(sample.n) * sample.d);
        for (int i = 0; i < p.train_n; ++i) std::copy(base.row(perm[i]), base.row(perm[i]) + d_, sample.row(i));
        train = &sample;
    }

    KMeansParams kp;
    kp.k = p.nlist;
    kp.iters = p.iters;
    kp.seed = p.seed;
    kp.verbose = p.verbose;
    KMeansResult km = kmeans_cpu(*train, kp);
    centroids_ = std::move(km.centroids);
    cnorms_ = squared_norms(centroids_);
    st.inertia = km.inertia;
    st.empty_reseeds = km.empty_reseeds;
    st.kmeans_assign_s = km.assign_ms / 1000.0;
    st.kmeans_update_s = km.update_ms / 1000.0;
    st.train_s = t.s();

    // Końcowe przypisanie całej bazy (po ostatniej aktualizacji centroidów).
    t.reset();
    const std::vector<float> base_norms = squared_norms(base);
    std::vector<int32_t> assign;
    assign_nearest(base, base_norms, centroids_, cnorms_, assign);
    st.assign_s = t.s();

    // Listy odwrócone: wektory każdego klastra obok siebie w pamięci.
    t.reset();
    group_by_cluster(assign, p.nlist, offsets_, ids_);
    vecs_.resize(static_cast<size_t>(base.n) * d_);
    norms_.resize(base.n);
#pragma omp parallel for schedule(static)
    for (int pos = 0; pos < base.n; ++pos) {
        const int32_t src = ids_[pos];
        std::copy(base.row(src), base.row(src) + d_, vecs_.data() + static_cast<size_t>(pos) * d_);
        norms_[pos] = base_norms[src];
    }
    st.lists_s = t.s();
    st.total_s = total.s();
    return st;
}

void IVFIndexCPU::search(const float* q, int k, int nprobe, int32_t* out_ids, float* out_dists) const {
    const int nl = centroids_.n;
    const int d = d_;
    nprobe = std::max(1, std::min(nprobe, nl));
    const float qn = dot(q, q, d);

    // 1. Odległości do centroidów i wybór nprobe najbliższych.
    std::vector<Neighbor> cd(nl);
#pragma omp parallel for schedule(static)
    for (int j = 0; j < nl; ++j) cd[j] = Neighbor{l2_from_dot(qn, cnorms_[j], dot(q, centroids_.row(j), d)), j};
    std::partial_sort(cd.begin(), cd.begin() + nprobe, cd.end());

    // 2. Przeszukanie wybranych list. Listy mają różne długości, więc dzielimy między wątki
    //    ich "sklejenie": wątek t dostaje równy kawałek łącznej liczby kandydatów.
    std::vector<int32_t> lstart(nprobe), lprefix(nprobe + 1, 0);
    for (int p = 0; p < nprobe; ++p) {
        const int j = cd[p].id;
        lstart[p] = offsets_[j];
        lprefix[p + 1] = lprefix[p] + (offsets_[j + 1] - offsets_[j]);
    }
    const int total = lprefix[nprobe];

    std::vector<TopK> local(omp_get_max_threads(), TopK(k));
#pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();
        const int lo = static_cast<int>(static_cast<long long>(total) * tid / nthreads);
        const int hi = static_cast<int>(static_cast<long long>(total) * (tid + 1) / nthreads);
        TopK& heap = local[tid];
        int p = static_cast<int>(std::upper_bound(lprefix.begin(), lprefix.end(), lo) - lprefix.begin()) - 1;
        for (int v = lo; v < hi; ++v) {
            while (v >= lprefix[p + 1]) ++p;
            const int pos = lstart[p] + (v - lprefix[p]);
            const float* x = vecs_.data() + static_cast<size_t>(pos) * d;
            heap.push(l2_from_dot(qn, norms_[pos], dot(q, x, d)), ids_[pos]);
        }
    }
    for (size_t i = 1; i < local.size(); ++i) local[0].merge(local[i]);
    local[0].write_sorted(out_ids, out_dists);
}
