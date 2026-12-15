#include "cpu/bruteforce.h"

#include "common/timer.h"
#include "cpu/distance.h"
#include "cpu/topk.h"

BruteForceCPU::BruteForceCPU(const Matrix& base) : base_(base), dist_(base.n) {
    Timer t;
    norms_ = squared_norms(base);
    norms_ms_ = t.ms();
}

void BruteForceCPU::search(const float* q, int k, int32_t* out_ids, float* out_dists, BruteForceTimes* times) {
    const int n = base_.n;
    const int d = base_.d;
    const float qn = dot(q, q, d);

    Timer t;
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) dist_[i] = l2_from_dot(qn, norms_[i], dot(q, base_.row(i), d));
    double dist_ms = t.ms();

    t.reset();
    std::vector<TopK> local(omp_get_max_threads(), TopK(k));
#pragma omp parallel
    {
        TopK& heap = local[omp_get_thread_num()];
#pragma omp for schedule(static)
        for (int i = 0; i < n; ++i) heap.push(dist_[i], i);
    }
    for (size_t i = 1; i < local.size(); ++i) local[0].merge(local[i]);
    local[0].write_sorted(out_ids, out_dists);
    double topk_ms = t.ms();

    if (times) {
        times->dist_ms = dist_ms;
        times->topk_ms = topk_ms;
    }
}
