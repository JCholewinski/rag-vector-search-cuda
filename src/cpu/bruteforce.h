#pragma once

#include <cstdint>
#include <vector>

#include "common/io.h"

// Czasy etapów jednego zapytania [ms].
struct BruteForceTimes {
    double dist_ms = 0.0;  // odległości do wszystkich wektorów bazy
    double topk_ms = 0.0;  // wybór k najmniejszych
};

// Wyszukiwanie dokładne na CPU: zapytania po jednym, wątki dzielą między siebie wektory bazy.
class BruteForceCPU {
public:
    explicit BruteForceCPU(const Matrix& base);  // liczy normy wektorów bazy

    void search(const float* q, int k, int32_t* out_ids, float* out_dists, BruteForceTimes* times = nullptr);

    double norms_ms() const { return norms_ms_; }

private:
    const Matrix& base_;
    std::vector<float> norms_;
    std::vector<float> dist_;
    double norms_ms_ = 0.0;
};
