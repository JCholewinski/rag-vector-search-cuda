#include "common/recall.h"

#include <algorithm>
#include <stdexcept>

double recall_at_k(const IdMatrix& result, const IdMatrix& gt, int k) {
    if (k > result.k || k > gt.k) throw std::runtime_error("recall_at_k: k wieksze niz liczba kolumn");
    if (result.n > gt.n) throw std::runtime_error("recall_at_k: ground truth ma mniej zapytan niz wynik");
    long long hits = 0;
    for (int q = 0; q < result.n; ++q) {
        const int32_t* r = result.row(q);
        const int32_t* g = gt.row(q);
        for (int i = 0; i < k; ++i) {
            if (std::find(g, g + k, r[i]) != g + k) ++hits;
        }
    }
    return static_cast<double>(hits) / (static_cast<double>(result.n) * k);
}
