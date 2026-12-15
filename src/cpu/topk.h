#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

struct Neighbor {
    float dist;
    int32_t id;
};

// Porządek: najpierw odległość, przy remisie mniejszy indeks (wynik deterministyczny).
inline bool operator<(const Neighbor& a, const Neighbor& b) {
    return a.dist < b.dist || (a.dist == b.dist && a.id < b.id);
}

// k najmniejszych odległości trzymane w kopcu typu max (na szczycie najgorszy kandydat).
class TopK {
public:
    explicit TopK(int k) : k_(k) { heap_.reserve(k); }

    void push(float dist, int32_t id) {
        Neighbor c{dist, id};
        if (static_cast<int>(heap_.size()) < k_) {
            heap_.push_back(c);
            std::push_heap(heap_.begin(), heap_.end());
        } else if (c < heap_.front()) {
            std::pop_heap(heap_.begin(), heap_.end());
            heap_.back() = c;
            std::push_heap(heap_.begin(), heap_.end());
        }
    }

    void merge(const TopK& other) {
        for (const Neighbor& c : other.heap_) push(c.dist, c.id);
    }

    // Wynik posortowany rosnąco; brakujące miejsca (mniej niż k kandydatów) to id = -1.
    void write_sorted(int32_t* ids, float* dists) const {
        std::vector<Neighbor> v = heap_;
        std::sort(v.begin(), v.end());
        for (int i = 0; i < k_; ++i) {
            bool ok = i < static_cast<int>(v.size());
            if (ids) ids[i] = ok ? v[i].id : -1;
            if (dists) dists[i] = ok ? v[i].dist : 0.0f;
        }
    }

private:
    int k_;
    std::vector<Neighbor> heap_;
};
