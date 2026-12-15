#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// Macierz n x d przechowywana wierszami (jeden wektor = jeden wiersz).
struct Matrix {
    int n = 0;
    int d = 0;
    std::vector<float> data;

    const float* row(int i) const { return data.data() + static_cast<size_t>(i) * d; }
    float* row(int i) { return data.data() + static_cast<size_t>(i) * d; }
};

// Macierz indeksów n x k, np. k najbliższych sąsiadów dla każdego zapytania.
struct IdMatrix {
    int n = 0;
    int k = 0;
    std::vector<int32_t> data;

    const int32_t* row(int i) const { return data.data() + static_cast<size_t>(i) * k; }
    int32_t* row(int i) { return data.data() + static_cast<size_t>(i) * k; }
};

// Formaty z big-ann-benchmarks:
//   .fbin: uint32 n, uint32 d, potem n*d wartości float32
//   .ibin: uint32 n, uint32 k, potem n*k wartości int32
// max_rows > 0 wczytuje tylko pierwsze max_rows wierszy.
Matrix read_fbin(const std::string& path, int max_rows = 0);
void write_fbin(const std::string& path, const Matrix& m);
IdMatrix read_ibin(const std::string& path, int max_rows = 0);
void write_ibin(const std::string& path, const IdMatrix& m);
