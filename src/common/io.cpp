#include "common/io.h"

#include <cstdio>
#include <stdexcept>

namespace {

// fread/fwrite w kawałkach, bo pojedyncze wywołania powyżej 2 GB bywają zawodne (MSVC).
constexpr size_t kChunk = size_t(1) << 28;

void read_exact(FILE* f, void* dst, size_t bytes, const std::string& path) {
    char* p = static_cast<char*>(dst);
    while (bytes > 0) {
        size_t part = bytes < kChunk ? bytes : kChunk;
        if (std::fread(p, 1, part, f) != part) throw std::runtime_error("Za krotki plik: " + path);
        p += part;
        bytes -= part;
    }
}

void write_exact(FILE* f, const void* src, size_t bytes, const std::string& path) {
    const char* p = static_cast<const char*>(src);
    while (bytes > 0) {
        size_t part = bytes < kChunk ? bytes : kChunk;
        if (std::fwrite(p, 1, part, f) != part) throw std::runtime_error("Blad zapisu: " + path);
        p += part;
        bytes -= part;
    }
}

FILE* open_or_throw(const std::string& path, const char* mode) {
    FILE* f = std::fopen(path.c_str(), mode);
    if (!f) throw std::runtime_error("Nie mozna otworzyc pliku: " + path);
    return f;
}

template <typename T>
void read_bin(const std::string& path, int max_rows, int& n, int& cols, std::vector<T>& data) {
    FILE* f = open_or_throw(path, "rb");
    uint32_t header[2];
    try {
        read_exact(f, header, sizeof(header), path);
        n = static_cast<int>(header[0]);
        cols = static_cast<int>(header[1]);
        if (max_rows > 0 && max_rows < n) n = max_rows;
        data.resize(static_cast<size_t>(n) * cols);
        read_exact(f, data.data(), data.size() * sizeof(T), path);
    } catch (...) {
        std::fclose(f);
        throw;
    }
    std::fclose(f);
}

template <typename T>
void write_bin(const std::string& path, int n, int cols, const std::vector<T>& data) {
    FILE* f = open_or_throw(path, "wb");
    uint32_t header[2] = {static_cast<uint32_t>(n), static_cast<uint32_t>(cols)};
    try {
        write_exact(f, header, sizeof(header), path);
        write_exact(f, data.data(), static_cast<size_t>(n) * cols * sizeof(T), path);
    } catch (...) {
        std::fclose(f);
        throw;
    }
    std::fclose(f);
}

}  // namespace

Matrix read_fbin(const std::string& path, int max_rows) {
    Matrix m;
    read_bin(path, max_rows, m.n, m.d, m.data);
    return m;
}

void write_fbin(const std::string& path, const Matrix& m) { write_bin(path, m.n, m.d, m.data); }

IdMatrix read_ibin(const std::string& path, int max_rows) {
    IdMatrix m;
    read_bin(path, max_rows, m.n, m.k, m.data);
    return m;
}

void write_ibin(const std::string& path, const IdMatrix& m) { write_bin(path, m.n, m.k, m.data); }
