#pragma once

#include <vector>

#include "common/io.h"
#include "common/omp_compat.h"

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#define RAG_HAVE_AVX2 1
#else
#define RAG_HAVE_AVX2 0
#endif

inline const char* simd_name() { return RAG_HAVE_AVX2 ? "AVX2+FMA" : "skalarny"; }

// Iloczyn skalarny dwóch wektorów długości d.
inline float dot(const float* a, const float* b, int d) {
    int i = 0;
#if RAG_HAVE_AVX2
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    for (; i + 32 <= d; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    for (; i + 8 <= d; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    h = _mm_hadd_ps(h, h);
    h = _mm_hadd_ps(h, h);
    float r = _mm_cvtss_f32(h);
#else
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (; i + 8 <= d; i += 8) {
        for (int j = 0; j < 8; ++j) acc[j] += a[i + j] * b[i + j];
    }
    float r = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
#endif
    for (; i < d; ++i) r += a[i] * b[i];
    return r;
}

// Kwadraty norm wszystkich wierszy macierzy.
inline std::vector<float> squared_norms(const Matrix& m) {
    std::vector<float> out(m.n);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < m.n; ++i) out[i] = dot(m.row(i), m.row(i), m.d);
    return out;
}

// Wszędzie w projekcie odległość euklidesowa liczona jest jako
//   ||q - x||^2 = ||q||^2 + ||x||^2 - 2 q.x
// tak samo na CPU i GPU, żeby wyniki były porównywalne.
inline float l2_from_dot(float qnorm, float xnorm, float qx) { return qnorm + xnorm - 2.0f * qx; }
