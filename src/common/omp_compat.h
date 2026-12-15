#pragma once

// Pozwala skompilować kod bez OpenMP (np. Apple clang bez libomp).
// Używamy tylko konstrukcji z OpenMP 2.0, bo tyle obsługuje MSVC (/openmp).
#ifdef _OPENMP
#include <omp.h>
#else
inline int omp_get_thread_num() { return 0; }
inline int omp_get_num_threads() { return 1; }
inline int omp_get_max_threads() { return 1; }
inline void omp_set_num_threads(int) {}
#endif
