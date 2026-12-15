#pragma once

#include "common/io.h"

// Średni recall@k: jaka część k prawdziwych najbliższych sąsiadów (gt) jest w wyniku.
// Bierze pierwsze k kolumn obu macierzy i pierwsze result.n wierszy gt.
double recall_at_k(const IdMatrix& result, const IdMatrix& gt, int k);
