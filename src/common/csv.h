#pragma once

#include <string>

// Jeden wiersz wyników pomiaru; puste pola zostają w CSV puste.
struct ResultRow {
    std::string method;
    int threads = 0;
    int n = 0;
    int d = 0;
    int nq = 0;
    int k = 0;
    int nlist = 0;
    int nprobe = 0;
    int iters = 0;
    double build_s = -1.0;
    double avg_query_ms = -1.0;
    double recall = -1.0;
};

// Dopisuje wiersz do pliku CSV; nagłówek zapisuje tylko przy tworzeniu pliku.
void append_csv(const std::string& path, const ResultRow& r);
