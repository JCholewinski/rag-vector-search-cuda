// Wyszukiwanie dokładne (brute-force) na CPU. Zapisany wynik służy jako ground truth.
//
// bf_cpu --base data/base.fbin --queries data/queries.fbin [--n N] [--nq NQ] [--k 10]
//        [--out data/gt.ibin] [--gt data/gt.ibin] [--threads T] [--csv results.csv]

#include <algorithm>
#include <cstdio>
#include <exception>
#include <vector>

#include "common/args.h"
#include "common/csv.h"
#include "common/io.h"
#include "common/recall.h"
#include "common/timer.h"
#include "cpu/bruteforce.h"
#include "cpu/distance.h"

int main(int argc, char** argv) {
    try {
        Args args(argc, argv);
        if (args.has("help") || !args.has("base") || !args.has("queries")) {
            std::printf(
                "Uzycie: bf_cpu --base BASE.fbin --queries Q.fbin [--n N] [--nq NQ] [--k 10]\n"
                "               [--out GT.ibin] [--gt GT.ibin] [--threads T] [--csv WYNIKI.csv]\n");
            return args.has("help") ? 0 : 1;
        }
        if (args.has("threads")) omp_set_num_threads(args.get_int("threads", 1));
        const int k = args.get_int("k", 10);

        Timer t;
        Matrix base = read_fbin(args.require("base"), args.get_int("n", 0));
        Matrix queries = read_fbin(args.require("queries"), args.get_int("nq", 0));
        if (base.d != queries.d) throw std::runtime_error("Rozne wymiary bazy i zapytan");
        std::printf("Baza: %d x %d, zapytania: %d, k = %d, watki: %d, SIMD: %s (wczytanie %.1f s)\n", base.n,
                    base.d, queries.n, k, omp_get_max_threads(), simd_name(), t.s());

        BruteForceCPU bf(base);
        std::printf("Normy wektorow bazy: %.1f ms\n", bf.norms_ms());

        IdMatrix result;
        result.n = queries.n;
        result.k = k;
        result.data.resize(static_cast<size_t>(queries.n) * k);
        std::vector<double> total_ms(queries.n);
        double sum_dist = 0.0, sum_topk = 0.0;
        for (int i = 0; i < queries.n; ++i) {
            BruteForceTimes bt;
            Timer tq;
            bf.search(queries.row(i), k, result.row(i), nullptr, &bt);
            total_ms[i] = tq.ms();
            sum_dist += bt.dist_ms;
            sum_topk += bt.topk_ms;
        }
        const double avg_ms = [&] {
            double s = 0.0;
            for (double v : total_ms) s += v;
            return s / queries.n;
        }();
        std::vector<double> sorted = total_ms;
        std::sort(sorted.begin(), sorted.end());
        const double avg_dist = sum_dist / queries.n;
        const double gbps = static_cast<double>(base.n) * base.d * sizeof(float) / (avg_dist / 1000.0) / 1e9;
        std::printf("Sredni czas zapytania: %.3f ms (mediana %.3f ms)\n", avg_ms, sorted[queries.n / 2]);
        std::printf("  odleglosci: %.3f ms (%.1f GB/s odczytu bazy), top-k: %.3f ms\n", avg_dist, gbps,
                    sum_topk / queries.n);

        double recall = -1.0;
        if (args.has("gt")) {
            IdMatrix gt = read_ibin(args.require("gt"));
            recall = recall_at_k(result, gt, k);
            std::printf("Recall@%d wzgledem %s: %.4f\n", k, args.get("gt").c_str(), recall);
        }
        if (args.has("out")) {
            write_ibin(args.require("out"), result);
            std::printf("Zapisano wynik: %s\n", args.get("out").c_str());
        }
        if (args.has("csv")) {
            ResultRow r;
            r.method = "bf_cpu";
            r.threads = omp_get_max_threads();
            r.n = base.n;
            r.d = base.d;
            r.nq = queries.n;
            r.k = k;
            r.avg_query_ms = avg_ms;
            r.recall = recall;
            append_csv(args.require("csv"), r);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Blad: %s\n", e.what());
        return 1;
    }
}
