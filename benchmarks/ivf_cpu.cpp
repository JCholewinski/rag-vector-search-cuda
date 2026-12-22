// Wyszukiwanie przybliżone z indeksem IVF na CPU: budowa indeksu i pomiar dla kilku nprobe.
//
// ivf_cpu --base data/base.fbin --queries data/queries.fbin --gt data/gt.ibin
//         [--n N] [--nq NQ] [--k 10] [--nlist 1024] [--iters 20] [--train-n 0]
//         [--nprobe 1,2,4,8,16,32,64] [--seed 1234] [--threads T] [--csv results.csv]

#include <algorithm>
#include <cstdio>
#include <exception>
#include <vector>

#include "common/args.h"
#include "common/csv.h"
#include "common/io.h"
#include "common/recall.h"
#include "common/timer.h"
#include "cpu/distance.h"
#include "cpu/ivf.h"

int main(int argc, char** argv) {
    try {
        Args args(argc, argv);
        if (args.has("help") || !args.has("base") || !args.has("queries")) {
            std::printf(
                "Uzycie: ivf_cpu --base BASE.fbin --queries Q.fbin [--gt GT.ibin] [--n N] [--nq NQ] [--k 10]\n"
                "                [--nlist 1024] [--iters 20] [--train-n 0] [--nprobe 1,2,4,8,16,32,64]\n"
                "                [--seed 1234] [--threads T] [--csv WYNIKI.csv]\n");
            return args.has("help") ? 0 : 1;
        }
        if (args.has("threads")) omp_set_num_threads(args.get_int("threads", 1));
        const int k = args.get_int("k", 10);
        IVFParams p;
        p.nlist = args.get_int("nlist", 1024);
        p.iters = args.get_int("iters", 20);
        p.train_n = args.get_int("train-n", 0);
        p.seed = args.get_u64("seed", 1234);
        const std::vector<int> nprobes = args.get_int_list("nprobe", {1, 2, 4, 8, 16, 32, 64});

        Timer t;
        Matrix base = read_fbin(args.require("base"), args.get_int("n", 0));
        Matrix queries = read_fbin(args.require("queries"), args.get_int("nq", 0));
        if (base.d != queries.d) throw std::runtime_error("Rozne wymiary bazy i zapytan");
        IdMatrix gt;
        if (args.has("gt")) gt = read_ibin(args.require("gt"));
        std::printf("Baza: %d x %d, zapytania: %d, k = %d, watki: %d, SIMD: %s (wczytanie %.1f s)\n", base.n,
                    base.d, queries.n, k, omp_get_max_threads(), simd_name(), t.s());
        std::printf("Budowa indeksu: nlist = %d, iteracje = %d, zbior uczacy = %d\n", p.nlist, p.iters,
                    p.train_n > 0 && p.train_n < base.n ? p.train_n : base.n);

        IVFIndexCPU index;
        IVFBuildStats st = index.build(base, p);
        std::printf("Czas budowy: %.2f s\n", st.total_s);
        std::printf("  k-srednie: %.2f s (przypisania %.2f s, aktualizacje %.2f s), puste klastry: %d\n",
                    st.train_s, st.kmeans_assign_s, st.kmeans_update_s, st.empty_reseeds);
        std::printf("  przypisanie bazy: %.2f s, listy: %.2f s\n", st.assign_s, st.lists_s);

        std::vector<int> sizes(index.nlist());
        for (int j = 0; j < index.nlist(); ++j) sizes[j] = index.list_size(j);
        std::sort(sizes.begin(), sizes.end());
        std::printf("Rozmiary list: min %d, mediana %d, max %d (srednio %.1f)\n", sizes.front(),
                    sizes[sizes.size() / 2], sizes.back(), static_cast<double>(base.n) / index.nlist());

        const int n_base = base.n;
        const int d = base.d;
        base.data.clear();
        base.data.shrink_to_fit();

        IdMatrix result;
        result.n = queries.n;
        result.k = k;
        result.data.resize(static_cast<size_t>(queries.n) * k);
        std::printf("\n%8s %16s %10s\n", "nprobe", "czas zap. [ms]", "recall@k");
        for (int nprobe : nprobes) {
            nprobe = std::max(1, std::min(nprobe, index.nlist()));
            Timer tq;
            for (int i = 0; i < queries.n; ++i) index.search(queries.row(i), k, nprobe, result.row(i), nullptr);
            const double avg_ms = tq.ms() / queries.n;
            const double recall = gt.n > 0 ? recall_at_k(result, gt, k) : -1.0;
            if (recall >= 0.0) {
                std::printf("%8d %16.3f %10.4f\n", nprobe, avg_ms, recall);
            } else {
                std::printf("%8d %16.3f %10s\n", nprobe, avg_ms, "-");
            }
            if (args.has("csv")) {
                ResultRow r;
                r.method = "ivf_cpu";
                r.threads = omp_get_max_threads();
                r.n = n_base;
                r.d = d;
                r.nq = queries.n;
                r.k = k;
                r.nlist = p.nlist;
                r.nprobe = nprobe;
                r.iters = p.iters;
                r.build_s = st.total_s;
                r.avg_query_ms = avg_ms;
                r.recall = recall;
                append_csv(args.require("csv"), r);
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Blad: %s\n", e.what());
        return 1;
    }
}
