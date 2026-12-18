// Wyszukiwanie przybliżone z indeksem IVF na GPU: budowa indeksu i pomiar dla kilku nprobe.
//
// ivf_gpu --base data/base.fbin --queries data/queries.fbin --gt data/gt.ibin
//         [--n N] [--nq NQ] [--k 10] [--nlist 1024] [--iters 20] [--train-n 0]
//         [--nprobe 1,2,4,8,16,32,64] [--seed 1234] [--warmup 10] [--csv results.csv]

#include <algorithm>
#include <cstdio>
#include <exception>
#include <vector>

#include "common/args.h"
#include "common/csv.h"
#include "common/io.h"
#include "common/recall.h"
#include "common/timer.h"
#include "gpu/bruteforce_gpu.h"
#include "gpu/ivf_gpu.h"

int main(int argc, char** argv) {
    try {
        Args args(argc, argv);
        if (args.has("help") || !args.has("base") || !args.has("queries")) {
            std::printf(
                "Uzycie: ivf_gpu --base BASE.fbin --queries Q.fbin [--gt GT.ibin] [--n N] [--nq NQ] [--k 10]\n"
                "                [--nlist 1024] [--iters 20] [--train-n 0] [--nprobe 1,2,4,8,16,32,64]\n"
                "                [--seed 1234] [--warmup 10] [--csv WYNIKI.csv]\n");
            return args.has("help") ? 0 : 1;
        }
        const int k = args.get_int("k", 10);
        const int warmup = args.get_int("warmup", 10);
        IVFGpuParams p;
        p.nlist = args.get_int("nlist", 1024);
        p.iters = args.get_int("iters", 20);
        p.train_n = args.get_int("train-n", 0);
        p.seed = args.get_u64("seed", 1234);
        const std::vector<int> nprobes = args.get_int_list("nprobe", {1, 2, 4, 8, 16, 32, 64});

        const GpuInfo gi = gpu_info();
        std::printf("GPU: %s, %d SM, %.1f GB\n", gi.name.c_str(), gi.sms, gi.mem_gb);

        Timer t;
        Matrix base = read_fbin(args.require("base"), args.get_int("n", 0));
        Matrix queries = read_fbin(args.require("queries"), args.get_int("nq", 0));
        if (base.d != queries.d) throw std::runtime_error("Rozne wymiary bazy i zapytan");
        IdMatrix gt;
        if (args.has("gt")) gt = read_ibin(args.require("gt"));
        std::printf("Baza: %d x %d, zapytania: %d, k = %d (wczytanie %.1f s)\n", base.n, base.d, queries.n, k, t.s());
        std::printf("Budowa indeksu: nlist = %d, iteracje = %d, zbior uczacy = %d\n", p.nlist, p.iters,
                    p.train_n > 0 && p.train_n < base.n ? p.train_n : base.n);

        IVFIndexGPU index;
        IVFGpuBuildStats st = index.build(base, p);
        std::printf("Kopiowanie bazy na GPU: %.2f s (nie wliczone w budowe)\n", st.upload_s);
        std::printf("Czas budowy: %.2f s\n", st.total_s);
        std::printf("  k-srednie: %.2f s (przypisania %.2f s, aktualizacje %.2f s), puste klastry: %d\n", st.train_s,
                    st.kmeans_assign_s, st.kmeans_update_s, st.empty_reseeds);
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
        std::printf("\n%8s %9s %9s %9s %9s %9s %10s %9s\n", "nprobe", "h2d", "listy", "odl.", "top-k", "d2h",
                    "calosc", "recall");
        std::printf("%8s %9s %9s %9s %9s %9s %10s %9s\n", "", "[ms]", "[ms]", "[ms]", "[ms]", "[ms]", "[ms]", "");
        for (int nprobe : nprobes) {
            nprobe = std::max(1, std::min(nprobe, index.nlist()));
            for (int i = 0; i < std::min(warmup, queries.n); ++i)
                index.search(queries.row(i), k, nprobe, result.row(i), nullptr);
            IVFGpuTimes sum;
            double host_ms = 0.0;
            for (int i = 0; i < queries.n; ++i) {
                IVFGpuTimes ti;
                Timer tq;
                index.search(queries.row(i), k, nprobe, result.row(i), nullptr, &ti);
                host_ms += tq.ms();
                sum.h2d_ms += ti.h2d_ms;
                sum.probe_ms += ti.probe_ms;
                sum.scan_ms += ti.scan_ms;
                sum.topk_ms += ti.topk_ms;
                sum.d2h_ms += ti.d2h_ms;
            }
            const double nq = queries.n;
            const double recall = gt.n > 0 ? recall_at_k(result, gt, k) : -1.0;
            char rec[16];
            if (recall >= 0.0) std::snprintf(rec, sizeof(rec), "%.4f", recall);
            else std::snprintf(rec, sizeof(rec), "-");
            std::printf("%8d %9.3f %9.3f %9.3f %9.3f %9.3f %10.3f %9s\n", nprobe, sum.h2d_ms / nq, sum.probe_ms / nq,
                        sum.scan_ms / nq, sum.topk_ms / nq, sum.d2h_ms / nq, host_ms / nq, rec);
            if (args.has("csv")) {
                ResultRow r;
                r.method = "ivf_gpu";
                r.n = n_base;
                r.d = d;
                r.nq = queries.n;
                r.k = k;
                r.nlist = p.nlist;
                r.nprobe = nprobe;
                r.iters = p.iters;
                r.build_s = st.total_s;
                r.avg_query_ms = host_ms / nq;
                r.recall = recall;
                append_csv(args.require("csv"), r);
            }
        }
        std::printf("\nlisty = odleglosci do centroidow i wybor nprobe list; calosc = czas zapytania mierzony na CPU\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Blad: %s\n", e.what());
        return 1;
    }
}
