// Wyszukiwanie dokładne (brute-force) na GPU: porównanie wariantów liczenia odległości i wyboru top-k.
//
// bf_gpu --base data/base.fbin --queries data/queries.fbin [--gt data/gt.ibin] [--n N] [--nq NQ] [--k 10]
//        [--variants own:own,own:sort,cublas:own,cublas:sort] [--warmup 10] [--csv results.csv]
//
// Wariant to "odległości:top-k": own = własny kernel, cublas = cublasSgemv, sort = pełne sortowanie (CUB).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <sstream>
#include <string>
#include <vector>

#include "common/args.h"
#include "common/csv.h"
#include "common/io.h"
#include "common/recall.h"
#include "common/timer.h"
#include "gpu/bruteforce_gpu.h"

namespace {

struct Variant {
    std::string name;
    DistMethod dm;
    TopkMethod tm;
};

std::vector<Variant> parse_variants(const std::string& s) {
    std::vector<Variant> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        const size_t colon = item.find(':');
        if (colon == std::string::npos) throw std::runtime_error("Wariant w postaci odleglosci:topk, np. own:sort");
        const std::string a = item.substr(0, colon), b = item.substr(colon + 1);
        Variant v;
        v.name = item;
        if (a == "own") v.dm = DistMethod::Own;
        else if (a == "cublas") v.dm = DistMethod::Cublas;
        else throw std::runtime_error("Nieznana metoda odleglosci: " + a);
        if (b == "own") v.tm = TopkMethod::Own;
        else if (b == "sort") v.tm = TopkMethod::Sort;
        else throw std::runtime_error("Nieznana metoda top-k: " + b);
        out.push_back(v);
    }
    return out;
}

// Dokładne odległości (double) pierwszego zapytania, do sprawdzenia błędu GPU.
std::vector<double> exact_distances(const Matrix& base, const float* q) {
    std::vector<double> out(base.n);
    for (int i = 0; i < base.n; ++i) {
        const float* x = base.row(i);
        double s = 0.0;
        for (int j = 0; j < base.d; ++j) {
            const double t = static_cast<double>(q[j]) - x[j];
            s += t * t;
        }
        out[i] = s;
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Args args(argc, argv);
        if (args.has("help") || !args.has("base") || !args.has("queries")) {
            std::printf(
                "Uzycie: bf_gpu --base BASE.fbin --queries Q.fbin [--gt GT.ibin] [--n N] [--nq NQ] [--k 10]\n"
                "               [--variants own:own,own:sort,cublas:own,cublas:sort] [--warmup 10] [--csv WYNIKI.csv]\n");
            return args.has("help") ? 0 : 1;
        }
        const int k = args.get_int("k", 10);
        const int warmup = args.get_int("warmup", 10);
        const std::vector<Variant> variants =
            parse_variants(args.get("variants", "own:own,own:sort,cublas:own,cublas:sort"));

        const GpuInfo gi = gpu_info();
        std::printf("GPU: %s, %d SM, %.1f GB, teoretyczna przepustowosc pamieci %.0f GB/s\n", gi.name.c_str(), gi.sms,
                    gi.mem_gb, gi.peak_bw_gbs);

        Timer t;
        Matrix base = read_fbin(args.require("base"), args.get_int("n", 0));
        Matrix queries = read_fbin(args.require("queries"), args.get_int("nq", 0));
        if (base.d != queries.d) throw std::runtime_error("Rozne wymiary bazy i zapytan");
        IdMatrix gt;
        if (args.has("gt")) gt = read_ibin(args.require("gt"));
        std::printf("Baza: %d x %d, zapytania: %d, k = %d (wczytanie %.1f s)\n", base.n, base.d, queries.n, k, t.s());

        BruteForceGPU bf(base, k);
        const double base_gb = static_cast<double>(base.n) * base.d * sizeof(float) / 1e9;
        std::printf("Kopiowanie bazy na GPU: %.1f ms (%.1f GB/s), normy: %.2f ms\n", bf.upload_ms(),
                    base_gb / (bf.upload_ms() / 1000.0), bf.norms_ms());

        // Sprawdzenie odległości na pierwszym zapytaniu względem liczenia w double na CPU.
        const std::vector<double> exact = exact_distances(base, queries.row(0));
        std::vector<int32_t> tmp_ids(k);
        std::vector<float> gpu_dist;
        for (DistMethod dm : {DistMethod::Own, DistMethod::Cublas}) {
            bf.search(queries.row(0), k, dm, TopkMethod::Sort, tmp_ids.data(), nullptr);
            bf.last_distances(gpu_dist);
            double max_err = 0.0;
            for (int i = 0; i < base.n; ++i) max_err = std::max(max_err, std::fabs(gpu_dist[i] - exact[i]));
            std::printf("Maks. blad odleglosci (%s) wzgledem double: %.2e\n", dm == DistMethod::Own ? "own" : "cublas",
                        max_err);
        }

        std::printf("\n%-13s %9s %9s %9s %9s %10s %9s %9s\n", "wariant", "h2d", "odl.", "top-k", "d2h", "calosc",
                    "GB/s", "recall");
        std::printf("%-13s %9s %9s %9s %9s %10s %9s %9s\n", "", "[ms]", "[ms]", "[ms]", "[ms]", "[ms]", "odl.", "");

        IdMatrix result;
        result.n = queries.n;
        result.k = k;
        result.data.resize(static_cast<size_t>(queries.n) * k);
        for (const Variant& v : variants) {
            for (int i = 0; i < std::min(warmup, queries.n); ++i)
                bf.search(queries.row(i), k, v.dm, v.tm, result.row(i), nullptr);

            GpuTimes sum;
            double host_ms = 0.0;
            for (int i = 0; i < queries.n; ++i) {
                GpuTimes gt_i;
                Timer tq;
                bf.search(queries.row(i), k, v.dm, v.tm, result.row(i), nullptr, &gt_i);
                host_ms += tq.ms();
                sum.h2d_ms += gt_i.h2d_ms;
                sum.dist_ms += gt_i.dist_ms;
                sum.topk_ms += gt_i.topk_ms;
                sum.d2h_ms += gt_i.d2h_ms;
            }
            const double nq = queries.n;
            const double avg_dist = sum.dist_ms / nq;
            const double recall = gt.n > 0 ? recall_at_k(result, gt, k) : -1.0;
            char rec[16];
            if (recall >= 0.0) std::snprintf(rec, sizeof(rec), "%.4f", recall);
            else std::snprintf(rec, sizeof(rec), "-");
            std::printf("%-13s %9.3f %9.3f %9.3f %9.3f %10.3f %9.0f %9s\n", v.name.c_str(), sum.h2d_ms / nq, avg_dist,
                        sum.topk_ms / nq, sum.d2h_ms / nq, host_ms / nq, base_gb / (avg_dist / 1000.0), rec);

            if (args.has("csv")) {
                ResultRow r;
                r.method = "bf_gpu_" + std::string(v.dm == DistMethod::Own ? "own" : "cublas") + "_" +
                           (v.tm == TopkMethod::Own ? "own" : "sort");
                r.n = base.n;
                r.d = base.d;
                r.nq = queries.n;
                r.k = k;
                r.avg_query_ms = host_ms / nq;
                r.recall = recall;
                append_csv(args.require("csv"), r);
            }
        }
        std::printf("\ncalosc = czas jednego zapytania mierzony na CPU (od wyslania zapytania do odebrania wyniku)\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Blad: %s\n", e.what());
        return 1;
    }
}
