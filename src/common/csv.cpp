#include "common/csv.h"

#include <fstream>
#include <stdexcept>

namespace {

std::string int_or_empty(int v) { return v > 0 ? std::to_string(v) : ""; }
std::string num_or_empty(double v) { return v >= 0.0 ? std::to_string(v) : ""; }

}  // namespace

void append_csv(const std::string& path, const ResultRow& r) {
    bool exists = std::ifstream(path).good();
    std::ofstream f(path, std::ios::app);
    if (!f) throw std::runtime_error("Nie mozna otworzyc pliku CSV: " + path);
    if (!exists) f << "method,threads,n,d,nq,k,nlist,nprobe,iters,build_s,avg_query_ms,recall\n";
    f << r.method << ',' << r.threads << ',' << r.n << ',' << r.d << ',' << r.nq << ',' << r.k << ','
      << int_or_empty(r.nlist) << ',' << int_or_empty(r.nprobe) << ',' << int_or_empty(r.iters) << ','
      << num_or_empty(r.build_s) << ',' << num_or_empty(r.avg_query_ms) << ',' << num_or_empty(r.recall) << '\n';
}
