"""Pobiera embeddingi dbpedia-entities-openai-1M i zapisuje bazę oraz zapytania w formacie .fbin.

Baza to pierwsze --n-base wektorów zbioru, zapytania to kolejne --n-queries wektorów
(rozłączne z bazą). Pobierane są tylko te pliki parquet, które są potrzebne.

    python scripts/prepare_dbpedia.py --out data
"""

import argparse
import struct
import time
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

REPO = "KShivendu/dbpedia-entities-openai-1M"
DIM = 1536


class FbinWriter:
    """Zapisuje dokładnie n wierszy do pliku .fbin (uint32 n, uint32 d, float32 n*d)."""

    def __init__(self, path: Path, n: int, d: int):
        self.path = path
        self.left = n
        self.f = open(path, "wb")
        self.f.write(struct.pack("<II", n, d))

    def write(self, rows: np.ndarray) -> np.ndarray:
        take = rows[: self.left]
        self.f.write(np.ascontiguousarray(take, dtype="<f4").tobytes())
        self.left -= len(take)
        return rows[len(take):]

    def close(self):
        self.f.close()
        if self.left != 0:
            raise RuntimeError(f"{self.path}: zabrakło {self.left} wierszy")


def read_vectors(path: str) -> np.ndarray:
    col = pq.read_table(path, columns=["openai"]).column("openai").combine_chunks()
    if col.null_count:
        raise RuntimeError(f"{path}: puste wiersze w kolumnie openai")
    lengths = pc.list_value_length(col).to_numpy()
    if not (lengths == DIM).all():
        raise RuntimeError(f"{path}: wektory o długości innej niż {DIM}")
    values = col.flatten().to_numpy(zero_copy_only=False)
    return values.astype(np.float32).reshape(-1, DIM)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-base", type=int, default=500_000)
    ap.add_argument("--n-queries", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--cache-dir", type=Path, default=None,
                    help="gdzie trzymać pobrane pliki parquet (domyślnie OUT/hf_cache)")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir or args.out / "hf_cache"
    files = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
                   if f.startswith("data/train-") and f.endswith(".parquet"))

    base_w = FbinWriter(args.out / "base.fbin", args.n_base, DIM)
    query_w = FbinWriter(args.out / "queries.fbin", args.n_queries, DIM)
    norm_min, norm_max = np.inf, 0.0
    t0 = time.time()
    for name in files:
        if base_w.left == 0 and query_w.left == 0:
            break
        local = hf_hub_download(REPO, name, repo_type="dataset", cache_dir=cache_dir)
        vecs = read_vectors(local)
        norms = np.linalg.norm(vecs, axis=1)
        norm_min, norm_max = min(norm_min, norms.min()), max(norm_max, norms.max())
        rest = base_w.write(vecs)
        query_w.write(rest)
        done = args.n_base - base_w.left + args.n_queries - query_w.left
        print(f"{name}: {len(vecs)} wektorów, razem {done} ({time.time() - t0:.0f} s)", flush=True)
    base_w.close()
    query_w.close()

    print(f"Zapisano {args.out / 'base.fbin'} ({args.n_base} x {DIM}) "
          f"i {args.out / 'queries.fbin'} ({args.n_queries} x {DIM})")
    print(f"Normy wektorów: od {norm_min:.6f} do {norm_max:.6f}")
    print(f"Pliki parquet w {cache_dir} można usunąć.")


if __name__ == "__main__":
    main()
