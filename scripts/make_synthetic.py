"""Generuje syntetyczne dane do szybkich testów: wektory jednostkowe skupione wokół losowych środków.

    python scripts/make_synthetic.py --out data/synth --n 50000 --nq 200
"""

import argparse
import struct
from pathlib import Path

import numpy as np


def write_fbin(path: Path, n: int, d: int, make_chunk, chunk: int = 50_000):
    with open(path, "wb") as f:
        f.write(struct.pack("<II", n, d))
        for start in range(0, n, chunk):
            f.write(make_chunk(min(chunk, n - start)).astype("<f4").tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/synth"))
    ap.add_argument("--n", type=int, default=50_000, help="liczba wektorów bazy")
    ap.add_argument("--nq", type=int, default=200, help="liczba zapytań")
    ap.add_argument("--d", type=int, default=1536)
    ap.add_argument("--clusters", type=int, default=100)
    ap.add_argument("--noise", type=float, default=0.6, help="długość szumu względem środka klastra")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    centers = rng.standard_normal((args.clusters, args.d)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)

    def make_chunk(m):
        labels = rng.integers(0, args.clusters, m)
        noise = rng.standard_normal((m, args.d)).astype(np.float32) * (args.noise / np.sqrt(args.d))
        x = centers[labels] + noise
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    args.out.mkdir(parents=True, exist_ok=True)
    write_fbin(args.out / "base.fbin", args.n, args.d, make_chunk)
    write_fbin(args.out / "queries.fbin", args.nq, args.d, make_chunk)
    print(f"Zapisano {args.out / 'base.fbin'} ({args.n} x {args.d}) i {args.out / 'queries.fbin'} ({args.nq} x {args.d})")


if __name__ == "__main__":
    main()
