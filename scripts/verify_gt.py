"""Sprawdza plik z wynikami (.ibin) niezależnym liczeniem odległości w NumPy w precyzji float64.

    python scripts/verify_gt.py --base data/base.fbin --queries data/queries.fbin --ids data/gt.ibin --m 20

--n musi być takie samo jak przy liczeniu wyników (domyślnie cała baza).
"""

import argparse

import numpy as np


def open_bin(path, dtype, max_rows=0):
    n, d = np.fromfile(path, dtype="<u4", count=2)
    n, d = int(n), int(d)
    if max_rows:
        n = min(n, max_rows)
    return np.memmap(path, dtype=dtype, mode="r", offset=8, shape=(n, d))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--ids", required=True, help="plik .ibin do sprawdzenia")
    ap.add_argument("--n", type=int, default=0, help="liczba wektorów bazy (0 = wszystkie)")
    ap.add_argument("--m", type=int, default=20, help="ile pierwszych zapytań sprawdzić")
    ap.add_argument("--block", type=int, default=50_000)
    args = ap.parse_args()

    base = open_bin(args.base, "<f4", args.n)
    queries = np.asarray(open_bin(args.queries, "<f4"), dtype=np.float64)[: args.m]
    ids = open_bin(args.ids, "<i4")[: args.m]
    k = ids.shape[1]

    qn = (queries ** 2).sum(1)[:, None]
    dist = np.empty((len(queries), base.shape[0]))
    for s in range(0, base.shape[0], args.block):
        x = np.asarray(base[s:s + args.block], dtype=np.float64)
        dist[:, s:s + len(x)] = qn + (x ** 2).sum(1)[None, :] - 2.0 * queries @ x.T
    exact = np.argsort(dist, axis=1, kind="stable")[:, :k]

    hits = sum(len(set(exact[i]) & set(ids[i])) for i in range(len(queries)))
    print(f"Zgodnosc z NumPy (recall@{k} na {len(queries)} zapytaniach): {hits / (len(queries) * k):.4f}")
    for i in range(len(queries)):
        missing = set(exact[i]) - set(ids[i])
        if missing:
            j = sorted(missing)[0]
            worst = dist[i, ids[i]].max()
            print(f"  zapytanie {i}: brak {sorted(missing)}, odl. brakujacego {dist[i, j]:.8f}, "
                  f"najgorsza w wyniku {worst:.8f}")


if __name__ == "__main__":
    main()
