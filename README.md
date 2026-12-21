# Wyszukiwanie wektorowe dla RAG w CUDA

Projekt z Równoległych implementacji metod numerycznych: dokładne (brute-force) i przybliżone (IVF z k-średnimi) wyszukiwanie najbliższych sąsiadów, porównanie CPU i GPU.

Są tu obie metody w wersji na CPU i GPU, przygotowanie danych i skrypty pomiarowe. Opis kodu jest w [docs/opis_kodu.md](docs/opis_kodu.md), a wyniki dla 500 tys. wektorów w [docs/wyniki.md](docs/wyniki.md).

## Struktura

```
apps/            programy do pomiarów (bf_cpu, ivf_cpu, bf_gpu, ivf_gpu)
src/common/      wczytywanie plików, czas, recall, CSV
src/cpu/         brute-force, k-średnie i IVF na CPU (C++17 + OpenMP)
src/gpu/         brute-force i IVF na GPU (CUDA, cuBLAS, CUB, cuRAND)
scripts/         przygotowanie danych i sprawdzanie wyników (Python), skrypty PowerShell w scripts/windows
docs/            opis kodu i wyniki
data/            dane i wyniki (nie trafiają do repozytorium)
```

## 1. Dane

Wymagany Python 3.9+.

```
pip install -r scripts/requirements.txt
python scripts/prepare_dbpedia.py --out data
```

Skrypt pobiera z Hugging Face potrzebne pliki zbioru `KShivendu/dbpedia-entities-openai-1M` (ok. 5 GB, 14 z 26 plików parquet) i zapisuje:

- `data/base.fbin`: pierwsze 500 000 wektorów (wymiar 1536, ok. 3 GB),
- `data/queries.fbin`: kolejne 1000 wektorów jako zapytania (rozłączne z bazą).

Wektory mają normę 1, więc odległość euklidesowa daje ten sam ranking co podobieństwo kosinusowe. Po zakończeniu można usunąć `data/hf_cache`.

Do szybkich testów wystarczą dane syntetyczne:

```
python scripts/make_synthetic.py --out data/synth --n 50000 --nq 200
```

## 2. Kompilacja

Windows (Visual Studio 2022 z pakietem „Programowanie aplikacji klasycznych w języku C++”, CMake jest w nim wbudowany):

```
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

Programy będą w `build\Release\`. Można też otworzyć `build\rag_vector_search.sln` w Visual Studio.

Linux / macOS:

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Domyślnie kod kompiluje się z AVX2 (`-DRAG_NATIVE=OFF` wyłącza). Bez OpenMP też się skompiluje, ale będzie jednowątkowy.

## 3. Uruchomienie

Przykłady dla Windows; na Linuksie `build/bf_cpu` zamiast `build\Release\bf_cpu.exe`.

Ground truth, czyli dokładne 10 najbliższych sąsiadów każdego zapytania (kilka minut dla 500 tys.):

```
build\Release\bf_cpu.exe --base data\base.fbin --queries data\queries.fbin --out data\gt_500k.ibin
```

Pomiar brute-force na CPU z recall (powinien wyjść 1.0):

```
build\Release\bf_cpu.exe --base data\base.fbin --queries data\queries.fbin --gt data\gt_500k.ibin --csv data\results.csv
```

IVF na CPU: budowa indeksu i pomiar dla kilku wartości nprobe:

```
build\Release\ivf_cpu.exe --base data\base.fbin --queries data\queries.fbin --gt data\gt_500k.ibin --nlist 1024 --nprobe 1,2,4,8,16,32,64 --csv data\results.csv
```

Budowa indeksu dla całej bazy trwa na CPU kilka minut i potrzebuje ok. 7 GB RAM, bo wektory są kopiowane do list. Podczas pracy nad kodem lepiej użyć mniejszej bazy (`--n`) albo uczyć k-średnie na próbce (`--train-n`).

Ważniejsze opcje:

| opcja | znaczenie |
|---|---|
| `--n N` | tylko pierwsze N wektorów bazy (testy skalowania) |
| `--nq NQ` | tylko pierwsze NQ zapytań |
| `--k 10` | liczba szukanych sąsiadów |
| `--threads T` | liczba wątków OpenMP |
| `--csv plik` | dopisuje wynik jako wiersz CSV |
| `--nlist`, `--iters`, `--train-n`, `--seed` | parametry k-średnich (IVF) |
| `--nprobe 1,2,4` | liczby przeszukiwanych list (IVF) |

Przy `--n` trzeba policzyć osobne ground truth z tym samym `--n`, np. `gt_100k.ibin`.

Brute-force na GPU, cztery warianty (odległości własnym kernelem albo `cublasSgemv`, top-k własną selekcją albo pełnym sortowaniem):

```
build\Release\bf_gpu.exe --base data\base.fbin --queries data\queries.fbin --gt data\gt_500k.ibin --csv data\results.csv
```

IVF na GPU (te same parametry co `ivf_cpu`):

```
build\Release\ivf_gpu.exe --base data\base.fbin --queries data\queries.fbin --gt data\gt_500k.ibin --nlist 1024 --nprobe 1,2,4,8,16,32,64,128 --csv data\results.csv
```

Całe porównanie na 500 tys. wektorów (kompilacja, dane, ground truth i wszystkie cztery pomiary) uruchamia jeden skrypt:

```
powershell -ExecutionPolicy Bypass -File scripts\windows\run_500k.ps1
```

Część GPU buduje się automatycznie, gdy CMake znajdzie CUDA (domyślnie dla architektury sm_75, czyli RTX 2060; inną ustawia `-DCMAKE_CUDA_ARCHITECTURES=86`).

Niezależne sprawdzenie wyników w NumPy:

```
python scripts/verify_gt.py --base data\base.fbin --queries data\queries.fbin --ids data\gt_500k.ibin --m 20
```

## Formaty plików

Jak w big-ann-benchmarks, little-endian:

- `.fbin`: `uint32 n`, `uint32 d`, potem `n*d` wartości `float32` (wiersz = wektor),
- `.ibin`: `uint32 n`, `uint32 k`, potem `n*k` wartości `int32` (indeksy sąsiadów, od najbliższego).

## Ustalenia wspólne dla CPU i GPU

Żeby wyniki CPU i GPU były porównywalne:

- odległość liczymy wszędzie jako `||q||² + ||x||² − 2·q·x`, w FP32; normy wektorów bazy liczymy raz,
- zapytania przetwarzamy pojedynczo,
- przy równych odległościach wygrywa mniejszy indeks (top-k i przypisanie do centroidu),
- k-średnie: start z `nlist` różnych losowych wektorów, stała liczba iteracji, pusty klaster dostaje losowy wektor bazy jako nowy centroid,
- po k-średnich cała baza jest jeszcze raz przypisywana do końcowych centroidów, a każda lista leży w ciągłym obszarze pamięci,
- recall@10 liczymy względem `gt_*.ibin` z `bf_cpu`.
