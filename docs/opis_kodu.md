# Opis kodu

Projekt implementuje wyszukiwanie k najbliższych sąsiadów wektora zapytania w bazie embeddingów, tak jak w systemach RAG. Są dwie metody. Wyszukiwanie dokładne (brute-force) liczy odległość zapytania do każdego wektora bazy. Wyszukiwanie przybliżone z indeksem IVF najpierw dzieli bazę algorytmem k-średnich na klastry, a potem przeszukuje tylko kilka klastrów najbliższych zapytaniu. Każda metoda ma wersję na CPU (C++ i OpenMP) oraz na GPU (CUDA, cuBLAS, CUB, cuRAND), a wszystkie cztery wersje mierzymy na tych samych danych.

## Struktura repozytorium

```
CMakeLists.txt          budowa całości; część GPU włącza się sama, gdy CMake znajdzie CUDA
benchmarks/             programy do pomiarów (każdy to jeden plik z funkcją main)
  bf_cpu.cpp            brute-force na CPU; zapisuje też ground truth
  ivf_cpu.cpp           budowa indeksu IVF i wyszukiwanie na CPU
  bf_gpu.cpp            brute-force na GPU, cztery warianty
  ivf_gpu.cpp           budowa indeksu IVF i wyszukiwanie na GPU
src/common/             kod wspólny, bez obliczeń
  io.h, io.cpp          wczytywanie i zapis plików .fbin (wektory) i .ibin (indeksy)
  recall.h, recall.cpp  miara recall@k
  csv.h, csv.cpp        dopisywanie wyników pomiarów do pliku CSV
  args.h                proste argumenty wiersza poleceń (--nazwa wartość)
  timer.h               pomiar czasu na CPU
  omp_compat.h          pozwala skompilować kod bez OpenMP
src/cpu/                implementacja referencyjna na CPU
  distance.h            iloczyn skalarny (AVX2 albo zwykła pętla) i wzór na odległość
  topk.h                wybór k najmniejszych odległości (kopiec)
  bruteforce.h, .cpp    wyszukiwanie dokładne
  kmeans.h, .cpp        algorytm k-średnich (Lloyda)
  ivf.h, .cpp           indeks IVF: budowa i wyszukiwanie
src/gpu/                implementacja na GPU
  kernels.cuh           kernele wspólne: odległości, normy, selekcja top-k
  bruteforce_gpu.h, .cu wyszukiwanie dokładne
  ivf_gpu.h, .cu        indeks IVF: k-średnie, listy, wyszukiwanie
scripts/                Python: przygotowanie danych i niezależne sprawdzanie wyników
  prepare_dbpedia.py    pobiera zbiór dbpedia-entities-openai-1M i zapisuje bazę i zapytania
  make_synthetic.py     dane syntetyczne do szybkich testów
  verify_gt.py          sprawdza wynik w NumPy (float64)
  windows/              skrypty PowerShell uruchamiające testy i pomiary
docs/                   ta dokumentacja i wyniki
```

Pliki nagłówkowe GPU (`bruteforce_gpu.h`, `ivf_gpu.h`) nie zawierają typów CUDA. Dzięki temu programy w `benchmarks/` są zwykłym C++ i kompiluje je kompilator C++, a cały kod CUDA siedzi w plikach `.cu`.

## Przepływ pracy

1. `prepare_dbpedia.py` zapisuje `data/base.fbin` (500 tys. wektorów o wymiarze 1536) i `data/queries.fbin` (1000 kolejnych wektorów jako zapytania).
2. `bf_cpu --out data/gt_500k.ibin` liczy dokładnie 10 najbliższych sąsiadów każdego zapytania. To jest ground truth dla wszystkich pozostałych pomiarów, a `verify_gt.py` sprawdza je niezależnie w NumPy.
3. `bf_gpu`, `ivf_cpu` i `ivf_gpu` mierzą czasy i liczą recall@10 względem ground truth. Z opcją `--csv` każdy pomiar trafia jako wiersz do wspólnego pliku CSV.

## Implementacja na CPU

`BruteForceCPU` (`src/cpu/bruteforce.cpp`) dla każdego zapytania najpierw liczy odległości do wszystkich wektorów bazy, a potem wybiera k najmniejszych. Zapytania idą pojedynczo, a wątki OpenMP dzielą między siebie wektory bazy. Normy wektorów bazy liczone są raz, w konstruktorze.

`kmeans_cpu` (`src/cpu/kmeans.cpp`) to klasyczny algorytm Lloyda ze stałą liczbą iteracji. Krok przypisania (`assign_nearest`) przetwarza wektory kafelkami po 32, żeby każdy centroid czytać z pamięci raz na kafelek. Krok aktualizacji grupuje wektory według klastra sortowaniem przez zliczanie (`group_by_cluster`) i liczy średnie w precyzji double.

`IVFIndexCPU` (`src/cpu/ivf.cpp`) uczy k-średnie na całej bazie albo na losowej próbce (`--train-n`), przypisuje całą bazę do końcowych centroidów i kopiuje wektory tak, żeby każda lista leżała w ciągłym obszarze pamięci. Wyszukiwanie liczy odległości do centroidów, wybiera `nprobe` najbliższych list i przeszukuje dokładnie tylko ich wektory.

## Implementacja na GPU

### Wspólne kernele (`src/gpu/kernels.cuh`)

`l2_dist_kernel` liczy odległości zapytania do wszystkich wierszy macierzy. Zapytanie jest raz kopiowane do pamięci współdzielonej bloku, a każdy warp liczy iloczyn skalarny jednego wiersza. Wątki czytają po cztery liczby naraz (float4), a sumę zbiera redukcja przez `__shfl_xor_sync`. Tego samego kernela używa brute-force (cała baza) i IVF (centroidy).

`warp_topk_kernel` i `run_topk` wybierają k najmniejszych odległości bez sortowania całej tablicy. Każdy wątek trzyma w rejestrach posortowaną listę swoich k najlepszych kandydatów. Warp scala potem 32 takie listy w jedną: w każdej z k rund szuka minimum po wszystkich wątkach i zwycięski wątek zdejmuje pierwszy element swojej listy. Każdy etap zmniejsza liczbę kandydatów mniej więcej 32/k razy. Dla 500 tys. odległości potrzebne są trzy krótkie etapy. Ta selekcja obsługuje k do 32.

### Brute-force (`src/gpu/bruteforce_gpu.cu`)

Baza jest kopiowana na kartę raz, w konstruktorze `BruteForceGPU`. Odległości liczy własny kernel `l2_dist_kernel` albo `cublasSgemv` z kernelem `dist_from_dots_kernel`. Top-k wybiera własna selekcja albo pełne sortowanie `cub::DeviceRadixSort` (tego samego algorytmu używa Thrust). Pamięć roboczą sortowania przydzielamy raz, żeby pomiar nie obejmował alokacji. Czas każdego etapu mierzą zdarzenia CUDA.

### IVF (`src/gpu/ivf_gpu.cu`)

Budowę indeksu wykonuje `IVFIndexGPU::build`.

1. Losowa permutacja wektorów to losowe klucze z cuRAND posortowane razem z indeksami. Pierwsze `nlist` wektorów z permutacji staje się centroidami startowymi.
2. W kroku przypisania iloczyny wszystkich wektorów ze wszystkimi centroidami liczy `cublasSgemm`, a `argmin_kernel` wybiera najbliższy centroid. Macierz iloczynów dla 500 tys. wektorów i 1024 centroidów zajęłaby 2 GB, więc liczymy ją w kawałkach po 256 MB.
3. W kroku aktualizacji wektory są sortowane według klastra (`cub::DeviceRadixSort`, sortowanie stabilne), a `update_centroids_kernel` liczy średnią każdego klastra w osobnym bloku. Kolejność sumowania jest taka sama jak na CPU.
4. Po ostatniej iteracji cała baza jest jeszcze raz przypisywana do centroidów, a jej porządek według list liczy GPU. Druga kopia bazy (3 GB) nie zmieściłaby się na karcie z 6 GB pamięci obok pierwszej. Dlatego wektory układamy listami w pamięci RAM i nadpisujemy nimi bazę na karcie. Ten krok jest mierzony osobno jako „listy”.

Wyszukiwanie (`IVFIndexGPU::search`) liczy odległości do centroidów kernelem `l2_dist_kernel`, sortuje je i kopiuje numery `nprobe` najbliższych list do RAM. Tam liczy początki tych list i przesyła je z powrotem. Potem `ivf_scan_kernel` liczy odległości tylko do wektorów z wybranych list, a na końcu działa ta sama selekcja top-k co w brute-force.

## Ustalenia wspólne dla CPU i GPU

Odległość euklidesowa jest wszędzie liczona jako ‖q‖² + ‖x‖² − 2·q·x w FP32, a normy wektorów bazy liczone są raz. Przy równych odległościach wygrywa mniejszy indeks wektora, zarówno w top-k, jak i przy wyborze najbliższego centroidu. K-średnie startują z `nlist` różnych losowych wektorów, mają stałą liczbę iteracji, a pusty klaster dostaje jako centroid losowy wektor bazy. Na CPU i GPU centroidy startowe losują różne generatory, więc indeksy nie są identyczne, ale ich trafność jest praktycznie taka sama (zob. `docs/wyniki.md`).

## Ograniczenia i możliwe dalsze kroki

- Zapytania są przetwarzane pojedynczo, bez grupowania w paczki. Tak ustaliliśmy w dokumentacji wstępnej.
- Własna selekcja top-k obsługuje k do 32. Brute-force na GPU przy większym k może użyć wariantu z sortowaniem.
- W IVF na GPU wybór list przechodzi przez CPU (dwa małe kopiowania na zapytanie). Przy małym `nprobe` to około połowy czasu zapytania. Przeniesienie tego kroku w całości na kartę skróciłoby takie zapytania.
- Nie ma jeszcze pomiarów z biblioteką FAISS, którą dokumentacja wstępna wymienia jako punkt odniesienia.
