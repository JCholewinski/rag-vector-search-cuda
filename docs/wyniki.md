# Wyniki pomiarów (500 tys. wektorów)

Pomiary z 18 grudnia 2026 r., uruchomione skryptem `scripts/windows/run_500k.ps1` (wersja z katalogu `C:\RIM`).

## Sprzęt i dane

- Procesor Intel Core i5-9300HF (4 rdzenie, 8 wątków), 16 GB RAM, kod CPU z OpenMP (8 wątków) i AVX2.
- Karta NVIDIA GeForce RTX 2060 (laptop, 6 GB, 30 SM, teoretyczna przepustowość pamięci 336 GB/s), sterownik 621.14, CUDA 12.6, MSVC 19.44.
- Baza 500 000 wektorów o wymiarze 1536 ze zbioru dbpedia-entities-openai-1M (3,07 GB w FP32), 1000 zapytań spoza bazy, k = 10.
- Ground truth z `bf_cpu` zgadza się w 100% z niezależnym liczeniem w NumPy (float64) na 20 sprawdzonych zapytaniach.

## Wyszukiwanie dokładne (brute-force)

Czas jednego zapytania, średnio z 1000 zapytań. Kolumna „całość” to czas mierzony na CPU od wysłania zapytania do odebrania wyniku, razem z kopiowaniem.

| wariant | odległości [ms] | top-k [ms] | całość [ms] | przepustowość [GB/s] | recall@10 |
|---|---|---|---|---|---|
| CPU | 110,15 | 1,23 | 111,38 | 27,9 | 1,0000 |
| GPU, własny kernel + własna selekcja | 9,79 | 0,09 | 10,01 | 314 | 1,0000 |
| GPU, własny kernel + sortowanie | 9,80 | 0,35 | 10,25 | 314 | 1,0000 |
| GPU, cuBLAS + własna selekcja | 10,08 | 0,11 | 10,29 | 305 | 1,0000 |
| GPU, cuBLAS + sortowanie | 10,12 | 0,39 | 10,60 | 303 | 1,0000 |

Największy błąd odległości z GPU względem liczenia w double wynosi 6,8·10⁻⁷ dla własnego kernela i 1,0·10⁻⁶ dla cuBLAS.

## IVF: budowa indeksu

nlist = 1024, 20 iteracji k-średnich, uczenie na całej bazie.

| | k-średnie [s] | w tym przypisania [s] | w tym aktualizacje [s] | przypisanie bazy [s] | listy [s] | całość [s] |
|---|---|---|---|---|---|---|
| CPU | 336,95 | 333,13 | 3,69 | 16,18 | 1,50 | 354,63 |
| GPU | 8,37 | 8,09 | 0,22 | 0,41 | 0,67 | 9,45 |

Na GPU do budowy nie wliczamy jednorazowego kopiowania bazy na kartę (0,59 s). Rozmiary list wyszły od 13 do 1490 wektorów na CPU i od 55 do 1656 na GPU, przy średniej 488.

## IVF: wyszukiwanie

| nprobe | CPU [ms] | GPU [ms] | przyspieszenie | recall@10 CPU | recall@10 GPU |
|---|---|---|---|---|---|
| 1 | 0,375 | 0,171 | 2,2× | 0,6512 | 0,6512 |
| 2 | 0,831 | 0,185 | 4,5× | 0,7613 | 0,7625 |
| 4 | 1,184 | 0,209 | 5,7× | 0,8521 | 0,8496 |
| 8 | 1,418 | 0,254 | 5,6× | 0,9028 | 0,9051 |
| 16 | 2,376 | 0,336 | 7,1× | 0,9421 | 0,9443 |
| 32 | 3,975 | 0,498 | 8,0× | 0,9688 | 0,9689 |
| 64 | 7,522 | 0,838 | 9,0× | 0,9854 | 0,9851 |
| 128 | 14,438 | 1,488 | 9,7× | 0,9947 | 0,9950 |

Na GPU sam wybór list (odległości do 1024 centroidów, sortowanie i dwa małe kopiowania przez CPU) trwa stale ok. 0,075 ms. Przy `nprobe = 1` to prawie połowa zapytania.

## Wnioski

1. Brute-force jest ograniczony przepustowością pamięci, nie obliczeniami. Własny kernel osiąga 314 GB/s, czyli 93% teoretycznej przepustowości karty, i jest minimalnie szybszy od cuBLAS. GPU jest ok. 11 razy szybsze od CPU.
2. Wybór top-k bez sortowania całej tablicy jest ok. 4 razy szybszy od sortowania 500 tys. odległości, ale przy brute-force to i tak mała część czasu.
3. Budowa indeksu IVF jest na GPU ok. 37 razy szybsza. Prawie cały czas na obu urządzeniach to krok przypisania w k-średnich, czyli mnożenie macierzy.
4. Przy wyszukiwaniu IVF przewaga GPU rośnie z `nprobe`, od 2,2 razy przy jednej liście do 9,7 razy przy 128 listach. Przy małej ilości pracy dominują stałe narzuty: uruchomienia kerneli i kopiowanie między RAM a kartą.
5. IVF wygrywa z brute-force niezależnie od urządzenia. IVF na CPU przy `nprobe = 8` (1,4 ms, recall 0,90) jest szybsze od brute-force na GPU (10 ms), a IVF na GPU przy `nprobe = 128` daje recall 0,995 w czasie 1,5 ms.
6. Krzywe trafności CPU i GPU prawie się pokrywają, mimo że centroidy startowe losują różne generatory.
