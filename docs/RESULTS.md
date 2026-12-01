# Results

Hardware: NVIDIA RTX 4060 Ti (16 GB) and an Intel i7-12700K (20 threads). All numbers are balanced semiprimes N = PQ with P and Q of equal length.

## GPU: LEG against 0925 (same program, same numbers)

Raw data: `results/leg_vs_0925_40digits.csv` and `results/leg_vs_0925_42digits.csv`, for the first 50 numbers of `data/set40_100.txt` and `data/set42_100.txt`.

| Digits | Mode | Mean | Geometric mean | Median | Worst |
|---|---|---|---|---|---|
| 40 | 0925 | 3.3 s | 2.0 s | 2.3 s | 15.4 s |
| 40 | LEG (NMAX 800) | 1.0 s | 0.6 s | 0.7 s | 3.4 s |
| 42 | 0925 | 12.1 s | 6.4 s | 9.1 s | 62.7 s |
| 42 | LEG (NMAX 800) | 4.7 s | 1.9 s | 2.0 s | 41.0 s |

**Paired speed-up of LEG over 0925 (geometric mean of per-number ratios, bootstrap 95% CI):**
- 40 digits: 3.19× (2.0–4.8), LEG faster on 42 of 50.
- 42 digits: 3.39× (2.1–5.5), LEG faster on 37 of 50.

**Cost per multiplier:**
- 0925 takes about 17.5 ms per multiplier for about 19.6k (cell, root) items, roughly 0.9 µs per item.
- LEG takes 52–57 ms per multiplier for about 92k items, roughly 0.6 µs per item.

LEG therefore wins twice: it needs fewer items before the first hit, and each item is cheaper on the GPU.

## Simulator validation

`tools/sim_leg.cpp` (mode `LEGF`) and `tools/sim_0925.cpp` predict, from the known factors, the exact multiplier at which each method first succeeds. On all 100 GPU runs above (50 at 40 digits and 50 at 42 digits), the LEG multiplier found on the GPU equals the simulator's prediction. The 0925 simulator was validated earlier against 100 GPU runs.

## Work to first hit (simulator, items = (cell, root) pairs)

| Digits | LEG | 0925 | LEG advantage |
|---|---|---|---|
| 28 | 1,235 | 1,925 | 1.56× (n ≤ 45, early settings) |
| 34 | 63,965 | 90,304 | 1.41× (n ≤ 45, early settings) |
| 40 | 1.95M (mean, NMAX 800) | ~3.7M | 1.88× (CI 1.32–2.65) |
| 42 | 3.48M (geometric mean, NMAX 800) | 7.30M | 2.1× (CI 1.25–3.41) |

**Effect of NMAX at 40 digits (mean items):** n ≤ 45: 7.94M; n ≤ 200: 2.97M; n ≤ 400: 2.38M; n ≤ 800: 1.95M. At 42 digits, n ≤ 1600 gave 4.57M by geometric mean, against 3.48M for n ≤ 800.

**Growth:** about 3.6–3.7× per two digits for both families, i.e. roughly N^0.27–0.28 over this range.

## In progress

- NMAX 800 / 1200 / 1600 on a new set of 100 numbers at 42 digits.
- Scaling runs at 44 and 46 digits.
