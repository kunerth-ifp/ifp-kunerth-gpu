# ifp-kunerth-gpu

**An exploratory GPU search for integer factorisation built on elementary number theory: Kunerth-type quadratics, quadratic residues and the Chinese Remainder Theorem.**

> **Status: ongoing research, not a finished product.**
> This is a novel, exploratory method and work in progress. It is **not** competitive with sub-exponential algorithms (the quadratic sieve, the number field sieve, ECM): tools such as YAFU or msieve factor a 42-digit number in well under a second on one CPU core.
> It belongs in the same broad class as the classical **exponential-time elementary methods**, such as Fermat's method, Lehman's method, Hart's one-line factoring, SQUFOF and Pollard's rho. Its interest is in the structure it exploits, not in record-breaking.

## What it does

For a composite N (the work so far targets *balanced* semiprimes, N = PQ with P ≈ Q), the program searches many small quadratics

```
y² = a²x² + 2bx − c,      with  b² + a²c = 4kN,
```

one for each **cell**: a modulus `a` and a multiplier `k` for which kN is a square mod `a`. Putting T = a²x + b gives

```
(T − ay)(T + ay) = 4kN,
```

so any x that makes the quadratic a perfect square splits 4kN, and usually reveals P or Q through gcd(T − ay, N). The GPU sieves the x-values of millions of cells in parallel and hands the few survivors to the CPU for an exact check. [docs/METHOD.md](docs/METHOD.md) gives the details.

The current, recommended cell family (**`CELLS=LEG`**) takes

```
a = n² − m²   (gcd(n, m) = 1, n ≤ NMAX),      k = mult · n · m,
```

and uses *all* square roots of kN mod a. Which cells are worth trying is decided in advance from Legendre symbols of ±mult·N at the primes of n − m and n + m, and the roots are built by Hensel lifting and CRT.

## Headline results (RTX 4060 Ti, i7-12700K)

Paired runs on the same 50 balanced semiprimes, both methods in the same program:

| Digits | 0925 cells: typical (geometric mean) / mean / worst | LEG cells: typical / mean / worst | LEG faster on | Speed-up, geometric (95% CI) |
|---|---|---|---|---|
| 40 | 2.0 s / 3.3 s / 15.4 s | 0.6 s / 1.0 s / 3.4 s | 42 / 50 | **3.19×** (2.0–4.8) |
| 42 | 6.4 s / 12.1 s / 62.7 s | 1.9 s / 4.7 s / 41.0 s | 37 / 50 | **3.39×** (2.1–5.5) |

- **Memory** is small: a few MB on the host plus fixed GPU buffers.
- **Scaling**, measured empirically over 28–42 digits, is roughly **N^0.25–0.27**. This is an observation, not a proven bound, and the running time varies a lot from number to number: the search behaves like a memoryless (geometric) waiting time.

Full tables and the simulator validation are in [docs/RESULTS.md](docs/RESULTS.md). Further work on tuning and scaling (NMAX, 44–46 digits) is in progress.

## Quick start

Requirements: Linux, an NVIDIA GPU with a working driver, the CUDA toolkit (11.8 or later), gcc, GMP and OpenMP. [docs/USAGE.md](docs/USAGE.md) covers installing these on Ubuntu.

```bash
nvcc -O3 -arch=sm_89 -Xcompiler -fopenmp -o ifp_gpu src/ifp_gpu.cu -lgmp -lgomp   # sm_89 = RTX 40 series; see USAGE.md for other cards
CELLS=LEG  ./ifp_gpu 2312102541724795196730864563594114134123
CELLS=0925 ./ifp_gpu 2312102541724795196730864563594114134123     # check: mult 20, factor 95548751653120197053
```

To compare the two cell families on a set of numbers:

```bash
./scripts/run_leg_vs_0925.sh data/set40_100.txt 50
```

## Repository layout

| Path | Contents |
|---|---|
| `src/ifp_gpu.cu` | The CUDA program: cell families LEG, 0925 and the older 161126; a CPU emulation build is included |
| `gp/` | PARI/GP prototypes of the main algorithm versions |
| `scripts/` | Benchmark scripts |
| `tools/` | Exact "oracle" simulators that predict, from the known factors, where each method will find its first hit; plus a cell-builder benchmark |
| `data/` | Test sets of balanced semiprimes, with their factors |
| `results/` | Raw benchmark CSVs |
| `docs/` | Method, usage, results and history |

## History

This is the latest of many iterations. The author's notes go back to 2020, and there are PARI/GP versions of the algorithm from 2024 onwards. They are all variations on one theme: finding a quadratic in this family that takes a square value. [docs/HISTORY.md](docs/HISTORY.md) traces the main steps.

## Contributing and contact

Ideas, independent benchmark runs on other GPUs, and mathematical observations are all welcome; please open an issue. If you run the benchmarks, please include your GPU model and the CSV output.

## Licence and citation

See [LICENSE](LICENSE). To cite this work, please use [CITATION.cff](CITATION.cff) (GitHub shows a "Cite this repository" button).
