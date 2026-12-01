# History

This project has gone through many iterations, all variations on one theme: choose a family of small quadratics y² = a²x² + 2bx − c with b² + a²c = 4kN, and search them for a square value.

| Stage | Notes |
|---|---|
| Early notes (from 2020) | IFP notes; "Method 7" (powers of 2); worked examples |
| PARI/GP iterations | Many dated `IFP_Algo_DDMMYY.gp` versions, exploring cell choices, multipliers and modular filters |
| `IFP_Algo_090925` → **0925 cells** | Moduli r = p² + q² prime, k = 4pq·mult. The basis of the first GPU version. |
| `IFP_Algo_161126` → **ifp161126_gpu** | First CUDA implementation: GPU stage A + pattern-sieve stage B, overlapped with CPU cell building. Then tuning of LIM, END, JL and NSP, and an exact oracle simulator. |
| `IFP_Algo_011226` → **LEG cells (v6)** | a = n² − m², k = mult·n·m, all roots via Legendre masks and CRT. About 3.2–3.4× faster than 0925 at 40–42 digits. |

Ideas tested along the way and not adopted (each measured with the simulator or the GPU): decoupled cell parameters; combining the cell families (their hits turned out to be uncorrelated, so combining them gave no gain); several gcd- and 2-adic filters; extra modular conditions from auxiliary equations.

*[Author: add dates and any further milestones.]*
