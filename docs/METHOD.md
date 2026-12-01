# Method

## 1. The quadratic

Let N be the number to factor and k ≥ 1 a multiplier. Take a modulus `a` for which 4kN is a square mod a², and choose b with

```
b² ≡ 4kN  (mod a²),        c = (4kN − b²) / a².
```

Define

```
Q(x) = a²x² + 2bx − c.
```

Then a²·Q(x) = (a²x + b)² − (b² + a²c) = T² − 4kN, where T = a²x + b. So if Q(x) = y² is a perfect square,

```
(T − ay)(T + ay) = 4kN,
```

and gcd(T − ay, N) is a proper factor unless the split is trivial.

**When does a cell succeed?** Write 4kN = d·e with d = T − ay and e = T + ay. Then:
- d and e are both even, and T = (d + e)/2 and ay = (e − d)/2;
- `a` must divide (e − d)/2, and T ≡ b (mod a²) for one of the cell's roots b;
- because T − 2√(kN) = (e − d)² / (2(√d + √e)²), a hit lies at a reachable x only when d ≈ e.

For a balanced semiprime N = PQ, d = d₁P and e = d₂Q (or the other way round), where d₁d₂ = 4k. So the search is really a search for a multiplier and cell whose factorisation of 4k balances the two prime factors, d₁P ≈ d₂Q, and which also satisfy the congruences above. The multiplier loop `mult = 1, 2, 3, …` varies k.

## 2. The search inside a cell

The search starts at the first x where T ≥ 2√(kN), xi = ⌊(2√(kN) − b)/a²⌋ + 1.

- **Stage A (GPU).** This stage bets that a small prime p′ ≤ END divides y. If kN is a square mod p′, lift √(kN) to p′² by Hensel's lemma. Then y ≡ 0 (mod p′) forces T ≡ ±2√(kN) (mod p′²), which fixes x to one class x₀ (mod p′²). One GPU thread handles each (cell, p′) pair.
- **Stage B (GPU).** Over x = x₀ + j·p′² for j = 0 … JL, run a pattern sieve: whether y² is a square mod a small prime ℓ depends only on j mod ℓ, so each ℓ gives a periodic bit pattern. The sieve uses NSP primes starting from 17. Survivors are then tested mod 2,882,880 = 2⁶·3²·5·7·11·13.
- **Host.** An exact GMP check (perfect square, then gcd) runs on the few remaining candidates. The CPU builds the next batch of cells and checks the previous one while the GPU works.

## 3. Cell families

### 0925 (Gaussian-prime cells)
a = r = p² + q² prime (the first LIM such primes), k = 4pq·mult. Each cell has two roots b.

### LEG (Pythagorean-leg cells), the current best
a = n² − m² with gcd(n, m) = 1 and n ≤ NMAX, k = mult·n·m. `a` is usually composite, so a cell can have many roots.

**Which cells are live.** Put g = n − m and h = n + m, so that a = g·h. Modulo g we have n ≡ m, so kN ≡ mult·m²·N, and modulo h we have n ≡ −m, so kN ≡ −mult·m²·N. Hence (for odd primes coprime to m·N):

```
kN is a square mod a   ⇔   (mult·N / p) = +1 for every prime p | n − m,
                           (−mult·N / p) = +1 for every prime p | n + m.
```

So each cell's liveness is a bitmask test against two Legendre-symbol masks, which are computed once per multiplier.

**Counting and building the roots.** The number of square roots of t mod a is ∏ (1 + (t/p)) over the odd prime powers pᵉ ∥ a, times the number of roots mod the 2-part. All roots come from prime-power roots by Hensel lifting followed by CRT. Equivalently, root = m · CRT(r_g, r_h), where r_g² ≡ mult·N (mod g) and r_h² ≡ −mult·N (mod h). Each root n₀ gives b = 2n₀ + q·a, where q is fixed by requiring b² ≡ 4kN (mod a²).

**Why these cells? (the author's heuristic; a fuller write-up is in preparation).** The cell (n, m) bets that the ratio of the two cofactors is close to the rational number m/n, and that the divisibility conditions (n − m) | (…) and (n + m) | (…) hold. So the family is a search over rational approximations n/m, filtered by congruences. In the author's derivation, the cell's y plays the role of an auxiliary parameter d, with n·b − m·a = d(n² − m²). *[Author: expand with the full derivation.]*

### 161126 (older)
r = p² + q², with k ∈ {pq, q² − p²}. It is kept for comparison only.

## 4. Complexity and memory

- **Time.** There is no proven bound. The number of (cell, root) items processed before the first hit grows roughly as N^0.27 over 28–42 digits (geometric mean), and the GPU time grows at a similar rate. The first-hit position behaves like a memoryless waiting time, so individual numbers can take far longer than the typical case.
- **Memory.** Memory use is small and essentially independent of N: per-multiplier cell tables (a few MB) plus fixed GPU buffers.

These figures place the method alongside the exponential-time elementary methods: Lehman, O(N^1/3), proven; Hart's one-line factoring, about N^1/3, heuristic; SQUFOF and Pollard's rho, about N^1/4, heuristic. It is far from the sub-exponential methods.
