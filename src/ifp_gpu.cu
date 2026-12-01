/* ifp_gpu.cu  (v6)  -  GPU search for integer factorisation via Kunerth-type quadratics.
 * Part of an ongoing, exploratory research project (see README.md and docs/METHOD.md).
 *
 * Every "cell" (modulus a, multiplier k) with kN a square mod a gives the quadratic
 *     y^2 = a^2 x^2 + 2 b x - c,   b^2 + a^2 c = 4kN,
 * so that with T = a^2 x + b:  (T - a y)(T + a y) = 4kN, and a square value of the quadratic splits N via gcd(T - a y, N).
 *
 * Cell families (env CELLS):
 *   CELLS=LEG   (recommended)  a = n^2 - m^2, gcd(n,m) = 1, n <= NMAX;  k = mult * n * m;  one GPU cell per square root of
 *               kN mod a (liveness from Legendre symbols of +-mult*N at the primes of n-m and n+m; prime-power roots + CRT).
 *   CELLS=0925  a = r = p^2 + q^2 prime (first LIM such primes);  k = 4 p q * mult;  two roots per cell.
 *   (unset)     the older 161126 family:  r = p^2 + q^2,  k in {pq, q^2 - p^2}.
 *
 * Pipeline, per multiplier mult = 1, 2, ... MULTMAX:
 *   host (OpenMP + GMP): build the cells: b, c and the Fermat-type start xi = floor((2 sqrt(kN) - b)/a^2) + 1.
 *   GPU stage A: one thread per (cell, prime p' <= END): if kN is a square mod p', lift sqrt(kN) to p'^2 and take the class
 *               x0 = (2 sqrt(kN) - b)/a^2 mod p'^2 (the bet that p' divides y).
 *   GPU stage B: for x = x0 + j p'^2, j = 0..JL, a pattern sieve over NSP small primes (17, 19, ...) keeps x for which y^2 is
 *               a square modulo every sieve prime; survivors are tested modulo 2882880 and become candidates.
 *   host: exact GMP check of each candidate (perfect square, then gcd).  GPU and CPU work are overlapped.
 *
 * Build (GPU):   nvcc -O3 -arch=sm_89 -Xcompiler -fopenmp -o ifp_gpu src/ifp_gpu.cu -lgmp -lgomp      (sm_89 = RTX 40; see docs/USAGE.md)
 * Build (CPU emulation, no GPU, slow):  g++ -O2 -fopenmp -x c++ -DEMU -o ifp_emu src/ifp_gpu.cu -lgmp
 * Usage:  CELLS=LEG ./ifp_gpu N  |  CELLS=LEG ./ifp_gpu A B  (factors A*B)  |  CELLS=LEG ./ifp_gpu file.txt  |  ./ifp_gpu --gen DIGITS COUNT [seed]
 * Env:    CELLS, NMAX (LEG), LIM (0925), END, JL, NSP (sieve primes 9..23), MULTMAX (135000 for LEG/0925), OMP_NUM_THREADS.
 *         Defaults are tiered by the number of digits (the tier table in factor_one).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include <gmp.h>
#include <omp.h>
#ifdef EMU
  #define __global__
  #define DEV
#else
  #include <cuda_runtime.h>
  #define DEV __host__ __device__
  #define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
#endif
typedef unsigned long long u64; typedef long long ll; typedef unsigned int u32;

#define SQM 2882880u
#define NM 10   /* residue moduli kept per cell: 899 1517 2021 7429 3127 4087 5183 SQM 79*83*89*97 101*103*107*109 */
static const u32 h_mods[NM] = {899u, 1517u, 2021u, 7429u, 3127u, 4087u, 5183u, SQM, 56606581u, 121330189u};
static const u64 h_comb[3] = {899ull * 1517 * 2021 * 7429, 3127ull * 4087 * 5183 * SQM, 56606581ull * 121330189ull};  /* residues are taken mod these, then split */
#define NSPMAX 23
static const u32 h_pr[NSPMAX] = {17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109};
#define NW 24   /* j chunk = 768 */

struct Cell { u64 b, km, xhi, xlo; u32 r, mult, i, which; u32 xm[NM], cm[NM], bm[NM], rm[NM]; };   /* xi, c, b, r mod each M */
struct Item { u32 ci; int dd; u32 pi; };                                           /* dd = cls - (xi mod p^2) */
struct Cand { u32 cell; unsigned short pi, j; };
struct Tabs {
    const u32 *P, *P2, *Np2, *soff, *R64; const u64 *MU; const short *sq, *iv;
    const u32 *bitS;
    const u64 *PT; const unsigned char *IV; const u32 *PO, *IO;   /* base sieve patterns (3 words each), inverses mod l, offsets */
    int nP, JL, nsp; u32 cap;
};
#ifdef EMU
static u64 QRM[NSPMAX][2];
#else
__constant__ u64 QRM[NSPMAX][2];
#endif

DEV static inline u64 umulhi(u64 a, u64 b) {
#if defined(__CUDA_ARCH__)
    return __umul64hi(a, b);
#else
    return (u64)(((unsigned __int128)a * b) >> 64);
#endif
}
DEV static inline u64 bar(u64 x, u64 m, u64 mu) { u64 r = x - umulhi(x, mu) * m; while (r >= m) r -= m; return r; }
DEV static inline int ctz32(u32 v) {
#if defined(__CUDA_ARCH__)
    return __ffs(v) - 1;
#else
    return __builtin_ctz(v);
#endif
}
DEV static inline int bit(const u32 *B, u32 v) { return (B[v >> 5] >> (v & 31)) & 1; }

/* stage A for one (cell, prime): class cls of x mod p^2 and xip = xi mod p^2; returns 0 if kN is not a square mod p */
DEV static inline int fast_class(const Cell &C, u32 pi, const Tabs &T, u32 &cls, u32 &xip) {
    u32 p = T.P[pi], p2 = T.P2[pi]; u64 mu = T.MU[pi];
    if (C.r % p == 0) return 0;          /* p divides the cell modulus (prime r, or composite a = n^2-m^2) */
    u32 a = (u32)bar(bar(C.km, p2, mu) * T.Np2[pi], p2, mu);
    u32 ap = a % p; if (!ap) return 0;
    const short *sq = T.sq + T.soff[pi], *iv = T.iv + T.soff[pi];
    int s0 = sq[ap]; if (s0 < 0) return 0;
    u32 s2 = (u32)s0 * (u32)s0, diff = s2 >= a ? s2 - a : s2 + p2 - a, e = diff / p;
    u32 t = e * (u32)iv[(2u * s0) % p] % p;
    u32 sk = (u32)s0 + p2 - t * p; if (sk >= p2) sk -= p2;
    u32 r2 = (u32)bar((u64)C.r * C.r, p2, mu), bp = (u32)bar(C.b, p2, mu);
    u32 ir = iv[r2 % p];
    u32 tt = (u32)bar((u64)r2 * ir, p2, mu), h = (2u + p2 - tt) % p2;
    u32 ir2 = (u32)bar((u64)ir * h, p2, mu);
    u32 num = (2u * sk + p2 - bp) % p2;
    cls = (u32)bar((u64)num * ir2, p2, mu);
    xip = (u32)bar(bar(C.xhi, p2, mu) * T.R64[pi] + bar(C.xlo, p2, mu), p2, mu);
    return 1;
}

/* OR (p1:p0) << n into the 192-bit (e2:e1:e0) */
DEV static inline void or_shl(u64 p0, u64 p1, u32 n, u64 &e0, u64 &e1, u64 &e2) {
    u32 q = n >> 6, s = n & 63;
    u64 w0 = p0 << s, w1 = s ? (p1 << s) | (p0 >> (64 - s)) : p1, w2 = s ? (p1 >> (64 - s)) : 0;
    if (q == 0) { e0 |= w0; e1 |= w1; e2 |= w2; } else if (q == 1) { e1 |= w0; e2 |= w1; } else if (q == 2) { e2 |= w0; }
}

/* stage B for one passing pair: pattern sieve over j, then the SQM test */
#ifdef EMU
#define CMEM static const
#else
#define CMEM __constant__ const
#endif
CMEM u32 CPR[NSPMAX] = {17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109};
CMEM u32 CPK[NSPMAX] = {3, 3, 3, 0, 0, 1, 1, 2, 2, 4, 4, 5, 5, 6, 6, 8, 8, 8, 8, 9, 9, 9, 9};   /* cell modulus holding each prime */
CMEM u32 CMOD[NM] = {899u, 1517u, 2021u, 7429u, 3127u, 4087u, 5183u, SQM, 56606581u, 121330189u};
template <class EMIT>
DEV static inline void walk(const Cell &C, const Item &I, const Tabs &T, EMIT emit) {
    u32 p2 = T.P2[I.pi], r = C.r; u64 b = C.b; int dd = I.dd;
    const u64 r2S = (u64)r * r % SQM, b2S = 2 * (b % SQM) % SQM, pS = p2 % SQM, cS = C.cm[7];
    const u64 xS = ((u64)C.xm[7] + (u64)(((dd % (int)SQM) + (int)SQM) % (int)SQM)) % SQM;
    for (int j0 = 0; j0 <= T.JL; j0 += 32 * NW) {
        u32 m[NW]; int nb = T.JL + 1 - j0;
        #pragma unroll
        for (int w = 0; w < NW; w++) m[w] = (32 * w + 32 <= nb) ? ~0u : (32 * w < nb ? ((1u << (nb - 32 * w)) - 1) : 0u);
        int alive = 1;
        #pragma unroll 1
        for (int t = 0; t < T.nsp && alive; t++) {
            const u32 L = CPR[t], k = CPK[t], M = CMOD[k];
            const u32 xk = (u32)(((u64)C.xm[k] + (u32)(((dd % (int)M) + (int)M) % (int)M)) % M);
            const u32 xm0 = xk % L, cm = C.cm[k] % L, pm = p2 % L, rl = C.rm[k] % L;
            const u32 r2 = rl * rl % L, b2 = 2 * (C.bm[k] % L) % L;
            const u32 xj = (xm0 + (u32)(j0 % L) * pm) % L;
            /* Y(j) = A j^2 + B j + C0 (mod L) for j counted from j0 */
            const u32 A = r2 * pm % L * pm % L, Bc = (2 * r2 * xj % L * pm + b2 * pm) % L, C0 = (r2 * xj % L * xj + b2 * xj + L - cm) % L;
            u64 e0, e1, e2; u32 s0 = 0;
            if (A) {   /* Y = A((j + s)^2 + e):  pattern = base[sign(A)][e] shifted by s */
                const u32 iA = T.IV[T.IO[t] + A], s_ = Bc * ((iA * ((L + 1) / 2)) % L) % L;      /* s = B / (2A) */
                const u32 e_ = (C0 * iA % L + L - s_ * s_ % L) % L;
                const u32 sg = ((A < 64 ? (QRM[t][0] >> A) : (QRM[t][1] >> (A - 64))) & 1) ? 0 : 1;
                const u64 *pt = T.PT + 3 * (size_t)(T.PO[t] + sg * L + e_);
                e0 = pt[0]; e1 = pt[1]; e2 = pt[2]; s0 = s_;
            } else {   /* rare: A = 0 mod L - build the pattern step by step */
                u32 Y = C0, D = Bc;
                const u64 q0 = QRM[t][0], q1 = QRM[t][1]; u64 p0 = 0, p1 = 0;
                for (u32 i = 0; i < L; i++) {
                    u64 bt = (Y < 64 ? (q0 >> Y) : (q1 >> (Y - 64))) & 1;
                    if (i < 64) p0 |= bt << i; else p1 |= bt << (i - 64);
                    Y += D; if (Y >= L) Y -= L;
                }
                e0 = p0; e1 = p1; e2 = 0; or_shl(p0, p1, L, e0, e1, e2); or_shl(p0, p1, 2 * L, e0, e1, e2);
            }
            u32 s = s0, any = 0;
            #pragma unroll
            for (int w = 0; w < NW; w++) {
                u32 q = s >> 6, sh = s & 63; u64 lo = q ? e1 : e0, hi = q ? e2 : e1;
                m[w] &= (u32)(sh ? (lo >> sh) | (hi << (64 - sh)) : lo); any |= m[w];
                s += 32; if (s >= L) s -= L; if (s >= L) s -= L;
            }
            if (t >= 8) alive = any != 0;
        }
        if (!alive) continue;
        #pragma unroll
        for (int w = 0; w < NW; w++) {
            u32 v = m[w];
            while (v) {
                int bp = ctz32(v); v &= v - 1;
                int j = j0 + 32 * w + bp;
                u64 xs = (xS + (u64)j * pS) % SQM;
                u32 yv = (u32)((r2S * xs % SQM * xs + b2S * xs + SQM - cS) % SQM);
                if (bit(T.bitS, yv)) emit(j);
            }
        }
    }
}

#ifndef EMU
__global__ void kA(const Cell *cells, u32 ncell, Tabs T, Item *items, u32 *cnt) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x, ci = 0, pi = 0, cls = 0, xip = 0; int pass = 0;
    if (tid < ncell * (u32)T.nP) { ci = tid / T.nP; pi = tid % T.nP; pass = fast_class(cells[ci], pi, T, cls, xip); }
    unsigned m = __ballot_sync(0xffffffffu, pass);
    if (!m) return;
    int lane = threadIdx.x & 31, leader = __ffs(m) - 1; u32 base = 0;
    if (lane == leader) base = atomicAdd(cnt, (u32)__popc(m));
    base = __shfl_sync(0xffffffffu, base, leader);
    if (pass) { Item I; I.ci = ci; I.dd = (int)cls - (int)xip; I.pi = pi; items[base + __popc(m & ((1u << lane) - 1))] = I; }
}
__global__ void kB(const Cell *cells, const Item *items, u32 *cnt, Tabs T, Cand *out) {
    u32 it = blockIdx.x * blockDim.x + threadIdx.x;
    if (it >= cnt[0]) return;
    const Item I = items[it]; const Cell &C = cells[I.ci];
    walk(C, I, T, [&](int j) {
        u32 slot = atomicAdd(cnt + 1, 1u);
        if (slot < T.cap) { out[slot].cell = I.ci; out[slot].pi = (unsigned short)I.pi; out[slot].j = (unsigned short)j; } });
}
#endif

/* ------------------------------------------------------------------ host ------------------------------------------------------------------ */
#define NR 40000   /* primes r = 1 mod 4 available as cells (LIM <= NR) */
static int Rr[NR], Rq[NR], Rp[NR], nR = 0; static u64 Rz[NR], Rodd[NR]; static int Rs2[NR];   /* nonresidue, r-1 = Rodd * 2^Rs2 */
static std::vector<u32> hP, hP2, hsoff, hR64; static std::vector<u64> hMU; static std::vector<short> hsq, hiv;
static int MULTMAX = 100000, LIM, END, JL, NSP = 19, envN = 0, envL = 0, envE = 0, envJ = 0;
static int MODE0925 = 0, MODELEG = 0, NMAX = 0, envNM = 0;   /* CELLS=LEG: n^2 - m^2 cells with n <= NMAX */
static std::vector<unsigned short> Ln, Lm;                     /* LEG pair list (n, m) */   /* CELLS=0925: IFP_Algo_020925's cells (k = 4pq, both roots of kN mod r) and tiers */
static int isprime_small(int n) { if (n < 2) return 0; for (int d = 2; (ll)d * d <= n; d++) if (n % d == 0) return 0; return 1; }
static u64 powmod(u64 b, u64 e, u64 m) { u64 r = 1; b %= m; while (e) { if (e & 1) r = (unsigned __int128)r * b % m; b = (unsigned __int128)b * b % m; e >>= 1; } return r; }
static inline u64 pm32(u64 b, u64 e, u64 m) { u64 r = 1; b %= m; while (e) { if (e & 1) r = r * b % m; b = b * b % m; e >>= 1; } return r; }   /* m < 2^32 */
static int is_qr(u64 a, u64 p) { a %= p; return a != 0 && powmod(a, (p - 1) / 2, p) == 1; }
static u64 sqrt_mod_p(u64 a, u64 p) {
    a %= p; if (a == 0) return 0; u64 R;
    if (p % 4 == 3) R = powmod(a, (p + 1) / 4, p);
    else { u64 q = p - 1, s = 0; while (!(q & 1)) { q >>= 1; s++; } u64 z = 2; while (powmod(z, (p - 1) / 2, p) != p - 1) z++;
        u64 M = s, c = powmod(z, q, p), t = powmod(a, q, p); R = powmod(a, (q + 1) / 2, p);
        while (t != 1) { u64 i = 0, tt = t; while (tt != 1) { tt = (unsigned __int128)tt * tt % p; i++; }
            u64 b = c; for (u64 j = 0; j < M - i - 1; j++) b = (unsigned __int128)b * b % p; M = i; c = (unsigned __int128)b * b % p; t = (unsigned __int128)t * c % p; R = (unsigned __int128)R * b % p; } }
    return R < p - R ? R : p - R; }
static ll invm(ll a, ll m) { ll g = m, x = 0, x1 = 1, a1 = ((a % m) + m) % m;
    while (a1) { ll q = g / a1, t = g - q * a1; g = a1; a1 = t; t = x - q * x1; x = x1; x1 = t; } return ((x % m) + m) % m; }
/* square root of a (1 <= a < r) mod r_i, smaller root; 0 if a is a non-residue.  Tonelli-Shanks with a precomputed non-residue. */
static inline int sqrt_r(u64 a, int i, u64 &out) {
    u64 r = Rr[i], q = Rodd[i]; int M = Rs2[i];
    u64 w = pm32(a, (q - 1) / 2, r), t = w * w % r * a % r, R = w * a % r, c = pm32(Rz[i], q, r);
    { u64 v = t; for (int k = 0; k < M - 1; k++) v = v * v % r; if (v != 1) return 0; }   /* Euler criterion */
    while (t != 1) { int k = 0; u64 tt = t; while (tt != 1) { tt = tt * tt % r; k++; }
        u64 bb = c; for (int j = 0; j < M - k - 1; j++) bb = bb * bb % r; M = k; c = bb * bb % r; t = t * c % r; R = R * bb % r; }
    out = R < r - R ? R : r - R; return 1;
}

/* reference class computation, used by the exact checks and, in EMU builds, to verify stage A */
static ll cell_class(const Cell &C, u32 p, u32 p2, u32 Np2, const short *sq) {
    if (C.r % p == 0) return -1;
    u64 a = (C.km % p2) * Np2 % p2;
    if (a % p == 0) return -1;
    int s0 = sq[a % p]; if (s0 < 0) return -1;
    ll e = (((ll)s0 * s0 - (ll)a) % p2 + p2) % p2 / p;
    ll sk = ((ll)s0 - (e % p) * invm(2 * s0 % p, p) % p * p) % p2; if (sk < 0) sk += p2;
    ll r2 = (ll)((u64)C.r * C.r % p2), bp = (ll)(C.b % p2);
    return (ll)((u64)(((2 * sk - bp) % p2 + p2) % p2) * (u64)invm(r2, p2) % p2);
}

static std::vector<u32> bitsS; static std::vector<u64> hPT; static std::vector<unsigned char> hIV; static std::vector<u32> hPO, hIO;
static u64 h_qrm[NSPMAX][2];
static void init_tables(void) {
    for (int r = 5; nR < NR; r += 4) if (isprime_small(r)) {
        for (int p = 1; 2 * p * p < r; p++) { int q2 = r - p * p, q = (int)sqrt((double)q2); while (q * q > q2) q--; while ((q + 1) * (q + 1) <= q2) q++;
            if (q * q == q2 && q > p) { Rr[nR] = r; Rq[nR] = q; Rp[nR] = p;
                u64 o = r - 1; int s = 0; while (!(o & 1)) { o >>= 1; s++; } Rodd[nR] = o; Rs2[nR] = s;
                u64 z = 2; while (pm32(z, (r - 1) / 2, r) != (u64)r - 1) z++; Rz[nR] = z; nR++; break; } } }
    for (int p = 3; p <= 5000; p += 2) if (isprime_small(p)) {
        u32 p2 = (u32)p * p;
        hP.push_back(p); hP2.push_back(p2); hsoff.push_back((u32)hsq.size()); hMU.push_back(~0ULL / p2);
        hR64.push_back((u32)((((unsigned __int128)1) << 64) % p2));
        std::vector<short> t(p, -1), v(p, 0); for (int x = p - 1; x >= 0; x--) t[(ll)x * x % p] = (short)x;
        for (int x = 1; x < p; x++) v[x] = (short)invm(x, p);
        hsq.insert(hsq.end(), t.begin(), t.end()); hiv.insert(hiv.end(), v.begin(), v.end()); }
    unsigned char a[64] = {0}, b[63] = {0}, c[65] = {0}, d[11] = {0};
    for (int x = 0; x < 64; x++) a[x * x % 64] = 1; for (int x = 0; x < 63; x++) b[x * x % 63] = 1;
    for (int x = 0; x < 65; x++) c[x * x % 65] = 1; for (int x = 0; x < 11; x++) d[x * x % 11] = 1;
    bitsS.assign(SQM / 32 + 1, 0);
    for (u64 r = 0; r < SQM; r++) if (a[r % 64] & b[r % 63] & c[r % 65] & d[r % 11]) bitsS[r >> 5] |= 1u << (r & 31);
    for (int t = 0; t < NSPMAX; t++) {   /* base patterns: bit i = [ nu^sg (i^2 + e) is a square mod L ], replicated 3x; inverses mod L */
        u32 L = h_pr[t], nu = 2; std::vector<char> sq(L, 0); for (u32 x = 0; x < L; x++) sq[x * x % L] = 1;
        while (sq[nu]) nu++;
        hPO.push_back((u32)(hPT.size() / 3)); hIO.push_back((u32)hIV.size());
        for (u32 x = 0; x < L; x++) hIV.push_back((unsigned char)(x ? invm(x, L) : 0));
        for (u32 sg = 0; sg < 2; sg++) for (u32 e = 0; e < L; e++) {
            u64 w[3] = {0, 0, 0};
            for (u32 c = 0; c < 3; c++) for (u32 i = 0; i < L; i++) { u32 pos = c * L + i; if (pos >= 192) break;
                u32 v = (u32)(((u64)(sg ? nu : 1) * ((u64)i * i + e)) % L); if (sq[v]) w[pos >> 6] |= 1ULL << (pos & 63); }
            hPT.push_back(w[0]); hPT.push_back(w[1]); hPT.push_back(w[2]); } }
    for (int t = 0; t < NSPMAX; t++) { u32 L = h_pr[t]; h_qrm[t][0] = h_qrm[t][1] = 0;
        for (u32 x = 0; x < L; x++) { u32 v = x * x % L; if (v < 64) h_qrm[t][0] |= 1ULL << v; else h_qrm[t][1] |= 1ULL << (v - 64); } }
#ifdef EMU
    memcpy(QRM, h_qrm, sizeof h_qrm);
#else
    CK(cudaMemcpyToSymbol(QRM, h_qrm, sizeof h_qrm));
#endif
}

/* v3 exact cell (reference, EMU verification only) */
static int build_cell(const mpz_t N, int mult, int i, int which, mpz_t kN, mpz_t b, mpz_t c, mpz_t xi) {
    ll r = Rr[i], q = Rq[i], p = Rp[i], k = MODE0925 ? 4 * p * q : (which ? q * q - p * p : p * q);
    mpz_mul_ui(kN, N, (u64)mult); mpz_mul_ui(kN, kN, (u64)k);
    u64 a = mpz_fdiv_ui(kN, r); if (!is_qr(a, r)) return 0;
    ll n = sqrt_mod_p(a, r); if (MODE0925 && which) n = r - n; mpz_t M, t; mpz_inits(M, t, NULL);
    mpz_set_si(t, n * n); mpz_sub(M, kN, t); mpz_divexact_ui(M, M, r);
    ll qq = (ll)((unsigned __int128)mpz_fdiv_ui(M, r) * invm(n % r, r) % r);
    mpz_set_si(t, qq * n); mpz_sub(t, M, t); mpz_divexact_ui(t, t, r);
    mpz_set_si(b, 2 * n + qq * r); mpz_mul_ui(c, t, 4); mpz_sub_ui(c, c, (u64)(qq * qq));
    mpz_mul_ui(xi, kN, 4); mpz_sqrt(xi, xi); mpz_sub(xi, xi, b); mpz_fdiv_q_ui(xi, xi, (u64)(r * r)); mpz_add_ui(xi, xi, 1);
    mpz_clears(M, t, NULL); return 1;
}
/* v4 exact cell: same b, c, xi; Nr2 = N mod r^2.  kN4 = 4kN on return. */
static int fast_build(const mpz_t N, u64 Nr2, int mult, int i, int which, mpz_t kN4, mpz_t b, mpz_t c, mpz_t xi, u64 &bv) {
    u64 r = Rr[i], r2 = r * r; ll q = Rq[i], p = Rp[i];
    u64 km = MODE0925 ? (u64)mult * (u64)(4 * p * q) : (u64)mult * (u64)(which ? q * q - p * p : p * q);
    u64 a = (km % r) * (Nr2 % r) % r; if (!a) return 0;
    u64 n; if (!sqrt_r(a, i, n)) return 0;
    if (MODE0925 && which) n = r - n;     /* 020925's f = 1: the larger root */
    u64 A2 = (u64)((unsigned __int128)(km % r2) * Nr2 % r2);
    u64 Mr = ((A2 + r2 - n * n) % r2) / r, qq = Mr * (u64)invm((ll)n, (ll)r) % r;
    bv = 2 * n + qq * r;
    mpz_mul_ui(kN4, N, km); mpz_mul_2exp(kN4, kN4, 2);
    mpz_set_ui(b, bv); mpz_mul(c, b, b); mpz_sub(c, kN4, c); mpz_divexact_ui(c, c, r2);
    mpz_sqrt(xi, kN4); mpz_sub_ui(xi, xi, bv); mpz_fdiv_q_ui(xi, xi, r2); mpz_add_ui(xi, xi, 1);
    return 1;
}

/* b, c, xi of any stored cell from (b, km, modulus): kN4 = 4 km N, c = (kN4 - b^2)/r^2, xi = floor((sqrt(kN4) - b)/r^2) + 1 */
static void cell_bcx(const mpz_t N, const Cell &C, mpz_t kN4, mpz_t b, mpz_t c, mpz_t xi) {
    u64 r2 = (u64)C.r * C.r;
    mpz_mul_ui(kN4, N, C.km); mpz_mul_2exp(kN4, kN4, 2);
    mpz_set_ui(b, C.b); mpz_mul(c, b, b); mpz_sub(c, kN4, c); mpz_divexact_ui(c, c, r2);
    mpz_sqrt(xi, kN4); mpz_sub_ui(xi, xi, C.b); mpz_fdiv_q_ui(xi, xi, r2); mpz_add_ui(xi, xi, 1);
}
/* LEG: all square roots of t (coprime to a) modulo a = g*h, from the factorisations of g and h (spf table); empty if none */
static std::vector<int> lspf;
static void leg_roots(u64 t, u64 g, u64 h, std::vector<u64> &R) {
    u64 fp[24]; int fe[24], nf = 0;
    auto add = [&](u64 v) { while (v > 1) { u64 p = (u64)lspf[v]; int e = 0; while (v % p == 0) { v /= p; e++; } int j = 0; while (j < nf && fp[j] != p) j++; if (j == nf) { fp[nf] = p; fe[nf] = 0; nf++; } fe[j] += e; } };
    add(g); add(h);
    R.assign(1, 0); u64 mod = 1;
    for (int f = 0; f < nf; f++) {
        u64 p = fp[f], pe = 1; for (int e = 0; e < fe[f]; e++) pe *= p; u64 tp = t % pe; u64 rr[4]; int nr = 0;
        if (p == 2) { for (u64 x = 1; x < pe && nr < 4; x += 2) if (x * x % pe == tp) rr[nr++] = x; }
        else { if (tp % p == 0 || !is_qr(tp, p)) { R.clear(); return; }
            u64 r = sqrt_mod_p(tp, p), pk = p;
            for (int k = 1; k < fe[f]; k++) { pk *= p; u64 d = (u64)(((unsigned __int128)r * r + pk - tp % pk) % pk); r = (r + pk - (u64)((unsigned __int128)d * (u64)invm((ll)(2 * r % pk), (ll)pk) % pk)) % pk; }
            rr[nr++] = r; if (pe - r != r) rr[nr++] = pe - r; }
        if (!nr) { R.clear(); return; }
        std::vector<u64> nx; u64 i1 = (u64)invm((ll)(mod % pe), (ll)pe);
        for (u64 x : R) for (int k = 0; k < nr; k++) { u64 c = (u64)((unsigned __int128)((rr[k] + pe - x % pe) % pe) * i1 % pe); nx.push_back(x + mod * c); }
        R.swap(nx); mod *= pe;
    }
}

struct Slot {
    std::vector<Cell> cells; std::vector<Cand> cand; u32 nitems, ncand; int mult;
#ifndef EMU
    Cell *dC; Item *dI; Cand *dO; u32 *dcnt, *hcnt; cudaStream_t st; cudaEvent_t e0, e1, e2; int timed;
#else
    std::vector<Item> items;
#endif
};

static double factor_one(const mpz_t N) {
    char *str = mpz_get_str(NULL, 10, N); int sd = strlen(str); free(str);
    int L, E, J;
    if (sd <= 24) { L = 609; E = 421; J = 225; } else if (sd <= 26) { L = 1372; E = 521; J = 225; }
    else if (sd <= 28) { L = 2000; E = 599; J = 400; } else if (sd <= 30) { L = 3000; E = 821; J = 500; }
    else if (sd <= 34) { L = 4000; E = 1000; J = 600; } else { L = 4783; E = 1200; J = 700; }
    if (MODE0925) {   /* 020925's tiers (end, maxi, idx), chosen by PARI's sizedigit(N) */
        sd = (int)floor((double)mpz_sizeinbase(N, 2) * 0.30102999566398119521) + 1;
        if (sd < 18) { L = 75; E = 97; J = 35; } else if (sd < 22) { L = 100; E = 127; J = 50; }
        else if (sd < 25) { L = 135; E = 199; J = 80; } else if (sd < 29) { L = 350; E = 239; J = 135; }
        else if (sd < 32) { L = 500; E = 337; J = 175; } else if (sd < 35) { L = 609; E = 421; J = 225; }
        else if (sd < 37) { L = 1125; E = 521; J = 275; } else if (sd < 40) { L = 2085; E = 821; J = 300; }
        else { L = 20000; E = 3000; J = 700; }
        if (!envN) NSP = (sd >= 40) ? 15 : 19; }
    if (MODELEG) {    /* LEG uses the 0925 END/JL tiers; NMAX by size (simulator: 40-42 digits best near 800) */
        if (!MODE0925) { sd = (int)floor((double)mpz_sizeinbase(N, 2) * 0.30102999566398119521) + 1;
            if (sd < 18) { E = 97; J = 35; } else if (sd < 22) { E = 127; J = 50; } else if (sd < 25) { E = 199; J = 80; } else if (sd < 29) { E = 239; J = 135; }
            else if (sd < 32) { E = 337; J = 175; } else if (sd < 35) { E = 421; J = 225; } else if (sd < 37) { E = 521; J = 275; } else if (sd < 40) { E = 821; J = 300; }
            else { E = 3000; J = 700; }
            if (!envN) NSP = (sd >= 40) ? 15 : 19; }
        if (!envNM) NMAX = sd < 29 ? 100 : sd < 35 ? 200 : sd < 40 ? 400 : 800;
        L = 1; }   /* NSP 15 at 40+: sweep42n 5.30 s vs 5.82 s at NSP 19. LIM/END/JL for 40+: tuned on fresh100_40 (sweeps d-f): mean 1.45 s vs 2.38 s for the old 20000/1000/700 */
    LIM = envL ? LIM : L; END = envE ? END : E; JL = envJ ? JL : J; if (LIM > nR) LIM = nR; if (JL > 65535) JL = 65535;
    if (MODELEG) gmp_printf(" N =: %Zd no. of digits =: %d\n cells n^2-m^2, n <= %d  end =: %d j loop =: %d\n", N, sd, NMAX, END, JL);
    else gmp_printf(" N =: %Zd no. of digits =: %d\n lim =: %d end =: %d j loop =: %d\n", N, sd, LIM, END, JL);
    double t0 = omp_get_wtime(), tgpu = 0, tcell = 0, tver = 0, tkA = 0, tkB = 0; long nlaunch = 0; u64 ncand = 0, nitems = 0, npairs = 0;
    int nP = 0; while (nP < (int)hP.size() && (int)hP[nP] <= END) nP++;
    std::vector<u32> Np2(nP); for (int k = 0; k < nP; k++) Np2[k] = (u32)mpz_fdiv_ui(N, hP2[k]);
    std::vector<u64> Nr2(LIM); for (int i = 0; i < LIM; i++) Nr2[i] = mpz_fdiv_ui(N, (u64)Rr[i] * Rr[i]);
    /* LEG tables: pairs, spf, odd-prime masks of every d < 2 NMAX, N mod a^2 per pair, N mod p for the mask primes */
    std::vector<u32> Lpr; std::vector<u64> Lmask, LNa2, LNp; int LW = 0;
    if (MODELEG) {
        int D = 2 * NMAX; lspf.assign(D + 1, 0); for (int i = 2; i <= D; i++) if (!lspf[i]) for (int j = i; j <= D; j += i) if (!lspf[j]) lspf[j] = i;
        std::vector<int> pidx(D + 1, -1); for (int p = 3; p <= D; p++) if (lspf[p] == p) { pidx[p] = (int)Lpr.size(); Lpr.push_back(p); }
        LW = ((int)Lpr.size() + 63) / 64; Lmask.assign((size_t)(D + 1) * LW, 0);
        for (int d = 2; d <= D; d++) { int v = d; while (v > 1) { int p = lspf[v]; while (v % p == 0) v /= p; if (p > 2) Lmask[(size_t)d * LW + pidx[p] / 64] |= 1ULL << (pidx[p] % 64); } }
        Ln.clear(); Lm.clear(); for (int n = 2; n <= NMAX; n++) for (int mm = 1; mm < n; mm++) { int x = n, y = mm; while (y) { int t = x % y; x = y; y = t; } if (x == 1) { Ln.push_back(n); Lm.push_back(mm); } }
        LNa2.resize(Ln.size());
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < Ln.size(); i++) { u64 a = (u64)(Ln[i] - Lm[i]) * (Ln[i] + Lm[i]); LNa2[i] = mpz_fdiv_ui(N, a * a); }
        LNp.resize(Lpr.size()); for (size_t i = 0; i < Lpr.size(); i++) LNp[i] = mpz_fdiv_ui(N, Lpr[i]);
    }
    const u32 cap = 1u << 21; const u32 maxcell = MODELEG ? 40000u : 2 * LIM; const u64 maxitem = (u64)maxcell * nP;
    Slot S[2];
#ifndef EMU
    u32 *dP, *dP2, *dN, *doff, *dR, *dS; u64 *dMU; short *dsq, *div_;
    CK(cudaMalloc(&dP, 4 * nP)); CK(cudaMalloc(&dP2, 4 * nP)); CK(cudaMalloc(&dN, 4 * nP)); CK(cudaMalloc(&doff, 4 * nP));
    CK(cudaMalloc(&dR, 4 * nP)); CK(cudaMalloc(&dMU, 8 * nP));
    CK(cudaMalloc(&dsq, 2 * hsq.size())); CK(cudaMalloc(&div_, 2 * hiv.size())); CK(cudaMalloc(&dS, 4 * bitsS.size()));
    u64 *dPT; unsigned char *dIV; u32 *dPO, *dIO;
    CK(cudaMalloc(&dPT, 8 * hPT.size())); CK(cudaMalloc(&dIV, hIV.size())); CK(cudaMalloc(&dPO, 4 * hPO.size())); CK(cudaMalloc(&dIO, 4 * hIO.size()));
    CK(cudaMemcpy(dPT, hPT.data(), 8 * hPT.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dIV, hIV.data(), hIV.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dPO, hPO.data(), 4 * hPO.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dIO, hIO.data(), 4 * hIO.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dP, hP.data(), 4 * nP, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dP2, hP2.data(), 4 * nP, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dN, Np2.data(), 4 * nP, cudaMemcpyHostToDevice)); CK(cudaMemcpy(doff, hsoff.data(), 4 * nP, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dR, hR64.data(), 4 * nP, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dMU, hMU.data(), 8 * nP, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dsq, hsq.data(), 2 * hsq.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(div_, hiv.data(), 2 * hiv.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dS, bitsS.data(), 4 * bitsS.size(), cudaMemcpyHostToDevice));
    Tabs T = {dP, dP2, dN, doff, dR, dMU, dsq, div_, dS, dPT, dIV, dPO, dIO, nP, JL, NSP, cap};
    for (int s = 0; s < 2; s++) {
        CK(cudaMalloc(&S[s].dC, sizeof(Cell) * maxcell)); CK(cudaMalloc(&S[s].dI, sizeof(Item) * maxitem)); CK(cudaMalloc(&S[s].dO, sizeof(Cand) * cap));
        CK(cudaMalloc(&S[s].dcnt, 8)); CK(cudaMallocHost(&S[s].hcnt, 8)); CK(cudaStreamCreate(&S[s].st)); CK(cudaEventCreate(&S[s].e0)); CK(cudaEventCreate(&S[s].e1)); CK(cudaEventCreate(&S[s].e2)); S[s].timed = 0; }
#else
    Tabs T = {hP.data(), hP2.data(), Np2.data(), hsoff.data(), hR64.data(), hMU.data(), hsq.data(), hiv.data(), bitsS.data(), hPT.data(), hIV.data(), hPO.data(), hIO.data(), nP, JL, NSP, cap};
#endif
    auto build = [&](Slot &Z, int mult) {
        double ta = omp_get_wtime(); int slots = 2 * LIM; std::vector<Cell> tmp(slots); std::vector<char> ok(slots, 0);
        #pragma omp parallel
        { mpz_t kN4, b, c, xi; mpz_inits(kN4, b, c, xi, NULL);
#ifdef EMU
          mpz_t kR, bR, cR, xR; mpz_inits(kR, bR, cR, xR, NULL);
#endif
          #pragma omp for schedule(dynamic, 64)
          for (int s = 0; s < slots; s++) {
              int i = s >> 1, w = s & 1; u64 bv;
              int okb = fast_build(N, Nr2[i], mult, i, w, kN4, b, c, xi, bv);
#ifdef EMU
              int okr = build_cell(N, mult, i, w, kR, bR, cR, xR);
              if (okr != okb || (okb && (mpz_cmp(b, bR) || mpz_cmp(c, cR) || mpz_cmp(xi, xR)))) { fprintf(stderr, "cell build mismatch mult %d i %d w %d\n", mult, i, w); exit(1); }
#endif
              if (!okb) continue;
              Cell &C = tmp[s]; C.r = Rr[i]; C.b = bv; C.km = MODE0925 ? (u64)mult * (u64)(4LL * Rp[i] * Rq[i]) : (u64)mult * (u64)(w ? (ll)Rq[i] * Rq[i] - (ll)Rp[i] * Rp[i] : (ll)Rp[i] * Rq[i]);
              size_t cnt = 0; u64 lim[2] = {0, 0}; mpz_export(lim, &cnt, -1, 8, 0, 0, xi);
              if (cnt > 2) { fprintf(stderr, "xi too large\n"); exit(1); }
              C.xlo = lim[0]; C.xhi = lim[1];
              u64 x0 = mpz_fdiv_ui(xi, h_comb[0]), x1 = mpz_fdiv_ui(xi, h_comb[1]), x2 = mpz_fdiv_ui(xi, h_comb[2]);
              u64 c0 = mpz_fdiv_ui(c, h_comb[0]), c1 = mpz_fdiv_ui(c, h_comb[1]), c2 = mpz_fdiv_ui(c, h_comb[2]);
              for (int k = 0; k < NM; k++) { u64 xs = k < 4 ? x0 : (k < 8 ? x1 : x2), cs = k < 4 ? c0 : (k < 8 ? c1 : c2);
                  C.xm[k] = (u32)(xs % h_mods[k]); C.cm[k] = (u32)(cs % h_mods[k]); C.bm[k] = (u32)(bv % h_mods[k]); C.rm[k] = (u32)(C.r % h_mods[k]); }
              C.mult = mult; C.i = i; C.which = w; ok[s] = 1; }
          mpz_clears(kN4, b, c, xi, NULL);
#ifdef EMU
          mpz_clears(kR, bR, cR, xR, NULL);
#endif
        }
        Z.cells.clear(); for (int s = 0; s < slots; s++) if (ok[s]) Z.cells.push_back(tmp[s]);
        Z.mult = mult; tcell += omp_get_wtime() - ta;
    };
    std::vector<Cell> Lq; size_t Lpos = 0; int Lnext = 1;      /* LEG: cells of the current multiplier not yet sent */
    auto leg_build = [&](int mult) {   /* all (cell, root) items of one multiplier, appended to Lq */
        double ta = omp_get_wtime();
        std::vector<u64> QP(LW, 0), QN(LW, 0);
        for (size_t i = 0; i < Lpr.size(); i++) { u64 p = Lpr[i], t = (u64)mult % p * LNp[i] % p;
            if (t && is_qr(t, p)) QP[i / 64] |= 1ULL << (i % 64); if (t && is_qr(p - t, p)) QN[i / 64] |= 1ULL << (i % 64); }
        int nth = omp_get_max_threads(); std::vector<std::vector<Cell>> part(nth);
        #pragma omp parallel
        { mpz_t kN4, S, b, c, xi; mpz_inits(kN4, S, b, c, xi, NULL); std::vector<u64> R; int tid = omp_get_thread_num();
          #pragma omp for schedule(dynamic, 256)
          for (long pi_ = 0; pi_ < (long)Ln.size(); pi_++) {
              u64 n = Ln[pi_], m = Lm[pi_], g = n - m, h = n + m; bool ok = true;
              const u64 *mg = &Lmask[g * LW], *mh = &Lmask[h * LW];
              for (int w = 0; w < LW && ok; w++) if ((mg[w] & ~QP[w]) || (mh[w] & ~QN[w])) ok = false;
              if (!ok) continue;
              u64 a = g * h, a2 = a * a, km = (u64)mult * n * m;
              u64 t = (u64)((unsigned __int128)(km % a) * (LNa2[pi_] % a) % a); if (!t) continue;
              leg_roots(t, g, h, R); if (R.empty()) continue;
              u64 A2 = (u64)((unsigned __int128)(km % a2) * LNa2[pi_] % a2);
              mpz_mul_ui(kN4, N, km); mpz_mul_2exp(kN4, kN4, 2); mpz_sqrt(S, kN4);
              for (size_t ri = 0; ri < R.size(); ri++) { u64 nn = R[ri]; if (std::__gcd(nn, a) != 1) continue;
                  u64 Mr = ((A2 + a2 - (u64)((unsigned __int128)nn * nn % a2)) % a2) / a, qq = (u64)((unsigned __int128)Mr * (u64)invm((ll)nn, (ll)a) % a);
                  u64 bv = 2 * nn + qq * a;
                  mpz_set_ui(b, bv); mpz_mul(c, b, b); mpz_sub(c, kN4, c); mpz_divexact_ui(c, c, a2);
                  mpz_sub_ui(xi, S, bv); mpz_fdiv_q_ui(xi, xi, a2); mpz_add_ui(xi, xi, 1);
                  Cell C; C.r = (u32)a; C.b = bv; C.km = km; C.mult = mult; C.i = (u32)pi_; C.which = (u32)ri;
                  size_t cnt = 0; u64 lim[2] = {0, 0}; mpz_export(lim, &cnt, -1, 8, 0, 0, xi); if (cnt > 2) { fprintf(stderr, "xi too large\n"); exit(1); }
                  C.xlo = lim[0]; C.xhi = lim[1];
                  u64 x0 = mpz_fdiv_ui(xi, h_comb[0]), x1 = mpz_fdiv_ui(xi, h_comb[1]), x2 = mpz_fdiv_ui(xi, h_comb[2]);
                  u64 c0 = mpz_fdiv_ui(c, h_comb[0]), c1 = mpz_fdiv_ui(c, h_comb[1]), c2 = mpz_fdiv_ui(c, h_comb[2]);
                  for (int k = 0; k < NM; k++) { u64 xs = k < 4 ? x0 : (k < 8 ? x1 : x2), cs = k < 4 ? c0 : (k < 8 ? c1 : c2);
                      C.xm[k] = (u32)(xs % h_mods[k]); C.cm[k] = (u32)(cs % h_mods[k]); C.bm[k] = (u32)(bv % h_mods[k]); C.rm[k] = (u32)(C.r % h_mods[k]); }
                  part[tid].push_back(C); } }
          mpz_clears(kN4, S, b, c, xi, NULL); }
        for (auto &P_ : part) Lq.insert(Lq.end(), P_.begin(), P_.end());
        tcell += omp_get_wtime() - ta;
    };
    auto produce = [&](Slot &Z) -> bool {   /* next unit of work: one multiplier (0925 / 161126) or up to maxcell LEG cells */
        if (!MODELEG) { if (Lnext > MULTMAX) return false; build(Z, Lnext++); return true; }
        Z.cells.clear();
        while (Z.cells.size() < maxcell) {
            if (Lpos == Lq.size()) { if (Lnext > MULTMAX) break; Lq.clear(); Lpos = 0; leg_build(Lnext++); continue; }
            size_t take = std::min(Lq.size() - Lpos, (size_t)maxcell - Z.cells.size());
            Z.cells.insert(Z.cells.end(), Lq.begin() + Lpos, Lq.begin() + Lpos + take); Lpos += take;
        }
        if (Z.cells.empty()) return false;
        Z.mult = Z.cells.back().mult; return true;
    };
    auto launch = [&](Slot &Z) {
        u32 ncell = Z.cells.size(); u64 nthr = (u64)ncell * nP; npairs += nthr;
#ifndef EMU
        CK(cudaMemcpyAsync(Z.dC, Z.cells.data(), sizeof(Cell) * ncell, cudaMemcpyHostToDevice, Z.st));
        CK(cudaMemsetAsync(Z.dcnt, 0, 8, Z.st));
        if (nthr) { unsigned g = (unsigned)((nthr + 255) / 256);
            CK(cudaEventRecord(Z.e0, Z.st));
            kA<<<g, 256, 0, Z.st>>>(Z.dC, ncell, T, Z.dI, Z.dcnt);
            CK(cudaEventRecord(Z.e1, Z.st));
            kB<<<(unsigned)((nthr + 127) / 128), 128, 0, Z.st>>>(Z.dC, Z.dI, Z.dcnt, T, Z.dO);
            CK(cudaEventRecord(Z.e2, Z.st)); Z.timed = 1;
        }
        CK(cudaGetLastError());
        CK(cudaMemcpyAsync(Z.hcnt, Z.dcnt, 8, cudaMemcpyDeviceToHost, Z.st));
#else
        double ta = omp_get_wtime();
        Z.items.resize(nthr); u32 ni = 0, nc = 0; Z.cand.resize(cap);
        #pragma omp parallel for schedule(dynamic, 1024)
        for (u64 t = 0; t < nthr; t++) {
            u32 ci = (u32)(t / nP), pi = (u32)(t % nP), cls, xip; const Cell &C = Z.cells[ci];
            int pass = fast_class(C, pi, T, cls, xip);
            ll ref = cell_class(C, hP[pi], hP2[pi], Np2[pi], hsq.data() + hsoff[pi]);
            if (ref != (pass ? (ll)cls : -1)) { fprintf(stderr, "stage A mismatch: cell %u p %u\n", ci, hP[pi]); exit(1); }
            if (pass) { u32 s;
                #pragma omp atomic capture
                s = ni++;
                Z.items[s].ci = ci; Z.items[s].dd = (int)cls - (int)xip; Z.items[s].pi = pi; }
        }
        #pragma omp parallel for schedule(dynamic, 256)
        for (u32 it = 0; it < ni; it++) {
            const Item I = Z.items[it];
            walk(Z.cells[I.ci], I, T, [&](int j) { u32 s;
                #pragma omp atomic capture
                s = nc++;
                if (s < cap) { Z.cand[s].cell = I.ci; Z.cand[s].pi = (unsigned short)I.pi; Z.cand[s].j = (unsigned short)j; } });
        }
        Z.nitems = ni; Z.ncand = nc > cap ? cap : nc; Z.cand.resize(Z.ncand); tgpu += omp_get_wtime() - ta;
#endif
    };
    auto wait = [&](Slot &Z) {
#ifndef EMU
        double ta = omp_get_wtime();
        CK(cudaStreamSynchronize(Z.st)); Z.nitems = Z.hcnt[0]; u32 n = Z.hcnt[1];
        if (Z.timed) { float a_ = 0, b_ = 0; cudaEventElapsedTime(&a_, Z.e0, Z.e1); cudaEventElapsedTime(&b_, Z.e1, Z.e2); tkA += a_; tkB += b_; nlaunch++; Z.timed = 0; }
        if (n > cap) { fprintf(stderr, "warning: %u candidates, only %u kept\n", n, cap); n = cap; }
        Z.ncand = n; Z.cand.resize(n); if (n) CK(cudaMemcpy(Z.cand.data(), Z.dO, sizeof(Cand) * n, cudaMemcpyDeviceToHost));
        tgpu += omp_get_wtime() - ta;
#endif
        nitems += Z.nitems; ncand += Z.ncand;
    };
    int found = 0, fi = 0, fw = 0, fpi = 0, fj = 0, fm = 0, fa = 0; u64 fkey = ~0ULL; mpz_t fg; mpz_init(fg);
    auto check = [&](Slot &Z) {
        double ta = omp_get_wtime(); u32 n = Z.ncand;
        #pragma omp parallel
        { mpz_t kN4, b, c, xi, x, y2, y, g, t; mpz_inits(kN4, b, c, xi, x, y2, y, g, t, NULL);
          #pragma omp for schedule(dynamic, 16)
          for (u32 k = 0; k < n; k++) {
              const Cell &C = Z.cells[Z.cand[k].cell];
              u32 pi = Z.cand[k].pi, p = hP[pi], p2 = hP2[pi]; u64 bv;
              u64 key = ((u64)C.i << 40) | ((u64)(C.which & 255) << 32) | ((u64)pi << 20) | Z.cand[k].j;
              ll cls = cell_class(C, p, p2, Np2[pi], hsq.data() + hsoff[pi]); if (cls < 0) continue;
              cell_bcx(N, C, kN4, b, c, xi); (void)bv;
              mpz_fdiv_q_ui(x, xi, p2); mpz_mul_ui(x, x, p2); mpz_add_ui(x, x, (u64)cls + (u64)Z.cand[k].j * p2);
              u64 r2 = (u64)C.r * C.r;
              mpz_mul(y2, x, x); mpz_mul_ui(y2, y2, r2); mpz_mul(t, b, x); mpz_addmul_ui(y2, t, 2); mpz_sub(y2, y2, c);
              if (mpz_sgn(y2) < 0 || !mpz_perfect_square_p(y2)) continue;
              mpz_sqrt(y, y2); mpz_mul_ui(t, x, r2); mpz_add(t, t, b); mpz_mul_ui(g, y, C.r); mpz_sub(g, g, t); mpz_gcd(g, g, N);
              if (mpz_cmp_ui(g, 1) > 0 && mpz_cmp(g, N) < 0) {
                  #pragma omp critical
                  { if (!found || (int)C.mult < fm || ((int)C.mult == fm && key < fkey)) { found = 1; fkey = key; fm = C.mult; fa = C.r; fi = C.i + 1; fw = C.which; fpi = p; fj = Z.cand[k].j; mpz_set(fg, g); } }
              }
          }
          mpz_clears(kN4, b, c, xi, x, y2, y, g, t, NULL); }
        tver += omp_get_wtime() - ta;
    };
    int cur = 0, m = 0, more = produce(S[cur]);
    if (more) launch(S[cur]);
    while (more) {
        bool nxt = produce(S[cur ^ 1]);
        wait(S[cur]);
        if (nxt) launch(S[cur ^ 1]);
        check(S[cur]); m = S[cur].mult;
        if (found || !nxt) break;
        cur ^= 1;
    }
    if (found) m = fm;
#ifndef EMU
    CK(cudaDeviceSynchronize());
#endif
    double el = omp_get_wtime() - t0;
    if (found && MODELEG) gmp_printf(" mult =: %d n_ =: %d m_ =: %d a =: %d root =: %d p =: %d j =: %d factor =: %Zd\n", m, Ln[fi - 1], Lm[fi - 1], fa, fw, fpi, fj, fg);
    else if (found) gmp_printf(" mult =: %d i =: %d r =: %d k =: %s p =: %d j =: %d factor =: %Zd\n", m, fi, Rr[fi - 1], MODE0925 ? (fw ? "4pq f=1" : "4pq f=0") : (fw ? "q^2-p^2" : "pq"), fpi, fj, fg);
    else printf(" no factor found\n");
    printf("time = %.3f s  (cells %.2f s, %s %.2f s, checks %.2f s [cells+checks overlap the gpu]; mults tried up to %d; pairs passing %.1f%%; %llu candidates)\n",
           el, tcell,
#ifdef EMU
           "sim",
#else
           "gpu wait",
#endif
           tgpu, tver, m, npairs ? 100.0 * nitems / npairs : 0.0, ncand);
#ifndef EMU
    if (nlaunch) printf("kernels: stage A %.3f ms, stage B %.3f ms per multiplier (%ld multipliers timed)\n", tkA / nlaunch, tkB / nlaunch, nlaunch);
#endif
    fflush(stdout);
#ifndef EMU
    for (int s = 0; s < 2; s++) { cudaFree(S[s].dC); cudaFree(S[s].dI); cudaFree(S[s].dO); cudaFree(S[s].dcnt); cudaFreeHost(S[s].hcnt); cudaStreamDestroy(S[s].st); cudaEventDestroy(S[s].e0); cudaEventDestroy(S[s].e1); cudaEventDestroy(S[s].e2); }
    cudaFree(dP); cudaFree(dP2); cudaFree(dN); cudaFree(doff); cudaFree(dR); cudaFree(dMU); cudaFree(dsq); cudaFree(div_); cudaFree(dS); cudaFree(dPT); cudaFree(dIV); cudaFree(dPO); cudaFree(dIO);
#endif
    mpz_clear(fg); return el;
}

int main(int argc, char **argv) {
    char *e;
    if ((e = getenv("MULTMAX"))) MULTMAX = atoi(e); if ((e = getenv("LIM"))) { LIM = atoi(e); envL = 1; }
    if ((e = getenv("END"))) { END = atoi(e); envE = 1; } if ((e = getenv("JL"))) { JL = atoi(e); envJ = 1; }
    if ((e = getenv("CELLS")) && !strcmp(e, "0925")) { MODE0925 = 1; if (!getenv("MULTMAX")) MULTMAX = 135000; }
    if ((e = getenv("CELLS")) && !strcmp(e, "LEG")) { MODELEG = 1; if (!getenv("MULTMAX")) MULTMAX = 135000; }
    if ((e = getenv("NMAX"))) { NMAX = atoi(e); envNM = 1; } if (MODELEG && envNM && (NMAX < 2 || NMAX > 20000)) { fprintf(stderr, "NMAX out of range\n"); return 1; }
    if ((e = getenv("NSP"))) { NSP = atoi(e); envN = 1; } if (NSP < 9) NSP = 9; if (NSP > NSPMAX) NSP = NSPMAX;
    init_tables();
    if (argc < 2) { fprintf(stderr, "usage: %s A B | N | file.txt | --gen DIGITS COUNT [seed]\n", argv[0]); return 1; }
    mpz_t N, A, B; mpz_inits(N, A, B, NULL); double tot = 0; int cnt = 0;
    if (!strcmp(argv[1], "--gen")) {
        int D = atoi(argv[2]), C = argc > 3 ? atoi(argv[3]) : 10; unsigned long seed = argc > 4 ? strtoul(argv[4], 0, 10) : 1;
        gmp_randstate_t rs; gmp_randinit_default(rs); gmp_randseed_ui(rs, seed);
        mpz_t lo, span, ten, hi; mpz_inits(lo, span, ten, hi, NULL); int h1 = D / 2, h2 = D - h1;
        mpz_ui_pow_ui(ten, 10, D - 1); mpz_ui_pow_ui(hi, 10, D);
        for (int k = 0; k < C; k++) {
            do { mpz_ui_pow_ui(lo, 10, h1 - 1); mpz_mul_ui(span, lo, 9); mpz_urandomm(A, rs, span); mpz_add(A, A, lo); mpz_nextprime(A, A);
                 mpz_ui_pow_ui(lo, 10, h2 - 1); mpz_mul_ui(span, lo, 9); mpz_urandomm(B, rs, span); mpz_add(B, B, lo); mpz_nextprime(B, B);
                 mpz_mul(N, A, B); } while (mpz_cmp(N, ten) < 0 || mpz_cmp(N, hi) >= 0 || mpz_cmp(A, B) == 0);
            gmp_printf("== %Zd x %Zd\n", A, B); tot += factor_one(N); cnt++;
        }
    } else if (argc >= 3) {
        mpz_set_str(A, argv[1], 10); mpz_set_str(B, argv[2], 10); mpz_mul(N, A, B); tot += factor_one(N); cnt++;
    } else {
        FILE *f = fopen(argv[1], "r");
        if (!f) { mpz_set_str(N, argv[1], 10); tot += factor_one(N); cnt++; }
        else { char line[4096]; while (fgets(line, sizeof line, f)) { char s1[2048], s2[2048]; char *l = line; while (*l == '[' || *l == ' ') l++;
                for (char *c = l; *c; c++) if (*c == ',' || *c == ']') *c = ' ';
                int n = sscanf(l, "%2047s %2047s", s1, s2);
                if (n < 1 || s1[0] == '#') continue; mpz_set_str(N, s1, 10); if (n == 2) { mpz_set_str(B, s2, 10); mpz_mul(N, N, B); }
                tot += factor_one(N); cnt++; } fclose(f); }
    }
    if (cnt > 1) printf("TOTAL %d numbers  %.2f s  mean %.3f s\n", cnt, tot, tot / cnt);
    return 0;
}
