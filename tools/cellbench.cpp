// cellbench.cpp - CPU cost of building (n^2-m^2, n m) cells with the "free information" scheme:
//   per multiplier M: Legendre masks of MN and -MN at primes < 1600; roots of MN mod g and -MN mod h for every
//   g, h < 1600 (prime-power roots + CRT, once per value); per cell a bitmask liveness test; per live cell
//   roots = m * CRT(r_g, r_h); per root the cell constant b (as the GPU cell builder needs).
// Cells: n <= NMAX, 1 <= m < n, gcd(n,m) = 1, n - m odd (a odd).  Usage: ./cellbench NMAX M1 M2 < "N P Q" line
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <chrono>
#include <algorithm>
typedef unsigned long long u64; typedef long long ll; typedef unsigned __int128 u128;
static u64 mulm(u64 a, u64 b, u64 m) { return (u64)((u128)a * b % m); }
static u64 powm(u64 b, u64 e, u64 m) { u64 r = 1 % m; b %= m; while (e) { if (e & 1) r = mulm(r, b, m); b = mulm(b, b, m); e >>= 1; } return r; }
static ll inv(ll a, ll m) { ll g = m, x = 0, x1 = 1, a1 = ((a % m) + m) % m; while (a1) { ll q = g / a1, t = g - q * a1; g = a1; a1 = t; t = x - q * x1; x = x1; x1 = t; } return ((x % m) + m) % m; }
static u64 sqrtp(u64 a, u64 p) { a %= p; if (!a) return 0; u64 R;
    if (p % 4 == 3) R = powm(a, (p + 1) / 4, p);
    else { u64 q = p - 1, s = 0; while (!(q & 1)) { q >>= 1; s++; } u64 z = 2; while (powm(z, (p - 1) / 2, p) != p - 1) z++;
        u64 M = s, c = powm(z, q, p), t = powm(a, q, p); R = powm(a, (q + 1) / 2, p);
        while (t != 1) { u64 i = 0, tt = t; while (tt != 1) { tt = mulm(tt, tt, p); i++; } u64 b = c; for (u64 j = 0; j < M - i - 1; j++) b = mulm(b, b, p); M = i; c = mulm(b, b, p); t = mulm(t, c, p); R = mulm(R, b, p); } }
    return R; }
int main(int argc, char **argv) {
    int NMAX = atoi(argv[1]); long M1 = atol(argv[2]), M2 = atol(argv[3]);
    char Ns[200], Ps[100], Qs[100]; if (scanf("%s %s %s", Ns, Ps, Qs) != 3) return 1;
    u128 P = 0, Q = 0; for (char *c = Ps; *c; c++) P = P * 10 + (*c - '0'); for (char *c = Qs; *c; c++) Q = Q * 10 + (*c - '0');
    auto Nmod = [&](u64 m) { return mulm((u64)(P % m), (u64)(Q % m), m); };
    const int D = 2 * NMAX;   // g, h < 2*NMAX
    std::vector<int> spf(D + 1, 0); for (int i = 2; i <= D; i++) if (!spf[i]) for (int j = i; j <= D; j += i) if (!spf[j]) spf[j] = i;
    std::vector<int> pr; for (int i = 3; i <= D; i++) if (spf[i] == i) pr.push_back(i);
    std::vector<int> pidx(D + 1, -1); for (size_t i = 0; i < pr.size(); i++) pidx[pr[i]] = (int)i;
    int W = (int)(pr.size() + 63) / 64;
    std::vector<std::vector<u64>> pmask(D + 1, std::vector<u64>(W, 0));   // prime mask of each d
    std::vector<std::vector<std::pair<int,int>>> fac(D + 1);
    for (int d = 2; d <= D; d++) { int v = d; while (v > 1) { int p = spf[v], e = 0; while (v % p == 0) { v /= p; e++; } fac[d].push_back({p, e}); if (p > 2) pmask[d][pidx[p] / 64] |= 1ULL << (pidx[p] % 64); } }
    std::vector<u64> Nm(pr.size()); for (size_t i = 0; i < pr.size(); i++) Nm[i] = Nmod(pr[i]);
    double tPre = 0, tCells = 0, tRoots = 0; u64 items = 0, live = 0, cellsTot = 0;
    std::vector<std::vector<u64>> Rpos(D + 1), Rneg(D + 1);
    for (long M = M1; M <= M2; M++) {
        auto t0 = std::chrono::steady_clock::now();
        // 1) Legendre masks and prime-power roots of MN and -MN
        std::vector<u64> QRp(W, 0), QRn(W, 0);
        std::vector<u64> rp(D + 1, 0), rn(D + 1, 0);       // a root of +-MN mod each prime power p^e <= D (indexed by p^e)
        for (size_t i = 0; i < pr.size(); i++) { u64 p = pr[i], t = mulm(M % p, Nm[i], p);
            if (t && powm(t, (p - 1) / 2, p) == 1) QRp[i / 64] |= 1ULL << (i % 64);
            if (t && powm(p - t, (p - 1) / 2, p) == 1) QRn[i / 64] |= 1ULL << (i % 64); }
        for (size_t i = 0; i < pr.size(); i++) { u64 p = pr[i];
            for (int sgn = 0; sgn < 2; sgn++) { bool ok = sgn ? (QRn[i / 64] >> (i % 64)) & 1 : (QRp[i / 64] >> (i % 64)) & 1; if (!ok) continue;
                for (u64 pe = p; pe <= (u64)D; pe *= p) { u64 t = mulm(M % pe, Nmod(pe), pe); if (sgn) t = (pe - t) % pe;
                    u64 r = sqrtp(t % p, p), pk = p; while (pk < pe) { pk *= p; u64 f = (u64)(((u128)r * r + pk - t % pk) % pk); r = (u64)(((u128)r + pk - mulm(f, (u64)inv((ll)(2 * r % pk), (ll)pk), pk)) % pk); }
                    (sgn ? rn : rp)[pe] = r; } } }
        // 2) root lists for every odd d <= D (CRT over its prime powers), once per value
        for (int d = 1; d <= D; d++) {
            for (int sgn = 0; sgn < 2; sgn++) { auto &out = (sgn ? Rneg : Rpos)[d]; out.clear(); if (d % 2 == 0) continue;
                const auto &QR = sgn ? QRn : QRp; bool ok = true; for (int w = 0; w < W; w++) if (pmask[d][w] & ~QR[w]) ok = false; if (!ok) continue;
                out.push_back(0); u64 mod = 1;
                for (auto &pe_ : fac[d]) { u64 pe = 1; for (int e = 0; e < pe_.second; e++) pe *= pe_.first; u64 r = (sgn ? rn : rp)[pe];
                    std::vector<u64> nx; u64 i1 = (u64)inv((ll)(mod % pe), (ll)pe);
                    for (u64 x : out) for (u64 y : {r, (pe - r) % pe}) { u64 k = mulm((y + pe - x % pe) % pe, i1, pe); nx.push_back(x + mod * k); if (r == 0) break; }
                    out.swap(nx); mod *= pe; } } }
        auto t1 = std::chrono::steady_clock::now();
        // 3) cells: liveness test, then roots = m * CRT(r_g, r_h), then b per root
        for (int n = 2; n <= NMAX; n++) for (int m = 1; m < n; m++) {
            if (((n - m) & 1) == 0 || std::__gcd(n, m) != 1) continue;
            cellsTot++;
            int g = n - m, h = n + m; bool ok = true;
            for (int w = 0; w < W && ok; w++) if ((pmask[g][w] & ~QRp[w]) || (pmask[h][w] & ~QRn[w])) ok = false;
            if (!ok || Rpos[g].empty() || Rneg[h].empty()) continue;
            live++;
            u64 a = (u64)g * h, a2 = a * a, ih = (u64)inv(g % h, h), km = (u64)M * n * m;
            u64 A2 = mulm(km % a2, Nmod(a2), a2);
            for (u64 rg : Rpos[g]) for (u64 rh : Rneg[h]) {
                u64 x = rg + (u64)g * mulm((rh + h - rg % h) % h, ih, h);
                u64 nn = mulm(m, x, a);                                  // root of kN mod a
                u64 Mq = ((A2 + a2 - mulm(nn, nn, a2)) % a2) / a; u64 q = mulm(Mq % a, (u64)inv((ll)nn, (ll)a), a);
                volatile u64 b = a * q + 2 * nn; (void)b; items++; }
        }
        auto t2 = std::chrono::steady_clock::now();
        tPre += std::chrono::duration<double>(t1 - t0).count(); tCells += std::chrono::duration<double>(t2 - t1).count();
    }
    long nm_ = M2 - M1 + 1;
    printf("NMAX %d, multipliers %ld..%ld: cells/mult %llu, live/mult %.0f, items/mult %.0f\n", NMAX, M1, M2, cellsTot / nm_, (double)live / nm_, (double)items / nm_);
    printf("CPU per multiplier: tables+root lists %.3f ms, cells+roots+b %.3f ms, total %.3f ms  (%.1f ns per item)\n",
           1e3 * tPre / nm_, 1e3 * tCells / nm_, 1e3 * (tPre + tCells) / nm_, 1e9 * (tPre + tCells) / items);
}
