// sim2.cpp - exact first-hit simulator for two cell families, counting the work items tried until the first hit.
//   LEG  : IFP_Algo_011226_ (this PARI code): multiplier outer; cells n_=1..NMAX, m_=1..n_-1; a = n_^2-m_^2, k = multiplier*n_*m_;
//          roots of kN mod a found as in the GP code (z-loop, both n and a-n, duplicates included or not); stage A class
//          from PARI's root table (roots.txt) if present; xi = floor((-b+2sqrt(kN))/a^2).
//   0925 : the GPU code's 0925 cells (r = p^2+q^2 prime, k = 4pq*mult), LIM cells, smallest root, as in sim.cpp.
// A hit at (cell, root b, prime p') <=> 4kN = d*e, d = d1*A, e = d2*B ({A,B} = {P,Q}), d1 d2 = 4k, both even,
//   a | (e-d)/2, T = (d+e)/2 = b (mod a^2), x = (T-b)/a^2 = cls(p') (mod p'^2), 0 <= j <= JL.
// Usage: ./sim2 LEG|0925 END JL MCAP [NMAX|LIM] [dups 0/1]  < ref (N P Q ...)
// Output per number: idx firstHitMultiplier itemsTried(distinct roots) itemsTriedWithDuplicates  hitCell(n_ m_ or r)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <map>
#include <algorithm>
typedef unsigned long long u64; typedef long long ll; typedef unsigned __int128 u128;
static u64 mulm(u64 a, u64 b, u64 m) { return (u64)((u128)a * b % m); }
static u64 powm(u64 b, u64 e, u64 m) { u64 r = 1 % m; b %= m; while (e) { if (e & 1) r = mulm(r, b, m); b = mulm(b, b, m); e >>= 1; } return r; }
static ll inv(ll a, ll m) { ll g = m, x = 0, x1 = 1, a1 = ((a % m) + m) % m; while (a1) { ll q = g / a1, t = g - q * a1; g = a1; a1 = t; t = x - q * x1; x = x1; x1 = t; } return ((x % m) + m) % m; }
static bool isprime(u64 n) { if (n < 2) return false; for (u64 d = 2; d * d <= n; d++) if (n % d == 0) return false; return true; }
static int jacobi(u64 a, u64 n) { int r = 1; a %= n; while (a) { while (!(a & 1)) { a >>= 1; u64 t = n & 7; if (t == 3 || t == 5) r = -r; } std::swap(a, n); if ((a & 3) == 3 && (n & 3) == 3) r = -r; a %= n; } return n == 1 ? r : 0; }
static int kron(u64 x8a, u64 a) {   // Kronecker symbol (x/a), x given mod 8a
    if (a == 1) return 1; int r = 1; while (!(a & 1)) { if (!(x8a & 1)) return 0; u64 t = x8a & 7; if (t == 3 || t == 5) r = -r; a >>= 1; }
    if (a == 1) return r; return r * jacobi(x8a % a, a); }
static u64 sqrtsmall(u64 a, u64 p) { a %= p; for (u64 s = 1; s <= p / 2; s++) if (s * s % p == a) return s; return 0; }

static u64 sqrtp(u64 a, u64 p) { a %= p; if (!a) return 0; u64 R;
    if (p % 4 == 3) R = powm(a, (p + 1) / 4, p);
    else { u64 q = p - 1, s = 0; while (!(q & 1)) { q >>= 1; s++; } u64 z = 2; while (powm(z, (p - 1) / 2, p) != p - 1) z++;
        u64 M = s, c = powm(z, q, p), t = powm(a, q, p); R = powm(a, (q + 1) / 2, p);
        while (t != 1) { u64 i = 0, tt = t; while (tt != 1) { tt = mulm(tt, tt, p); i++; } u64 b = c; for (u64 j = 0; j < M - i - 1; j++) b = mulm(b, b, p); M = i; c = mulm(b, b, p); t = mulm(t, c, p); R = mulm(R, b, p); } }
    return R; }
// all square roots of t modulo a (t coprime to a), via prime-power roots and CRT; empty if none
static std::vector<u64> rootsmod(u64 t, u64 a, const std::vector<int> &spf) {
    std::vector<u64> R{0}; u64 mod = 1; u64 v = a;
    while (v > 1) { u64 p = spf[v], pe = 1; int e = 0; while (v % p == 0) { v /= p; pe *= p; e++; }
        std::vector<u64> rr; u64 tp = t % pe;
        if (p == 2) { for (u64 x = 1; x < pe; x += 2) if (x * x % pe == tp) rr.push_back(x); }
        else { if (tp % p == 0) return {}; if (powm(tp % p, (p - 1) / 2, p) != 1) return {};
            u64 r = sqrtp(tp % p, p), pk = p;
            for (int k = 1; k < e; k++) { pk *= p; u64 f = (u64)(((u128)r * r + pk - tp % pk) % pk); r = (u64)(((u128)r + pk - mulm(f, (u64)inv((ll)(2 * r % pk), (ll)pk), pk)) % pk); }
            rr.push_back(r); if (pe - r != r) rr.push_back(pe - r); }
        if (rr.empty()) return {};
        std::vector<u64> NR; u64 nm = mod * pe; u64 i1 = (u64)inv((ll)(mod % pe), (ll)pe);
        for (u64 x : R) for (u64 y : rr) { u64 k = mulm((y + pe - x % pe) % pe, i1, pe); NR.push_back((x + mod * k) % nm); }
        R.swap(NR); mod = nm; }
    return R; }
int main(int argc, char **argv) {
    bool legf = !strcmp(argv[1], "LEGF"), dec = !strcmp(argv[1], "DEC"); bool leg = !strcmp(argv[1], "LEG") || legf || dec; int END = atoi(argv[2]), JL = atoi(argv[3]); long MCAP = atol(argv[4]);
    int NMAX = argc > 5 ? atoi(argv[5]) : 45; int LIM = NMAX; bool dups = argc > 6 ? atoi(argv[6]) : 1;
    // PARI root table
    std::map<u64, std::vector<int>> proot; { FILE *f = fopen("roots.txt", "r"); if (f) { u64 q, t, s; while (fscanf(f, "%llu %llu %llu", &q, &t, &s) == 3) { auto &v = proot[q]; if (v.empty()) v.assign(q, 0); v[t] = (int)s; } fclose(f); } }
    fprintf(stderr, "PARI root table: %s\n", proot.empty() ? "absent (using smaller root)" : "loaded");
    std::vector<u64> PR; for (u64 p = 3; p <= (u64)END; p += 2) if (isprime(p)) PR.push_back(p);
    const int SPFN = 4000000; std::vector<int> spf(SPFN + 1, 0);
    for (int i = 2; i <= SPFN; i++) if (!spf[i]) for (int j = i; j <= SPFN; j += i) if (!spf[j]) spf[j] = i;
    // cells: (a, kcell factors list)
    struct Cell { u64 a; u64 k1, k2; int n_, m_; };
    std::map<std::pair<int,int>, std::vector<u64>> rootcache;
    std::vector<Cell> cells;
    if (leg) { for (int n = 1; n <= NMAX; n++) for (int m = 1; m < n; m++) cells.push_back({(u64)(n * n - m * m), (u64)n, (u64)m, n, m}); }
    else { for (u64 r = 5; (int)cells.size() < LIM; r += 4) if (isprime(r)) for (u64 p = 1; 2 * p * p < r; p++) { u64 q2 = r - p * p, q = (u64)sqrtl((long double)q2); while (q * q > q2) q--; while ((q + 1) * (q + 1) <= q2) q++;
            if (q * q == q2 && q > p) { cells.push_back({r, 4 * p, q, (int)p, (int)q}); break; } } }
    char Ps[100], Qs[100], Ns[200], line[1000]; int idx = 0;
    while (fgets(line, sizeof line, stdin)) {
        if (sscanf(line, "%s %s %s", Ns, Ps, Qs) != 3) continue;
        u128 P = 0, Q = 0; for (char *c = Ps; *c; c++) P = P * 10 + (*c - '0'); for (char *c = Qs; *c; c++) Q = Q * 10 + (*c - '0');
        auto Nmod = [&](u64 m) { return mulm((u64)(P % m), (u64)(Q % m), m); };
        long double dP = strtold(Ps, 0), dQ = strtold(Qs, 0), lP = logl(dP), lQ = logl(dQ), lN = lP + lQ;
        long hitM = -1; u64 items = 0, itemsDup = 0; int hn = 0, hm = 0;
        for (long mult = 1; mult <= MCAP && hitM < 0; mult++) {
            std::vector<Cell> cl;
            if (dec) { long L = mult - 1; for (long st = 0; st <= L; st++) for (auto &C0 : cells) { u64 a = C0.a; cl.push_back({a, (u64)C0.m_ + (u64)st * a, (u64)C0.n_ + (u64)(L - st) * a, C0.n_, C0.m_}); } }
            else cl = cells;
            for (auto &C : cl) {
                if (hitM >= 0) break;
                u64 a = C.a, a2 = a * a, km = (dec ? 1 : (u64)mult) * C.k1 * C.k2;
                // roots b of 4kN mod a^2 (list), in code order
                std::vector<u64> bs; int nraw = 0;
                if (legf || dec) {
                    if (a < 3) continue;
                    u64 t = mulm(km % a, Nmod(a), a);
                    auto key = std::make_pair(C.n_, C.m_); std::vector<u64> rts;
                    if (dec) { auto it = rootcache.find(key); if (it == rootcache.end()) it = rootcache.emplace(key, rootsmod(t, a, spf)).first; rts = it->second; }
                    else rts = rootsmod(t, a, spf);
                    for (u64 nn : rts) { nraw++; if (std::__gcd(nn, a) != 1) continue;
                        u64 A2 = mulm(km % a2, Nmod(a2), a2); u64 M = ((A2 + a2 - mulm(nn, nn, a2)) % a2) / a; u64 q = mulm(M % a, (u64)inv((ll)(nn % a), (ll)a), a);
                        bs.push_back(a * q + 2 * nn); }
                } else if (leg) {
                    u64 x8 = mulm(km % (8 * a), Nmod(8 * a), 8 * a); if (kron(x8, a) != 1) continue;
                    u64 mn = mulm(km % a, Nmod(a), a);
                    std::vector<u64> seen;
                    for (u64 z = 1; z <= a / 2; z++) { u64 n2 = mn + a * z, s = (u64)sqrtl((long double)n2); while (s * s > n2) s--; while ((s + 1) * (s + 1) <= n2) s++;
                        if (s * s != n2) continue;
                        for (int sg = 0; sg < 2; sg++) { u64 nn = sg ? a - s : s; nraw++;
                            if (std::find(seen.begin(), seen.end(), nn % a) != seen.end() && !dups) continue; seen.push_back(nn % a);
                            u64 A2 = mulm(km % a2, Nmod(a2), a2); u64 M = ((A2 + a2 - nn * nn % a2) % a2) / a; u64 q = mulm(M % a, (u64)inv((ll)(nn % a), (ll)a), a);
                            bs.push_back(a * q + 2 * nn); } }
                } else {
                    u64 Na = Nmod(a2), am = mulm(km % a, Na % a, a); if (!am) continue; if (powm(am, (a - 1) / 2, a) != 1) continue;
                    u64 n0 = sqrtsmall(am, a);
                    for (int w = 0; w < 2; w++) { u64 n = w ? a - n0 : n0; u64 A2 = mulm(km % a2, Na, a2); u64 Mr = ((A2 + a2 - n * n % a2) % a2) / a; u64 qq = mulm(Mr, (u64)inv((ll)n, (ll)a), a); bs.push_back(2 * n + qq * a); nraw++; }
                }
                itemsDup += nraw;
                // divisors of 4*km
                u64 fp[40]; int fe[40], nf = 0;
                auto addf = [&](u64 v) { while (v > 1) { u64 p = v <= (u64)SPFN ? (u64)spf[v] : 0; if (!p) { for (u64 d = 2; d * d <= v; d++) if (v % d == 0) { p = d; break; } if (!p) p = v; } int e = 0; while (v % p == 0) { v /= p; e++; } int j = 0; while (j < nf && fp[j] != p) j++; if (j == nf) { fp[nf] = p; fe[nf] = 0; nf++; } fe[j] += e; } };
                addf(4); if (!dec) addf((u64)mult); addf(C.k1); addf(C.k2);
                static u64 dvv[400000]; static double dlg[400000]; int nd = 1; dvv[0] = 1; dlg[0] = 0;
                for (int t = 0; t < nf; t++) { int s0n = nd; double lp = log((double)fp[t]); u64 pw = 1; double lw = 0; for (int e = 1; e <= fe[t]; e++) { pw *= fp[t]; lw += lp; for (int u = 0; u < s0n; u++) { dvv[nd] = dvv[u] * pw; dlg[nd] = dlg[u] + lw; nd++; } } }
                u64 tot = 4 * km; double ltot = log((double)tot), dPQ = (double)(lP - lQ);
                long double l4kN = logl(4.0L) + logl((long double)km) + lN;
                double Lm = (double)(sqrtl(8.0L * (long double)a2 * (JL + 2) * (long double)END * END / expl(0.5L * l4kN)) * 1.05L) + 1e-12;
                for (size_t bi = 0; bi < bs.size() && hitM < 0; bi++) {
                    items++;
                    u64 b = bs[bi];
                    for (int di = 0; di < nd && hitM < 0; di++) { u64 d1 = dvv[di], d2 = tot / d1; if ((d1 & 1) || (d2 & 1)) continue;
                        double ld0 = 2 * dlg[di] - ltot; if (fabs(ld0 + dPQ) > Lm && fabs(ld0 - dPQ) > Lm) continue;
                        for (int o = 0; o < 2 && hitM < 0; o++) {
                            double L = ld0 + (o ? -dPQ : dPQ); if (fabs(L) > Lm) continue;
                            const u128 A = o ? Q : P, B = o ? P : Q;
                            u64 m2a = 2 * a; if (((u64)(mulm(d2 % m2a, (u64)(B % m2a), m2a) + m2a - mulm(d1 % m2a, (u64)(A % m2a), m2a))) % m2a) continue;
                            u64 m = 2 * a2; u64 Tm = ((mulm(d1 % m, (u64)(A % m), m) + mulm(d2 % m, (u64)(B % m), m)) % m) / 2;
                            if (Tm != b % a2) continue;
                            long double dd_ = (long double)d1 * (o ? dQ : dP), ee = (long double)d2 * (o ? dP : dQ), D = ee - dd_;
                            long double xdiff = D * D / (2.0L * powl(sqrtl(dd_) + sqrtl(ee), 2)) / (long double)a2;
                            for (u64 pp : PR) { if (a % pp == 0) continue; u64 p2 = pp * pp; if (xdiff / p2 > JL + 1.5L) continue;
                                u64 kNp2 = mulm(km % p2, Nmod(p2), p2), ap = kNp2 % pp; if (!ap) continue; if (powm(ap, (pp - 1) / 2, pp) != 1) continue;
                                auto itp = proot.find(pp); u64 s0 = (!leg || legf || dec || itp == proot.end()) ? sqrtsmall(ap, pp) : (u64)itp->second[ap];
                                const ll P2 = (ll)p2, PP = (ll)pp; ll e_ = (((ll)(s0 * s0) - (ll)kNp2) % P2 + P2) % P2 / PP;
                                ll sk = (((ll)s0 - (e_ % PP) * inv(2 * (ll)s0 % PP, PP) % PP * PP) % P2 + P2) % P2;
                                ll cls = (ll)mulm((u64)(((2 * sk - (ll)(b % p2)) % P2 + P2) % P2), (u64)inv((ll)(a2 % p2), P2), p2);
                                u64 m2p = 2 * p2; u64 T2 = ((mulm(d1 % m2p, (u64)(A % m2p), m2p) + mulm(d2 % m2p, (u64)(B % m2p), m2p)) % m2p) / 2;   // T mod p^2 (T = (d+e)/2)
                                u64 xm = mulm((T2 + p2 - b % p2) % p2, (u64)inv((ll)(a2 % p2), (ll)p2), p2);            // x = (T-b)/a^2 mod p^2 (gcd(a,p)=1)
                                if ((ll)xm != cls) continue;
                                long double jest = xdiff / p2; if (jest >= -1.0L && jest <= JL + 1.0L) { hitM = mult; hn = C.n_; hm = C.m_; break; } }
                        }
                    }
                }
            }
        }
        printf("%d %ld %llu %llu %d %d\n", idx++, hitM, items, itemsDup, hn, hm); fflush(stdout);
    }
}
