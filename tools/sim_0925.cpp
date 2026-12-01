// sim.cpp - exact "oracle" simulation of which multiplier first gives a hit, for the 0925 cell search and for an
// odd-kN cell family, using the known factors P, Q of each N.  No big integers: all exact tests are modular.
// A hit at (mult, cell, root, p') exists iff 4kN = d*e with d = delta1*P', e = delta2*Q' (P',Q' = P,Q in either order),
// delta1*delta2 = 4*km, both even, r | (e-d)/2, T = (d+e)/2 = b (mod r^2) for one of the cell's two roots b,
// x = (T-b)/r^2 = cls(p') (mod p'^2) for some prime p' <= END (stage A class), and 0 <= j <= JL.
// Usage: ./sim MODE(0925|ODD) LIM END JL MCAP < ref.txt   (ref lines: N P Q ...)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
typedef unsigned long long u64; typedef long long ll; typedef unsigned __int128 u128;
static u64 mulm(u64 a, u64 b, u64 m) { return (u64)((u128)a * b % m); }
static u64 powm(u64 b, u64 e, u64 m) { u64 r = 1 % m; b %= m; while (e) { if (e & 1) r = mulm(r, b, m); b = mulm(b, b, m); e >>= 1; } return r; }
static ll inv(ll a, ll m) { ll g = m, x = 0, x1 = 1, a1 = ((a % m) + m) % m; while (a1) { ll q = g / a1, t = g - q * a1; g = a1; a1 = t; t = x - q * x1; x = x1; x1 = t; } return ((x % m) + m) % m; }
static u64 smod(const std::string &s, u64 m) { u128 r = 0; for (char c : s) r = (r * 10 + (c - '0')) % m; return (u64)r; }
static u64 sqrtp(u64 a, u64 p) {   // smaller square root mod prime p (Tonelli-Shanks), a QR
    a %= p; if (!a) return 0; u64 R;
    if (p % 4 == 3) R = powm(a, (p + 1) / 4, p);
    else { u64 q = p - 1, s = 0; while (!(q & 1)) { q >>= 1; s++; } u64 z = 2; while (powm(z, (p - 1) / 2, p) != p - 1) z++;
        u64 M = s, c = powm(z, q, p), t = powm(a, q, p); R = powm(a, (q + 1) / 2, p);
        while (t != 1) { u64 i = 0, tt = t; while (tt != 1) { tt = mulm(tt, tt, p); i++; }
            u64 b = c; for (u64 j = 0; j < M - i - 1; j++) b = mulm(b, b, p); M = i; c = mulm(b, b, p); t = mulm(t, c, p); R = mulm(R, b, p); } }
    return R < p - R ? R : p - R; }
static bool isprime(u64 n) { if (n < 2) return false; for (u64 d = 2; d * d <= n; d++) if (n % d == 0) return false; return true; }

int main(int argc, char **argv) {
    bool odd = !strcmp(argv[1], "ODD"); int ifam = !strcmp(argv[1], "IFAM") ? 1 : !strcmp(argv[1], "IFAM4") ? 4 : 0; int LIM = atoi(argv[2]), END = atoi(argv[3]), JL = atoi(argv[4]); long MCAP = atol(argv[5]);
    std::vector<u64> R, Pc, Qc;                       // cells: r = q^2 + p^2 (smallest p), as in init_tables
    for (u64 r = 5; (int)R.size() < LIM; r += 4) if (isprime(r)) {
        for (u64 p = 1; 2 * p * p < r; p++) { u64 q2 = r - p * p, q = (u64)sqrtl((long double)q2); while (q * q > q2) q--; while ((q + 1) * (q + 1) <= q2) q++;
            if (q * q == q2 && q > p) { R.push_back(r); Pc.push_back(p); Qc.push_back(q); break; } } }
    std::vector<u64> PR; for (u64 p = 3; p <= (u64)END; p += 2) if (isprime(p)) PR.push_back(p);
    const int SPFN = 4000000; std::vector<int> spf(SPFN + 1, 0);
    for (int i = 2; i <= SPFN; i++) if (!spf[i]) for (int j = i; j <= SPFN; j += i) if (!spf[j]) spf[j] = i;
    char Ns[200], Ps[100], Qs[100]; char line[1000]; int idx = 0;
    while (fgets(line, sizeof line, stdin)) {
        if (sscanf(line, "%s %s %s", Ns, Ps, Qs) != 3) continue;
        std::string N(Ns); u128 P = 0, Q = 0; for (char *c = Ps; *c; c++) P = P * 10 + (*c - '0'); for (char *c = Qs; *c; c++) Q = Q * 10 + (*c - '0');
        auto Nmod = [&](u64 m) { return mulm((u64)(P % m), (u64)(Q % m), m); };
        long double lP = logl(strtold(Ps, 0)), lQ = logl(strtold(Qs, 0)), lN = lP + lQ, dP = strtold(Ps, 0), dQ = strtold(Qs, 0);
        std::vector<u64> NR2(LIM); for (int ci = 0; ci < LIM; ci++) NR2[ci] = Nmod(R[ci] * R[ci]);
        long firstHit = -1, triedMults = 0;
        for (long mult = 1; mult <= MCAP && firstHit < 0; mult++) {
            if (odd && !(mult & 1)) continue;
            triedMults++;
            for (int ci = 0; ci < LIM && firstHit < 0; ci++) {
                u64 r = R[ci], pc = Pc[ci], qc = Qc[ci], r2 = r * r;
                u64 k = ifam ? (u64)ifam * ((u64)mult + 2 * r) : odd ? qc * qc - pc * pc : 4 * pc * qc, km = (u64)mult * k;   // IFAM: k_i = i (i + 2r) [x4 for IFAM4]
                u64 Nr2 = NR2[ci], a = mulm(km % r, Nr2 % r, r); if (!a) continue;
                if (powm(a, (r - 1) / 2, r) != 1) continue;
                u64 n0 = sqrtp(a, r);
                // window in log-ratio of the split: T - 2sqrt(kN) = sqrt(4kN) L^2/8 <= r^2 (JL+2) END^2
                long double l4kN = logl(4.0L) + logl((long double)km) + lN;
                long double Lmax = sqrtl(8.0L * (long double)r2 * (JL + 2) * (long double)END * END / expl(0.5L * l4kN)) * 1.05L + 1e-12L;
                // divisors of 4*km (both cofactors even), with logs accumulated in double
                u64 fp[32]; int fe[32], nf = 0;
                auto addf = [&](u64 v) { while (v > 1) { u64 p = spf[v]; int e = 0; while (v % p == 0) { v /= p; e++; }
                    int j = 0; while (j < nf && fp[j] != p) j++; if (j == nf) { fp[nf] = p; fe[nf] = 0; nf++; } fe[j] += e; } };
                addf(4); addf((u64)mult); addf(k);
                static u64 dvv[200000]; static double dlg[200000]; int nd = 1; dvv[0] = 1; dlg[0] = 0;
                for (int t = 0; t < nf; t++) { int s0n = nd; double lp = log((double)fp[t]); u64 pw = 1; double lw = 0;
                    for (int e = 1; e <= fe[t]; e++) { pw *= fp[t]; lw += lp; for (int u = 0; u < s0n; u++) { dvv[nd] = dvv[u] * pw; dlg[nd] = dlg[u] + lw; nd++; } } }
                u64 tot = 4 * km; double ltot = log((double)tot), dPQ = (double)(lP - lQ), Lm = (double)Lmax;
                for (int di = 0; di < nd; di++) { u64 d1 = dvv[di]; u64 d2 = tot / d1; if ((d1 & 1) || (d2 & 1)) continue;
                    double ld0 = 2 * dlg[di] - ltot;
                    if (fabs(ld0 + dPQ) > Lm && fabs(ld0 - dPQ) > Lm) continue;
                    long double ld = logl((long double)d1) - logl((long double)d2);
                    for (int o = 0; o < 2 && firstHit < 0; o++) {
                        long double L = ld + (o ? lQ - lP : lP - lQ); bool DBG = getenv("DBG") && mult == 20 && ci == 592; if (DBG) fprintf(stderr, "d1 %llu o %d L %Lg Lmax %Lg\n", d1, o, L, Lmax); if (fabsl(L) > Lmax) continue;
                        const u128 A = o ? Q : P, B = o ? P : Q;    // d = d1*A, e = d2*B
                        // r | (e-d)/2 : (e-d) = 0 mod 2r
                        u64 m2r = 2 * r; u64 dm = mulm(d1 % m2r, (u64)(A % m2r), m2r), em = mulm(d2 % m2r, (u64)(B % m2r), m2r);
                        if ((em + m2r - dm) % m2r) { if (DBG) fprintf(stderr, " fail r\n"); continue; }
                        // T mod r^2, match root b
                        u64 m = 2 * r2; u64 Tm = ((mulm(d1 % m, (u64)(A % m), m) + mulm(d2 % m, (u64)(B % m), m)) % m) / 2;   // (d+e)/2 mod r^2
                        u64 bsel = 0; int which = -1;
                        for (int w = 0; w < 2; w++) { u64 n = w ? r - n0 : n0; u64 A2 = mulm(km % r2, Nr2, r2); u64 Mr = ((A2 + r2 - n * n % r2) % r2) / r; u64 qq = mulm(Mr, (u64)inv((ll)n, (ll)r), r);
                            u64 b = 2 * n + qq * r; if (b % r2 == Tm) { bsel = b; which = w; } }
                        if (DBG) fprintf(stderr, " which %d Tm %llu\n", which, Tm); if (which < 0) continue;
                        // magnitude of x - xi:  x - xi ~ (T - 2 sqrt(kN)) / r^2,  T - 2sqrt(kN) = (e-d)^2 / (2 (sqrt d + sqrt e)^2)
                        long double dd_ = (long double)d1 * (o ? dQ : dP), ee = (long double)d2 * (o ? dP : dQ);
                        long double D = ee - dd_, gap = D * D / (2.0L * powl(sqrtl(dd_) + sqrtl(ee), 2)), xdiff = gap / (long double)r2;
                        if (xdiff < -1) continue;
                        for (u64 pp : PR) { if (pp == r) continue; u64 p2 = pp * pp; if (xdiff / p2 > JL + 1.5L) continue;
                            u64 kNp2 = mulm(km % p2, Nmod(p2), p2); u64 ap = kNp2 % pp; if (!ap) continue;
                            if (powm(ap, (pp - 1) / 2, pp) != 1) continue;
                            u64 s0 = sqrtp(ap, pp);   // code: smallest root mod p, then Hensel lift to p^2
                            const ll P2 = (ll)p2, PP = (ll)pp; ll e_ = (((ll)(s0 * s0) - (ll)kNp2) % P2 + P2) % P2 / PP;
                            ll sk = (((ll)s0 - (e_ % PP) * inv(2 * (ll)s0 % PP, PP) % PP * PP) % P2 + P2) % P2;
                            ll cls = (ll)mulm((u64)(((2 * sk - (ll)(bsel % p2)) % P2 + P2) % P2), (u64)inv((ll)(r2 % p2), P2), p2);
                            // x mod p^2 = ((T - b) mod r^2 p^2) / r^2
                            u64 M = 2 * r2 * p2; u64 TM = ((mulm(d1 % M, (u64)(A % M), M) + mulm(d2 % M, (u64)(B % M), M)) % M) / 2;   // T mod r^2 p^2
                            u64 MM = r2 * p2; u64 xm = ((TM + MM - bsel % MM) % MM) / r2;
                            if (DBG && pp == 461) fprintf(stderr, " p461 xm %llu cls %lld xdiff %Lg\n", xm, cls, xdiff); if ((ll)xm != cls) continue;
                            long double jest = xdiff / p2;
                            if (jest >= -1.0L && jest <= JL + 0.5L) { firstHit = mult; break; }
                        }
                    }
                }
            }
        }
        printf("%d %ld %ld\n", idx++, firstHit, triedMults); fflush(stdout);
    }
}
