# Tools

These are exact "oracle" simulators. Given N together with its known factors P and Q, they work out where each method would first succeed, using only modular arithmetic. They let you test a change to the method in minutes, without GPU runs; the predicted multipliers have matched the GPU on every number tested.

```bash
g++ -O2 -o sim_leg  sim_leg.cpp
g++ -O2 -o sim_0925 sim_0925.cpp
g++ -O2 -o cellbench cellbench.cpp

# LEG cells: mode END JL MCAP NMAX dups  (input lines: N P Q)
./sim_leg LEGF 3000 700 200000 800 0 < ../data/set42_100.txt
#   output per number: idx firstHitMultiplier items itemsWithDuplicates n_ m_
# 0925 cells: mode LIM END JL MCAP
./sim_0925 0925 20000 3000 700 200000 < ../data/set40_100.txt
# Cost of building the LEG cells on the CPU: NMAX M1 M2  (input: one "N P Q" line)
head -1 ../data/set40_100.txt | ./cellbench 800 1 100
```

`roots.txt` is a PARI root table used by `sim_leg` in mode `LEG`, which replicates the GP prototype's root order. Run `sim_leg` from this folder so that it finds the table. Mode `LEGF` does not need it.
