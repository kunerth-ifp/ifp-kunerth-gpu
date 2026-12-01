#!/bin/bash
# Head-to-head: CELLS=0925 vs CELLS=LEG (n^2-m^2 cells, IFP_Algo_011226) on the same numbers.
# Usage: ./scripts/run_leg_vs_0925.sh data/set40_100.txt [count]     (first column of each line = N)
# Build first: nvcc -O3 -arch=sm_89 -Xcompiler -fopenmp -o ifp_gpu src/ifp_gpu.cu -lgmp -lgomp   (BIN=path overrides ./ifp_gpu)
# Optional: NMAX=400 (or 1600) to try another LEG cell range; default is 800 at 40+ digits.
BIN=${BIN:-./ifp_gpu}
F=$1; C=${2:-100}; OUT=leg_vs_0925_$(basename $F .txt).csv
echo "idx,N,mode,mult,seconds,factor" > $OUT
head -n $C $F | awk '{print $1}' | nl -v0 | while read i N; do
  for MODE in 0925 LEG; do
    o=$(CELLS=$MODE $BIN $N)
    m=$(echo "$o" | grep -o "mult =: [0-9]*" | awk '{print $3}')
    t=$(echo "$o" | grep -o "time = [0-9.]*" | awk '{print $3}')
    f=$(echo "$o" | grep -o "factor =: [0-9]*" | awk '{print $3}')
    echo "$i,$N,$MODE,$m,$t,$f" | tee -a $OUT
  done
done
echo; echo "Summary (geometric mean and median seconds):"
python3 - "$OUT" <<'PY'
import csv,sys,math,statistics as st
r=list(csv.DictReader(open(sys.argv[1])))
for M in ("0925","LEG"):
    t=[float(x["seconds"]) for x in r if x["mode"]==M and x["seconds"]]
    if t: print(f"{M:5s} n={len(t)}  mean {sum(t)/len(t):.1f}s  geo {math.exp(sum(map(math.log,t))/len(t)):.1f}s  median {st.median(t):.1f}s  worst {max(t):.1f}s")
a={x["idx"]:float(x["seconds"]) for x in r if x["mode"]=="0925" and x["seconds"]}
b={x["idx"]:float(x["seconds"]) for x in r if x["mode"]=="LEG" and x["seconds"]}
k=[i for i in a if i in b]
if k: print(f"LEG faster on {sum(b[i]<a[i] for i in k)}/{len(k)}; geometric speed-up {math.exp(sum(math.log(a[i]/b[i]) for i in k)/len(k)):.2f}x")
PY
