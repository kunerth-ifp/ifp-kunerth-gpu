#!/bin/bash
# Runs several settings on the same numbers. Usage:
#   ./scripts/run_nmax.sh data/set42_100.txt 100 "0925 LEG:800 LEG:1200 LEG:1600"
# Writes nmax_<file>.csv (idx,N,setting,mult,seconds,factor) and prints a summary per setting.
BIN=${BIN:-./ifp_gpu}
F=$1; C=${2:-100}; SETS=${3:-"0925 LEG:800 LEG:1200 LEG:1600"}; OUT=nmax_$(basename $F .txt).csv
echo "idx,N,setting,mult,seconds,factor" > $OUT
head -n $C $F | awk '{print $1}' | nl -v0 | while read i N; do
  for S in $SETS; do
    MODE=${S%%:*}; NM=${S#*:}; [ "$NM" = "$S" ] && NM=""
    if [ -n "$NM" ]; then o=$(CELLS=$MODE NMAX=$NM $BIN $N); else o=$(CELLS=$MODE $BIN $N); fi
    m=$(echo "$o" | grep -o "mult =: [0-9]*" | awk '{print $3}')
    t=$(echo "$o" | grep -o "time = [0-9.]*" | awk '{print $3}')
    f=$(echo "$o" | grep -o "factor =: [0-9]*" | awk '{print $3}')
    echo "$i,$N,$S,$m,$t,$f" | tee -a $OUT
  done
done
echo; echo "Summary (seconds):"
python3 - "$OUT" <<'PY'
import csv,sys,math,statistics as st
r=list(csv.DictReader(open(sys.argv[1]))); S=[]
for x in r:
    if x["setting"] not in S: S.append(x["setting"])
T={s:{x["idx"]:float(x["seconds"]) for x in r if x["setting"]==s and x["seconds"]} for s in S}
base=S[0]
for s in S:
    t=list(T[s].values())
    if not t: continue
    line=f"{s:10s} n={len(t)}  mean {sum(t)/len(t):6.2f}  geo {math.exp(sum(map(math.log,t))/len(t)):6.2f}  median {st.median(t):6.2f}  worst {max(t):7.2f}"
    if s!=base:
        k=[i for i in T[s] if i in T[base]]
        line+=f"   vs {base}: {math.exp(sum(math.log(T[base][i]/T[s][i]) for i in k)/len(k)):.2f}x geo"
    print(line)
PY
