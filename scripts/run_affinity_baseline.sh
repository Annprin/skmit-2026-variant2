#!/bin/bash
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
mkdir -p results/review_20261128/baseline_affinity
outdir=results/review_20261128/baseline_affinity
old=./revisions/review_20261128_before/bin/poisson_omp
if [[ ! -x $old ]]; then
    make bin/poisson_legacy_omp
    old=./bin/poisson_legacy_omp
fi
export OMP_DYNAMIC=FALSE
unset OMP_WAIT_POLICY GOMP_SPINCOUNT OMP_PLACES
python3 scripts/cpu_layout.py json > "$outdir/topology.json"
{ date -Iseconds; hostname; uname -a; lscpu; printf 'LSB_JOBID=%s\n' "${LSB_JOBID:-}"; } > "$outdir/environment.txt"
for policy in legacy bound_legacy balanced; do
    for threads in 1 4 8 16 32; do
        order=legacy
        export OMP_PROC_BIND=FALSE
        if [[ $policy != legacy ]]; then export OMP_PROC_BIND=TRUE; fi
        if [[ $policy == balanced ]]; then order=balanced; fi
        export OMP_NUM_THREADS=$threads
        export GOMP_CPU_AFFINITY
        GOMP_CPU_AFFINITY=$(python3 scripts/cpu_layout.py "$order" "$threads")
        taskset -c "${GOMP_CPU_AFFINITY// /,}" ./bin/affinity_probe "$outdir/${policy}_t${threads}_placement.csv" 150
        for grid in '80 80' '400 600' '800 1200'; do
            read -r m n <<< "$grid"
            if [[ $m == 80 && $threads == 32 ]]; then continue; fi
            if [[ $m == 800 && $threads -lt 16 ]]; then continue; fi
            repeats=5
            if [[ $m == 80 ]]; then repeats=9; fi
            if [[ $m == 800 ]]; then repeats=3; fi
            name="${policy}_${m}x${n}_t${threads}"
            printf 'BASELINE %s\n' "$name"
            taskset -c "${GOMP_CPU_AFFINITY// /,}" "$old" --m "$m" --n "$n" --tol 1e-8 --repeats "$repeats" --result "$outdir/$name.json"
        done
    done
done
printf 'BASELINE AFFINITY COMPLETE\n'
