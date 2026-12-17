#!/bin/bash
source "$(dirname "$0")/common.sh"
outdir=results/review_20261128/ablation
mkdir -p "$outdir"
unset OMP_WAIT_POLICY GOMP_SPINCOUNT
python3 scripts/cpu_layout.py json > "$outdir/topology.json"
{ date -Iseconds; hostname; printf 'LSB_JOBID=%s\n' "${LSB_JOBID:-}"; } > "$outdir/environment.txt"
python3 tests/check_kernels.py
for kernel in forkjoin persistent; do
    for grid in '80 80' '400 600' '800 1200'; do
        read -r m n <<< "$grid"
        counts='1 4 8 16'
        if [[ $m == 800 ]]; then counts='16 32'; fi
        for threads in $counts; do
            label="${kernel}_${m}x${n}_t${threads}"
            printf 'ABLATION %s\n' "$label"
            python3 scripts/rank_affinity.py "$threads" balanced ./bin/poisson_omp \
                --m "$m" --n "$n" --tol 1e-8 --kernel "$kernel" --warmups 1 --repeats 5 \
                --result "$outdir/$label.json" --placement "$outdir/$label.placement"
        done
    done
done
for spin in 0 1000 300000; do
    export GOMP_SPINCOUNT=$spin
    for grid in '80 80 16' '400 600 16' '800 1200 32'; do
        read -r m n threads <<< "$grid"
        label="spin${spin}_${m}x${n}_t${threads}"
        printf 'SPIN %s\n' "$label"
        python3 scripts/rank_affinity.py "$threads" balanced ./bin/poisson_omp \
            --m "$m" --n "$n" --tol 1e-8 --kernel persistent --warmups 1 --repeats 5 \
            --result "$outdir/$label.json" --placement "$outdir/$label.placement"
    done
done
printf 'ABLATION COMPLETE\n'
