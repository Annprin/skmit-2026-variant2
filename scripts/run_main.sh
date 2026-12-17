#!/bin/bash
source "$(dirname "$0")/common.sh"
record_environment main
for size in 20 40 80; do run_case main seq "$size" "$size" 1 1; done
for threads in 1 4 16; do run_case main omp 80 80 1 "$threads"; done
unset GOMP_CPU_AFFINITY
export OMP_NUM_THREADS=1
./bin/poisson_seq --m 80 --n 80 --repeats 1 --history results/main/history80.csv \
    --result results/main/diagnostic80.json
for size in 20 40 80; do
    ./bin/poisson_seq --m "$size" --n "$size" --manufactured --tol 1e-12 --repeats 1 \
        --result "results/main/manufactured_${size}.json"
done
printf 'MAIN COMPLETE\n'
