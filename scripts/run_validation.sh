#!/bin/bash
# Supplementary correctness checks; not part of the performance tables.
source "$(dirname "$0")/common.sh"
unset GOMP_CPU_AFFINITY
export OMP_NUM_THREADS=1
for ranks in 1 2 4; do
    mpirun -np "$ranks" --bind-to core ./bin/poisson_mpi --m 81 --n 83 --tol 1e-10 --repeats 1 \
        --result "results/main/uneven_p${ranks}.json" --solution "results/main/uneven_p${ranks}.csv"
done
printf 'VALIDATION COMPLETE\n'
