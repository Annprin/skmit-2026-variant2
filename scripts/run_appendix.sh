#!/bin/bash
source "$(dirname "$0")/common.sh"
record_environment appendix
for grid in '400 600' '800 1200'; do
    read -r m n <<< "$grid"
    run_case appendix seq "$m" "$n" 1 1
    if [[ $m == 400 ]]; then counts='2 4 8 16'; else counts='4 8 16 32'; fi
    for threads in $counts; do run_case appendix omp "$m" "$n" 1 "$threads"; done
    for ranks in $counts; do run_case appendix mpi "$m" "$n" "$ranks" 1; done
    if [[ $m == 400 ]]; then ranks=2; else ranks=4; fi
    for threads in 1 2 4 8; do run_case appendix hybrid "$m" "$n" "$ranks" "$threads"; done
done
unset GOMP_CPU_AFFINITY
export OMP_NUM_THREADS=1
./bin/poisson_seq --m 800 --n 1200 --repeats 1 \
    --solution results/appendix/solution800x1200.csv \
    --result results/appendix/diagnostic800x1200.json
printf 'APPENDIX COMPLETE\n'
