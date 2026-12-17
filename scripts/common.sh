#!/bin/bash
set -euo pipefail
export LC_ALL=C
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
export MANPATH=${MANPATH:-}
source /polusfs/setenv/setup.OpenMPI
export OMP_DYNAMIC=FALSE
export OMP_PROC_BIND=TRUE
unset GOMP_CPU_AFFINITY OMP_PLACES OMP_THREAD_LIMIT
unset OMP_WAIT_POLICY
export GOMP_SPINCOUNT=300000
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
mkdir -p results/main results/appendix results/review_20261128 logs

run_case() {
    local suite=$1 mode=$2 m=$3 n=$4 ranks=$5 threads=$6
    local label="${mode}_${m}x${n}_p${ranks}_t${threads}"
    local base="results/$suite/$label"
    local placement="results/$suite/placements/$label"
    mkdir -p "results/$suite/placements"
    local repeats=5 warmups=1
    if [[ $m -le 80 ]]; then repeats=9; warmups=2; fi
    local args=(--m "$m" --n "$n" --tol 1e-8 --repeats "$repeats" --warmups "$warmups" --kernel persistent --result "$base.json" --placement "$placement")
    if [[ $suite == main ]]; then args+=(--solution "$base.csv"); fi
    printf 'Starting %s at %s\n' "$label" "$(date -Iseconds)"
    local command=(python3 scripts/rank_affinity.py "$threads" balanced "./bin/poisson_$mode" "${args[@]}")
    if [[ $mode == seq || $mode == omp ]]; then
        "${command[@]}"
    else
        local mapping="slot:PE=$threads"
        if [[ $mode == mpi && $ranks == 32 ]]; then mapping='ppr:16:node'; fi
        mpirun -np "$ranks" --map-by "$mapping" --bind-to core "${command[@]}"
    fi
    printf 'Finished %s\n' "$label"
}

record_environment() {
    local suite=$1
    {
        date -Iseconds
        hostname
        uname -a
        lscpu
        g++ --version
        mpirun --version
        python3 --version
        printf 'LSB_JOBID=%s\nLSB_HOSTS=%s\nOMP_WAIT_POLICY=%s\nGOMP_SPINCOUNT=%s\n' "${LSB_JOBID:-unset}" "${LSB_HOSTS:-unset}" "${OMP_WAIT_POLICY:-unset}" "${GOMP_SPINCOUNT:-unset}"
        sha256sum src/solver.cpp
    } > "results/$suite/environment.txt"
    python3 scripts/cpu_layout.py json > "results/$suite/topology.json"
}
