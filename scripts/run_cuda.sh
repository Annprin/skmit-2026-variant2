#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
suite=${1:-all}
out=results/cuda
mkdir -p "$out"
export OMP_WAIT_POLICY=ACTIVE
{
    hostname
    date -Iseconds
    lscpu
    mpirun --version
    nvcc --version
    if [[ $suite != cpu ]]; then
        nvidia-smi --query-gpu=index,name,memory.total,memory.free,pci.bus_id --format=csv
        nvidia-smi topo -m
    fi
    sha256sum src/*.hpp src/*.cpp bin/profile_*
    if [[ $suite != cpu ]]; then sha256sum src/*.cu bin/poisson_cuda; fi
} > "$out/$suite.environment.txt"

measure() {
    local mode=$1 ranks=$2 threads=$3 m=$4 n=$5 limit=$6
    shift 6
    local prefix="$out/${mode}_${m}x${n}_p${ranks}_t${threads}_k${limit}"
    local exe="./bin/profile_$mode"
    if [[ $mode == cuda ]]; then exe=./bin/poisson_cuda; fi
    local args=(--m "$m" --n "$n" --max-iter "$limit" --warmups 0 --repeats 1 --result "$prefix")
    if [[ $m -le 100 ]]; then args+=(--solution "$prefix.csv"); fi
    local command=(python3 scripts/rank_affinity.py "$threads" balanced "$exe" "${args[@]}" "$@")
    echo "Measuring $prefix at $(date -Iseconds)"
    if [[ $mode == seq || $mode == omp ]]; then
        "${command[@]}"
    else
        mpirun -np "$ranks" --map-by slot:PE=1 --bind-to core "${command[@]}"
    fi
}
cpu_cases() {
    measure seq 1 1 "$@"
    measure omp 1 20 "$@"
    measure mpi 20 1 "$@"
    measure hybrid 20 8 "$@"
}
gpu_cases() {
    measure cuda 1 1 "$@"
    measure cuda 2 1 "$@"
}
case "$suite" in
    cpu|all)
        measure seq 1 1 81 83 0
        measure seq 1 1 80 80 0 --manufactured --tol 1e-12
        cpu_cases 800 1200 0
        cpu_cases 12000 19200 32
        cpu_cases 16800 27000 16
        cpu_cases 1600 2400 0
        ;;
    gpu|check) ;;
    *) exit 2 ;;
esac
if [[ $suite != cpu ]]; then
    gpu_cases 81 83 0
    gpu_cases 80 80 0 --manufactured --tol 1e-12
    gpu_cases 800 1200 0
    if [[ $suite != check ]]; then
        gpu_cases 12000 19200 32
        measure cuda 2 1 16800 27000 16
        gpu_cases 1600 2400 0
    fi
fi
