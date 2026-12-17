#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
suite=${1:-all}
case "$suite" in
    all) bash scripts/submit_cuda.sh cpu
         bash scripts/submit_cuda.sh gpu
         exit ;;
    cpu) resources=(-m "${CPU_NODE:-polus-c2-ib.bmc.hpc.cs.msu.ru}" -R 'span[hosts=1]') ;;
    gpu|check) resources=(-R 'select[ngpus_physical>=2] span[hosts=1]') ;;
    *) echo 'Usage: bash scripts/submit_cuda.sh [cpu|gpu|check|all]' >&2; exit 2 ;;
esac
bsub -q short -n 20 -x "${resources[@]}" -W 00:28 -J "v2-$suite" \
    -o "logs/cuda-$suite.%J.out" -e "logs/cuda-$suite.%J.err" bash scripts/run_cuda.sh "$suite"
