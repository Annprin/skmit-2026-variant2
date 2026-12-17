#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
suite=${1:-all}
case "$suite" in
    all) bash scripts/submit_cuda.sh smt
         bash scripts/submit_cuda.sh node
         bash scripts/submit_cuda.sh shared
         exit ;;
    cpu) resources=(-n 20 -x -W 00:28 -R 'span[hosts=1]') ;;
    smt) resources=(-n 20 -x -W 00:28 -m "${CPU_NODE:-polus-c2-ib.bmc.hpc.cs.msu.ru}" -R 'span[hosts=1]') ;;
    node) resources=(-n 20 -x -W 00:28 -gpu 'num=2:mode=exclusive_process' -R 'span[hosts=1]') ;;
    gpu|check) resources=(-n 20 -x -W 00:08 -gpu 'num=2:mode=exclusive_process' -R 'span[hosts=1]') ;;
    shared) resources=(-n 2 -W 00:08 -gpu 'num=2:mode=exclusive_process' -R 'span[hosts=1]') ;;
    *) echo 'Usage: bash scripts/submit_cuda.sh [node|smt|cpu|gpu|shared|check|all]' >&2; exit 2 ;;
esac
bsub -q short "${resources[@]}" -J "v2-$suite" \
    -o "logs/cuda-$suite.%J.out" -e "logs/cuda-$suite.%J.err" bash scripts/run_cuda.sh "$suite"
