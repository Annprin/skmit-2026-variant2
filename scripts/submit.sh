#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
suite=${1:-main}
case "$suite" in
    main)
        bsub -q normal -W 00:10 -n 16 -R 'span[hosts=1]' -J skm-v2-main \
            -o logs/main.%J.out -e logs/main.%J.err bash scripts/run_main.sh
        ;;
    appendix)
        # Two exclusive hosts, all twenty physical cores per host.
        # The 32-thread OpenMP case uses SMT on the first POWER8 host.
        bsub -q normal -W 00:30 -n 40 -R 'span[ptile=20]' -J skm-v2-appendix \
            -o logs/appendix.%J.out -e logs/appendix.%J.err bash scripts/run_appendix.sh
        ;;
    validation)
        bsub -q normal -W 00:10 -n 4 -R 'span[hosts=1]' -J skm-v2-check \
            -o logs/validation.%J.out -e logs/validation.%J.err bash scripts/run_validation.sh
        ;;
    review)
        bsub -q normal -W 00:30 -n 40 -R 'span[ptile=20]' -J skm-v2-review \
            -o logs/review-final.%J.out -e logs/review-final.%J.err bash scripts/run_review_all.sh
        ;;
    *) printf 'Usage: bash scripts/submit.sh [main|appendix|validation|review]\n' >&2; exit 2 ;;
esac
