#!/bin/bash
source "$(dirname "$0")/common.sh"
# Preserve original supplementary timing data; the report uses fresh results.
archive=results/review_20261128/archived_small_parallel
mkdir -p "$archive"
for file in results/main/mpi_80* results/main/hybrid_80*; do
    if [[ -f $file ]]; then mv "$file" "$archive/"; fi
done
bash scripts/run_main.sh
bash scripts/run_appendix.sh
bash scripts/run_validation.sh
printf 'REVIEW MEASUREMENTS COMPLETE\n'
