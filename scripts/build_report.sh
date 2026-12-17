#!/bin/bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT/report"
export TEXMFVAR=${TEXMFVAR:-/tmp/polus-tex-cache}
mkdir -p "$TEXMFVAR"
xelatex -interaction=nonstopmode -halt-on-error -file-line-error report.tex
xelatex -interaction=nonstopmode -halt-on-error -file-line-error report.tex
