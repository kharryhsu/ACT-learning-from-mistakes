#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
mkdir -p .build/figures .build/tables

echo "==> [1/5] Verifying poster/data/results.json invariants..."
python3 src/scripts/verify_data.py data/results.json

echo "==> [2/5] Generating 1:1 vector figures (PDF/SVG/PNG) & booktabs LaTeX tables..."
python3 src/scripts/make_figures.py
python3 src/scripts/generate_tables.py

echo "==> [3/5] Exporting standalone SVG & 300 DPI PNG diagram/table/QR assets..."
python3 src/scripts/export_assets.py

echo "==> [4/5] Compiling A0 portrait poster with XeLaTeX (2 passes)..."
xelatex -interaction=nonstopmode -halt-on-error -output-directory=.build src/tex/poster.tex > .build/build.log
xelatex -interaction=nonstopmode -halt-on-error -output-directory=.build src/tex/poster.tex >> .build/build.log

OUT_NAME="$(python3 -c 'import json; print(json.load(open("data/results.json"))["meta"]["output_filename"])')"
cp .build/poster.pdf "$OUT_NAME"

echo "==> [5/5] Verifying page count/size and rendering PNG preview..."
pdfinfo "$OUT_NAME" | grep -E "Pages:|Page size:"
pdftoppm -png -r 100 -singlefile "$OUT_NAME" preview

echo "[DONE] Built $SCRIPT_DIR/$OUT_NAME and preview $SCRIPT_DIR/preview.png"
