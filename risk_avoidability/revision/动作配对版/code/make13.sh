#!/usr/bin/env bash
set -euo pipefail
V=$(cd "$(dirname "$0")" && pwd)
export V
outdir=$(mktemp -d)
if [[ "$#" -gt 0 && "$1" == "--refresh" ]]; then
    python "$V/edit13.py"
    python "$V/evidence13.py"
    python "$V/framework13.py"
    python "$V/charts13.py" prediction pair forest fig4 roll
fi
python "$V/build.py" integrated compact
"${LO:-libreoffice}" --convert-to pdf --outdir "$outdir" "$V/integrated.docx" "$V/compact.docx"
python "$V/check13.py" "$outdir" >"$outdir/checks13.json"
cp "$outdir/checks13.json" "$V/checks13.json"
printf 'Word previews and validation results: %s\n' "$outdir"

