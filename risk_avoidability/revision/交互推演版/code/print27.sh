set -eu
cd "$(dirname "$0")"
python edit27.py
python build.py integrated compact > print.log 2>&1 || { tail -30 print.log;exit 1;}
mkdir -p /tmp/word27
/tmp/lo --convert-to pdf --outdir /tmp/word27 integrated.docx compact.docx
python sizes27.py
