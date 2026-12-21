set -eu
cd "$(dirname "$0")"
python make21.py
python build.py integrated compact >/tmp/pdf21.log
mkdir -p /tmp/word14
/tmp/lo --convert-to pdf --outdir /tmp/word14 integrated.docx compact.docx >/tmp/lo21.log
python sizes14.py
