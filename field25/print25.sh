set -eu
cd "$(dirname "$0")"
python paper25.py
python polish25.py
python review26.py
python build.py integrated compact >print.log 2>&1 || { tail -10 print.log;exit 1; }
mkdir -p /tmp/word25
/tmp/lo --convert-to pdf --outdir /tmp/word25 integrated.docx compact.docx >lo.log
python sizes14.py
