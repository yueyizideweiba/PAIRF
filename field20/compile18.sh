set -e
cd "$V"
python edit18.py "$@"
python build.py integrated compact >$W/pdf 2>&1 || { tail -c 700 $W/pdf; exit 1; }
mkdir -p /tmp/word14
${LO:-/tmp/lo} --convert-to pdf --outdir /tmp/word14 integrated.docx compact.docx >$W/word 2>&1
python sizes14.py
