set -e
python $V/rev4.py
python $V/adjust.py integrated compact
python $V/build.py integrated compact >$V/b.log 2>&1 || { tail -12 $V/b.log;exit 1; }
mkdir -p /tmp/word4
LO=${LO:-libreoffice}
"$LO" --convert-to pdf --outdir /tmp/word4 $V/{integrated,compact}.docx >$V/convert.log 2>&1
python $V/sizes4.py
