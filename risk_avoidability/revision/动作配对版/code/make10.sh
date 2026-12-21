set -e
python $V/rev10.py
python $V/adjust.py integrated compact
python $V/build.py integrated compact >$V/b.log 2>&1 || { tail -12 $V/b.log;exit 1; }
mkdir -p /tmp/word10
LO=${LO:-libreoffice}
"$LO" --convert-to pdf --outdir /tmp/word10 $V/{integrated,compact}.docx >$V/convert.log 2>&1
python $V/sizes10.py
