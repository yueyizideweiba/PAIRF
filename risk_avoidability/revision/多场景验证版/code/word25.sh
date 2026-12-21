set -eu
python build.py integrated compact --word >printw.log 2>&1
/tmp/lo --convert-to pdf --outdir /tmp/word25 integrated.docx compact.docx >lo.log
python sizes14.py
python formula5.py /tmp/word25
python thumbnails.py /tmp/word25
