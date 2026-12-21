from PIL import Image
import pymupdf as pdf
from pathlib import Path
import sys
src=Path(sys.argv[1])
for name in ('integrated','compact'):
 doc=pdf.open(src/(name+'.pdf'))
 size=(202,286)
 sheet=Image.new('RGB',(size[0]*4,size[1]*((len(doc)+3)//4)),'#e3e9e7')
 for j,p in enumerate(doc):
    s=p.get_pixmap(matrix=pdf.Matrix(.33,.33));im=Image.frombytes('RGB',(s.width,s.height),s.samples)
    sheet.paste(im,(j%4*202,j//4*286))
    if name=='integrated' and j+1 in [4,9,13,14,15]:
        p.get_pixmap(matrix=pdf.Matrix(1.30,1.30)).save(f'/tmp/{src.name}{j+1}.png')
 sheet.save(f'/tmp/{src.name}{name}.png')
