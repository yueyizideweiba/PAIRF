"""Load the original presentation parts with the presentation media."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile, ZIP_STORED
import sys

HERE=Path(__file__).resolve().parent
FILES={3:'ring_transfer',9:'round',11:'09_匝道并行',15:'19_仿真事故回放',16:'placeholder',17:'placeholder',18:'placeholder',19:'placeholder',20:'placeholder'}
def load_template():
    stream=BytesIO()
    with ZipFile(HERE/'template_parts.zip') as template, ZipFile(stream,'w') as z:
        for info in template.infolist():z.writestr(info,template.read(info))
        for number,label in FILES.items():
            z.write(HERE/'media'/(label+'.gif'),f'ppt/media/image{number}.gif',compress_type=ZIP_STORED)
    stream.seek(0)
    return stream

if __name__=='__main__':
    if len(sys.argv)!=2:sys.exit('python template.py original-layout.pptx')
    path=Path(sys.argv[1])
    with path.open('xb') as f:f.write(load_template().getbuffer())
