import pymupdf as pdf,sys
from pathlib import Path
def check(path):
 with pdf.open(path) as f:
    for page in f:
        blocks=page.get_text('dict',flags=0)['blocks']
        for line in [l for b in blocks for l in b.get('lines',[])]:
            for s in line['spans']:
                c=s['color']
                if ((c>>16) > 128 and (c&255)<95) or ('¿' in s['text'] or '�' in s['text']):
                    yield page.number+1,hex(c),s['text'][:28]
if __name__=='__main__':
 for stem in ['integrated','compact']:
    for folder in [Path(__file__).resolve().parent.parent,Path(sys.argv[1])]:
        print(folder.name,stem,list(check(folder/(stem+'.pdf')))[:15])
