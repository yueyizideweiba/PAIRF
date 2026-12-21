import pymupdf as p
from pathlib import Path
def allpages(folder):
    for name in ['integrated','compact','original','pairf']:
        a=Path(folder)/(name+'.pdf')
        if not a.exists(): continue
        d=p.open(a)
        print(a,len(d),'maxY: ',[int(max([x[3] for x in u.get_text('blocks') if x[1]>35 and x[3]<805]+[0])) for u in d])
        print('starts:',[u.get_text().splitlines()[1][:8] for u in d])
if __name__=='__main__':
    allpages('/tmp/nextword')
