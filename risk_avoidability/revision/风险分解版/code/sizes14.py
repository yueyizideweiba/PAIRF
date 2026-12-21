import pymupdf as pdf
from pathlib import Path
for stem in ['integrated','compact']:
 for folder in [Path(__file__).parent,Path('/tmp/word14')]:
  with pdf.open(folder/(stem+'.pdf')) as d:
   print(stem,folder.name,len(d),[(p.number+1,len(p.get_text()),round(max((b[3] for b in p.get_text('blocks') if b[1]>35 and b[3]<815),default=0))) for p in d])
