"""Recover matched simulator poses from a public record and re-check official end points."""
from pathlib import Path
import os,sys,json
from fast5 import setup
setup()
from online18 import trial
os.environ['TRACE17']=str(Path(__file__).parent/'study/x17/tr18')
for ix in sys.argv[1:]:
 j,bg=ix.split('_');j=int(j)
 for m in ['aligned','remove','bypass']:
    row=trial(j,m,bg)
    if not Path(f"e18/{j}_{m}_{bg}.json").exists():continue
    expected=json.loads(Path(f'e18/{j}_{m}_{bg}.json').read_text())
    for key in ('hit','goal','events','steps','road','close','changed'):assert row[key]==expected[key],(j,key)
    print(j,m,row['steps'],flush=True)
