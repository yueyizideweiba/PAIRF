from check import *
groups=dict(show=24,study=96,confirm=128,revisit=64,examples=32,diagnostic=24,original_check=8,remedial=4,after=48,previous=48)
for stage,expected in groups.items():
    src=sorted(Path(stage).glob('*/*.json.gz'))
    assert len(src)==expected,stage
    tmp=Path(stage+'.csv.tmp')
    all_rows=[evaluate(f) for f in src]
    save(tmp,all_rows)
    tmp.replace(stage+'.csv')
    print(stage,len(all_rows),sum(row['contact'] for row in all_rows),flush=True)
