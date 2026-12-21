from pathlib import Path
import os, hashlib, ast, csv
v=Path(os.environ['V']);r=Path(os.environ['R']);d=Path(os.environ['D']);x=Path(__file__).parent
rows=[]
def scan(name,root,files):
 for f in sorted(set(files)):
    if not f.is_file():continue
    content=f.read_bytes()
    if b'\0' in content:continue
    try:txt=content.decode('utf-8-sig')
    except UnicodeDecodeError:continue
    status='text'
    if f.suffix=='.py':
        try:ast.parse(txt,filename=str(f));status='OK'
        except SyntaxError as e:status='line '+str(e.lineno)
    rows.append([name,str(f.relative_to(root)),len(content.splitlines()),hashlib.sha256(content).hexdigest(),status])
scan('risk_avoidability',r,[p for folder in ['tools','experiments','tests','revision/paper','revision/triad'] for p in (r/folder).rglob('*') if p.suffix in {'.py','.cu','.sh','.cpp','.h'} and not 'third_party' in p.parts])
scan('legacy_root',r,list(r.glob('*.py'))+list((r/'runs').glob('*.py'))+list((r/'revision').glob('*.py'))+[r/'README.md'])
scan('field20',v,[p for p in v.iterdir() if p.suffix in {'.py','.cu','.sh','.md','.cpp'}])
scan('field25',x,[p for p in x.iterdir() if p.suffix in {'.py','.cpp','.sh','.md'} and 'stage' not in p.name])
scan('bench',d,[p for k in ['carla','public','public_worst_check','public_worst','real'] for p in (d/k).rglob('*') if p.suffix in {'.py','.sh','.cpp','.md'}])
with (x/'source_audit.csv').open('w',encoding='utf-8') as f:
 w=csv.writer(f)
 w.writerow(['source','path','lines','sha256','python_parse'])
 w.writerows(rows)
print(len(rows),sum(row[2] for row in rows),'lines',len([r for r in rows if r[-1]=='OK']),'parsed',[(r[1],r[-1]) for r in rows if r[-1].startswith('line')])
