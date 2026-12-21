from pathlib import Path
import re,requests,concurrent.futures as cf,os, csv
s=Path('integrated.md').read_text().split('## 参考文献')[-1]
lines=[z for z in s.splitlines() if z.startswith('[')]
def record(line):
    i=int(re.match(r'\[(\d+)\]',line)[1]);url=re.search(r'\((https://[^)]+)',line)[1]
    try:
        if 'doi.org/' in url:
            d=requests.get('https://api.crossref.org/works/'+url.split('doi.org/')[-1],timeout=12)
            d.raise_for_status(); m=d.json()['message']; title=m.get('title',[''])[0]
            return [i,url,d.status_code,title,', '.join(z.get('family','') for z in m.get('author',[])[:4])]
        else:
            d=requests.get(url,timeout=12,stream=True)
            if 'pdf' in d.headers.get('Content-Type',''):return [i,url,d.status_code,'pdf','']
            html=next(d.iter_content(80000),b'').decode(errors='ignore')
            t=re.search('<title[^>]*>(.*?)</title>',html,flags=re.I|re.S)
            return [i,url,d.status_code,re.sub(r'\s+',' ',t[1]).strip()[:185] if t else '', '']
    except Exception as e:return [i,url,0,str(e)[:110],'']
assert len(lines)==38
with cf.ThreadPoolExecutor(5) as ex,open('references25.csv','w') as f:
 w=csv.writer(f);w.writerow(['citation','url','status','title','authors'])
 for a in ex.map(record,lines):w.writerow(a)
