import requests, csv, re
from pathlib import Path
rows=list(csv.reader(open('references25.csv')))
for i in [4,10,14,28]:
 url={4:'https://www.nature.com/articles/s42256-026-01189-w',10:'https://arxiv.org/abs/2510.05729',14:rows[14][1],28:'https://api.crossref.org/works/10.1145/237170.237244'}[i]
 try:
    resp=requests.get(url,timeout=10)
    if i==28: name=resp.json()['message']['title'][0]
    elif i==14:name=re.findall(r'<meta name="citation_title" content="(.*?)"',resp.text)[0]
    else:name=re.sub(r'\s+',' ',re.search(r'<title[^>]*>(.*?)</title>',resp.text,flags=re.S)[1])
    print(i,resp.status_code,name[:200])
    if resp.status_code==200:rows[i]=[i,url,200,name,'']
 except Exception as e:print(i,str(e)[:110])
with open('refcheck25.csv','w') as f:csv.writer(f).writerows(rows)
