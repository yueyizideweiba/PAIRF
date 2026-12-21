from pathlib import Path
base=Path(__file__).parent
src=(base/'response14.cpp').read_text()
src=src.replace('bool resume=false;','double extended[6]={1e3,1e3,1e3,1e3,1e3,1e3}; bool resume=false;')
src=src.replace('for(int z=j<37?', 'for(int z=0;z<6;z++)extended[z]=min(extended[z],d[z]);\n     for(int z=j<37?')
src=src.replace('action)*7','action)*13').replace('rowp[z+1]=q;', 'rowp[z+1]=q;rowp[z+7]=weight(extended[z]);')
(base/'tail14.cpp').write_text(src)
s=(base/'model14.py').read_text().replace('ego14.so','engine14t.so').replace('16,20,7','16,20,13')
s=s.replace('edge[:,:,order,1:],edge[:,:,0,0],pol)', '''edge[:,:,order,1:7],edge[:,:,0,0],pol,proximity=edge[:,:,order,7:],lam=.25 if pol=="late25" else 1.)''')
(base/'tail14.py').write_text(s)
for k in ['traffic','unseen']:
 (base/(k+'14t.py')).write_text((base/(k+'14.py')).read_text().replace('from model14','from tail14').replace('traffic14.py','traffic14t.py').replace('j:j+96','j:j+192').replace('n,96','n,192'))
