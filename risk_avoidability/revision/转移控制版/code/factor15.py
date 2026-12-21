"""Same hard upper bound and same aggregate guard. Factor P in the ranking separately from the extra risk allowance."""
from results15 import *
import sys
rows=[]
for g in ['stress','mild','prior','base','timing','aware','unaware']:
 try:h=dataset(g,'hold')
 except FileNotFoundError:continue
 for design,before,after in [('wide','wide',C[:-6]),('credit','off','full'),('fixed','renewfreezero','fixed'),('ranking','renewfreebgtailexchangecreditnopen','full'),('constraint','wide','full'),('gate','off','renewfreebgtailexchangecreditnopen')]:
    try:a,b=[dataset(g,m) for m in [before,after]]
    except FileNotFoundError:continue
    assert a[['seed','case','kind']].equals(b[['seed','case','kind']]) and a[['seed','case','kind']].equals(h[['seed','case','kind']])
    for k in ['hit','ego','bg','new','anynew','success']:
        use=~h.hit if k in ['new','anynew'] else h.hit|~h.hit
        v={'new':'bg','anynew':'hit'}.get(k,k)
        x=a[v][use];y=b[v][use]
        rows.append([g,design,k,len(x),int(x.sum()),int(y.sum()),*dif(x,y)])
s=pd.DataFrame(rows,columns='group design metric n before after avoided added pp low high p'.split())
s.to_csv(D/'factor.csv',index=False)
print(s.query("group=='stress' and metric in ['hit','ego','new']").round(4).to_string(index=False))
