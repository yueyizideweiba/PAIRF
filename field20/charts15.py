"""Build at print width. The tables in edit15.py are native Word/Typst tables, not bitmaps."""
from framework15 import *
import json
S=V/'study/new'
X=V/'study/x15'
spec=dict(claim='Only one turn meets the budget in the roundabout. Estimate transfer separately from the overall reduction.',visual_form='annotated action matrix; native grouped lookup table; paired intervals',metric='F, off-road fraction, top-1 displacement, episodes with contact',unit='score, %, m, episodes and percentage points',direction='lower',focal_series='renewfreebgtailexchange',baselines=['renewfreebgtailexchangezero','tier','renewfreesolo'],order='straight to signed lateral motion; fixed model order; driving conditions then independent tests',width_mm=176,heights_inches=[2.16,1.94,1.96],uncertainty='Counts exact, 20000 paired multinomial draws per row for the contrast',annotations='direct counts, 0.05 budget',precision='F to 3 decimals, counts to units, pp to two decimals',formats=['pdf','svg','png'])
def example():
    x=pd.read_csv(V/'study/actions3.csv.gz')
    f=plt.figure(figsize=(width,2.16))
    for j,(i,fr,label) in enumerate([(97,6736,'（a）路口　自车 97'),(556,21269,'（b）环岛　自车 556')]):
        d=x[(x.e==i)&(x.f==fr)].sort_values('action')
        assert len(d)==20 and d.road.all() and np.array_equal(d.action,range(20))
        z=((d.w+d.wp)*.5).to_numpy().reshape(5,4)
        print(i,z)
        order=[4,2,0,1,3]
        a=f.add_axes([.106+.457*j,.222,.425,.625])
        a.set(xticks=np.arange(4)+.5,yticks=np.arange(5)+.5,xlim=(0,4),ylim=(5,0),xticklabels=[0,2,4,6],yticklabels=['-3.5','-1.8','0','+1.8','+3.5'] if not j else [])
        a.tick_params(length=0,labelsize=9.4,pad=3)
        a.spines[:].set_visible(False)
        if j==0:a.set_ylabel('横向限值 / (m/s²)',size=9.4,labelpad=4)
        for (r,c),v in np.ndenumerate(z[order]):
            ok=v<=.05
            a.add_patch(Rectangle((c,r),1,1,ec='white',fc='#146859' if ok else '#edf0f2',lw=1.6))
            a.text(c+.5,r+.51,f'{v:.3f}',ha='center',va='center',color='white' if ok else '#20282b',size=10.2)
        a.set_title(label+'　达标 %d / 20'%int((z<=.05).sum()),size=10.4,pad=6)
        assert (z<=.05).sum()==[10,1][j]
    f.text(.55,.018,'制动幅值 / (m/s²)',ha='center',va='bottom',size=9.4)
    savefig(f,'actions15')

def heat():
    df=pd.read_csv(S/'sweep.csv').query('eta==1 and cap==.02 and mix==.5')
    f=plt.figure(figsize=(width,1.94))
    from matplotlib.colors import Normalize
    for i,(key,label,col,lim) in enumerate([('main','(a)  主样本干预','changed',[340,620]),('main','(b)  主样本接触','hits',[0,110]),('held','(c)  跨地点样本接触','hits',[0,110])]):
        d=df.query('group==@key')
        a=f.add_axes([.067+.325*i,.307,.265,.535])
        v=d.pivot(index='budget',columns='cost',values=col)
        cmap=LinearSegmentedColormap.from_list('teal14',['#f4f8f6','#a9d5c7','#196858'])
        im=a.imshow(v,cmap=cmap,norm=Normalize(*lim),aspect='auto')
        for (r,c),s in np.ndenumerate(v.to_numpy()):
            a.text(c,r,str(s),size=8.1,color='white' if im.norm(s)>.72 else '#171717',ha='center',va='center')
        a.set(xticks=range(5),xticklabels=['0','.004','.008','.012','.016'],yticks=range(5),yticklabels=['.01','.025','.05','.075','.10'] if i==0 else [])
        a.tick_params(length=0,pad=2,labelsize=8)
        a.spines[:].set_visible(False)
        a.set_title(label,size=8.8,pad=5)
        for j in np.arange(.5,4):
            a.axvline(j,c='white',lw=.68);a.axhline(j,c='white',lw=.68)
        a.add_patch(Rectangle((1.52,1.52),.96,.96,fc='none',ec='#151515',lw=1.12))
        if not i:a.set_ylabel('风险预算',size=8,labelpad=1)
    f.text(.53,.145,'机动代价系数',ha='center',va='center',size=8.2)
    for x,title,ticks in [(.09,'干预次数',[340,480,620]),(.60,'接触次数',[0,55,110])]:
        f.text(x,.054,title,ha='left',va='center',size=8)
        bar=f.add_axes([x+.126,.035,.152,.04])
        bar.imshow(np.arange(100)[None],aspect='auto',cmap=cmap)
        bar.axis('off')
        f.text(x+.12,.055,str(ticks[0]),size=8,va='center',ha='right')
        f.text(x+.284,.055,str(ticks[-1]),size=8,va='center',ha='left')
    savefig(f,'sweep15')
if __name__=='__main__':
    (X/'spec.json').write_text(json.dumps(spec,indent=2))
    example(); heat()
