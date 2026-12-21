"""Fig 9/5. Sensitivity on each fixed set of feasible starts. Fig 12/7. Matched first contacts."""
from framework14 import *
S=V/'study/new'
spec=dict(claim='Increasing tolerance suppresses interventions, contact rates respond differently by site. Secondary checks and the incremental term need separate contrasts.',
 metric='Any first contact; interventions',unit='episodes, percentage points',direction='decreasing for contact',visual_form='heatmaps and paired intervals',focal_series='tier',baselines=['solo14','protect','nop'],order=['base','new','blind','aware','restart'],width_mm=176,height_inches=[1.94,2.1],uncertainty='20000 paired resamples of initial states for contrasts. No pooling of response twins. Grid counts are exact.',annotations='print individual counts and denominators; intervals vs ego only',precision='integer count, 2 decimal pp',formats=['pdf','svg','png'])
import json
(S/'spec.json').write_text(json.dumps(spec,indent=2))
def heat():
    df=pd.read_csv(S/'sweep.csv').query('eta==1 and cap==.02 and mix==.5')
    f=plt.figure(figsize=(width,1.94))
    from matplotlib.colors import Normalize
    for i,(key,label,col,lim) in enumerate([('main','(a)  主样本干预','changed',[340,620]),('main','(b)  主样本接触','hits',[0,110]),('held','(c)  留出地点接触','hits',[0,110])]):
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
    savefig(f,'sweep14')
def paired():
    tab=pd.read_csv(S/'sim.csv')
    eff=pd.read_csv(S/'effects.csv').query("metric=='hit' and policy=='solo14'").set_index('group')
    f=plt.figure(figsize=(width,2.1))
    a=f.add_axes([.60,.236,.383,.62])
    a.set(ylim=(4.5,-.5),xlim=(-4,1),xticks=np.arange(-4,2),yticks=[],xlabel='接触率差 / 百分点')
    a.tick_params(labelsize=8,length=2,pad=2)
    a.xaxis.labelpad=2;a.spines[['left','bottom']].set_visible(False);a.grid(axis='x')
    a.axvline(0,c='#555555',lw=.8)
    def t(x,y,label,c='#171717',ha='right',fs=8.3):
        f.text(x,.856-.124*(y+.5),str(label),ha=ha,va='center',color=c,size=fs)
    xs=[.012,.213,.309,.395,.487,.564]
    for x,s in zip(xs,['场景组','例数','仅查自车','原规则','去新增项','新规则']):t(x,-1,s,'#363e3c','left' if x==.012 else 'right')
    t(.79,-1,'新规则相对仅查自车','#363e3c','center',8.6)
    for j,y in enumerate([.858,.238]):f.add_artist(Line2D([.009,.985],[y,y],transform=f.transFigure,c='#bbc9c4',lw=.65))
    for j,(key,name) in enumerate(zip(spec['order'],['基础交互','横穿时机变化','后车只跟驰','后车兼顾横穿','横穿车二次让行'])):
        d=tab.query('group==@key').set_index('policy')
        r=eff.loc[key];assert d.hit.tier==r.after and d.hit.solo14==r.before
        vals=[name,int(r.n),d.hit.solo14,d.hit.protect,d.hit.nop,d.hit.tier]
        for i,(x,s) in enumerate(zip(xs,vals)):t(x,j,s,'#145a49' if i==5 else '#171717','left' if i==0 else 'right')
        a.plot([r.low,r.high],[j,j],c='#1f6f5f',lw=1.18)
        a.plot(r.pp,j,marker='o',ms=5.4,mec='white',mew=.65,c='#1f6f5f')
    f.text(.013,.108,'各列按相同初态计数，接触越少越好。',size=8.3)
    savefig(f,'interval14')
if __name__=='__main__':heat();paired()

