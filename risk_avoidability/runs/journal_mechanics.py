"""Constraint geometry and phase examples for the same rounD case as the maps."""
from journal_style import *
from experiments.solver.primitives import friction_lat_cap
mu=.8
rad=mu*9.81
cap=7.75
x=np.linspace(0,cap,501)
lat=np.array([friction_lat_cap(v,dict(mu=mu,cap_lat_mps2=cap)) for v in x])
d=get('rounD',2)
r=d['rows'][36]
acts=[(a,p) for a,p,*_ in r['actions'] if a['set_name']=='ue']
a,p=next((a,p) for a,p in acts if a['kind']=='combo' and a['a_long']==cap*.75 and a['y_lat']<-1.8)
axial=a['a_long']
ay=4*abs(a['y_lat'])/a['duration']**2
assert abs(ay-friction_lat_cap(axial,dict(mu=mu,cap_lat_mps2=cap)))<1e-5
xl='纵向减速度 / (m/s²)'
yl='横向加速度幅值 / (m/s²)'
def bounds(b,title='',label=True):
    t=np.linspace(0,np.pi/2,401)
    b.plot(rad*np.cos(t),rad*np.sin(t),color=red,ls='--',lw=1.3)
    b.set(aspect='equal',xlim=(0,8.55),ylim=(0,8.55),xticks=range(0,9,2),yticks=range(0,9,2))
    grid(b,xl,yl if label else None,title,'both')
def envelope(b):
    b.fill_between(x,lat,color='#dcece7')
    b.plot(x,lat,color=green)
    b.plot([cap]*2,[0,lat[-1]],color=green)
def mark(b):
    b.plot([0,axial,axial],[ay,ay,0],ls=':',lw=1.1,c=slate)
    b.scatter(axial,ay,s=45,facecolor=red,edgecolor='white',zorder=4)
    b.annotate('(%.2f, %.2f)'%(axial,ay),(axial,ay),xytext=(-7,-18),textcoords='offset points',ha='right',fontsize=8)
def friction():
    fig,(a1,b)=plt.subplots(1,2,figsize=(8.9,3.65));fig.subplots_adjust(wspace=.35)
    a1.add_patch(plt.Circle((0,0),rad,fc='#e5eef7',ec=blue,lw=1.45))
    a1.set(aspect='equal',xlim=(-9,9),ylim=(-9,9),xticks=range(-8,9,4),yticks=range(-8,9,4))
    a1.axhline(0,color=slate,lw=.9);a1.axvline(0,color=slate,lw=.9)
    a1.annotate('',(-axial,-ay),(0,0),arrowprops=dict(arrowstyle='-|>',color=red,lw=1.7))
    a1.text(-4.7,3.4,'制动与左转',ha='center');a1.text(4.3,3.4,'加速与左转',ha='center')
    a1.text(4.2,-3.4,'加速与右转',ha='center');a1.text(-4.6,-2.1,'制动',ha='center')
    a1.text(-1.7,-6.25,'右转',ha='center')
    grid(a1,'纵向加速度 / (m/s²)','横向加速度 / (m/s²)','(a) 摩擦圆  μ = 0.8','both')
    bounds(b,'(b) 制动时的剩余横向能力');envelope(b);mark(b)
    b.text(2.85,2.46,'可行域',color=green,ha='center')
    save(fig,'摩擦圆1')
    fig,ax=plt.subplots(1,3,figsize=(10,2.95));fig.subplots_adjust(wspace=.24)
    for j,b in enumerate(ax):
        bounds(b,['(a) 车辆上限','(b) 舒适约束','(c) 紧急动作候选'][j],not j)
        if not j:
            b.fill_between(x,cap,color='#e4edf6')
            b.plot([0,cap,cap],[cap,cap,0],color=blue)
            b.text(3.8,3.5,'7.75 × 7.75',ha='center',c=blue)
        elif j==1:
            envelope(b)
            b.add_patch(Rectangle((0,0),3,3,ec=blue,fc='#adcee8',lw=1.35))
            b.text(1.5,1.5,'舒适域',ha='center',va='center',fontsize=9)
        else:
            envelope(b)
            for u,v in acts:b.plot(u['a_long'],4*abs(u['y_lat'])/u['duration']**2,'o',color=blue,ms=5,clip_on=False)
            mark(b)
    key(fig,['附着极限','联合可行域','候选动作'],[line(red,'--'),Patch(color='#c5dfd6'),Line2D([],[],color=blue,marker='o',ls='')])
    save(fig,'摩擦圆2')
    fig,(b,c)=plt.subplots(1,2,figsize=(8.9,3.45));fig.subplots_adjust(wspace=.36)
    bounds(b,'(a) 组合机动约束');envelope(b);mark(b)
    b.text(2.85,3.0,'剩余横向能力',ha='center',fontsize=9)
    b.text(2.85,2.15,'%.2f m/s²'%ay,ha='center',color=green)
    t=np.linspace(0,3,301);u=np.clip((t-a['t_react'])/a['duration'],0,1)
    y=abs(a['y_lat'])*np.where(u<.5,2*u*u,1-2*(1-u)**2)
    c.axvspan(0,a['t_react'],color='#e7eaee')
    c.plot(t,y,color=blue)
    c.plot(T,np.interp(T,t,y),'o',ms=3.4,color=blue)
    c.axvline(a['t_react']+a['duration'],ls='--',color=slate,lw=1)
    c.set(xlim=(0,3),ylim=(0,2.35))
    c.text(.35,1.15,'反应段',ha='center',rotation=90)
    c.text(2.45,2.02,'%.2f m'%y[-1],ha='center',color=blue)
    grid(c,'时间 / s','右向位移 / m','(b) 横移过程','both')
    save(fig,'组合机动计算')
def grades():
    fig,ax=plt.subplots(1,4,figsize=(11,2.95),sharey=True);fig.subplots_adjust(wspace=.24)
    samples=[0,24,36,73]
    for i,j in enumerate(samples):
        v=d['rows'][j];assert v['phase']==phases[i]
        b=ax[i];m=np.array([v[k] for k in ['p','c','u']])*100
        b.bar(range(3),m,color=[blue,green,gold],width=.62)
        b.set(yscale='log',ylim=(.004,250),xticks=range(3),xticklabels=['保持','舒适','紧急'],yticks=[.01,.1,1,10,100],yticklabels=['0.01','0.1','1','10','100'])
        b.axhline(5,ls='--',color=red,lw=1.1)
        for k,w in enumerate(m):
            b.annotate('%.3f'%w if w<.1 else '%.2f'%w,(k,w),xytext=(0,4),textcoords='offset points',ha='center',fontsize=8)
        grid(b,'%.2f s'%timing(d)[j],'最小接触风险 / %' if i==0 else None)
        b.set_title(f'({chr(97+i)}) '+phname[i],color='#17222c')
    key(fig,['保持动作','舒适动作集','紧急动作集','5% 阈值'],[Patch(color=v) for v in (blue,green,gold)]+[line(red,'--')])
    save(fig,'分级')
    fig,b=plt.subplots(figsize=(9.6,3.15))
    b.axis('off');b.set(xlim=(0,100),ylim=(0,36))
    for i,t in enumerate(['保持风险','舒适集最小风险','紧急集最小风险','判定相态']):
        b.text(10,30-i*8,t,ha='center',va='center')
    for j in range(4):
        x=20+j*20
        for i in range(3):
            exceed=i<j
            fc='#f7dcd6' if exceed else '#dcefe8' if i==j else '#f0f2f4'
            b.add_patch(Rectangle((x+1,27-i*8),18,6,fc=fc,ec='#829097',lw=.65))
            b.text(x+10,30-i*8,'> ε' if exceed else '≤ ε' if i==j else '无需检验',ha='center',va='center')
        b.plot([x+1,x+19],[9.5]*2,color=phasec[j],lw=2.6)
        b.text(x+10,6,phname[j],ha='center',va='center',size=12)
    save(fig,'分级2')
if __name__=='__main__':friction();grades()
