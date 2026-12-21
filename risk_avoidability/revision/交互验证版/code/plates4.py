from excheck4 import *
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
def compare():
 f,ax=layout(2,3,4.72,.295,.23,gap=.026,space=.035)
 colors=['#8bd2b2','#ffcf47','#eb6e4e','#36d8ff']
 report=[]
 for j,key in enumerate([X,T]):
  c=current(key)
  d=np.load(m.out/('compare'+str(c.e)+'.npz'))
  x,y=d['x'],d['z'];truth,peak,acc=d['score'];truth=truth>.5
  assert (truth==replay_grid(c.parts,inputs(*zip(*[p[:3] for p in c.parts]))[1][0],(np.stack(np.meshgrid(x,y),-1).reshape(-1,2)-c.center)@inputs(*zip(*[p[:3] for p in c.parts]))[1][0]).reshape(truth.shape)).all()
  v=valid(c,x,y)
  pix=c.ext[1]/c.bg.shape[1]
  col,line=np.meshgrid(np.rint(x/pix).astype(int),np.rint(-y/pix).astype(int))
  v &= c.bg[line,col,:3].max(-1)>.05
  center=c.center+([-4,-7.7] if not j else [.9,-.85]);rad=14.25 if j else 14.8
  for h,a in enumerate(ax[j]):
   if j==0:header(a,['(a) 直行回放的起点分类','(b) TUM 峰值的错判','(c) 累计接触的错判'][h])
   mapview(a,c,center,rad)
   # All layers are point evaluations, never contours across prohibited cells.
   xx,yy=np.meshgrid(x,y)
   masks=[v&~truth,v&truth]
   if h:
    pred=[peak,acc][h-1]>.5
    miss,fp=v&truth&~pred,v&~truth&pred
    masks=[masks[0]&~fp,masks[1]&~miss,miss,fp]
    report.append([*key,h,int(v.sum()),int((v&truth).sum()),int(miss.sum()),int(fp.sum())])
    note(a,.045,.927,'漏报 %d　多报 %d'%(miss.sum(),fp.sum()))
   else:note(a,.044,.927,'%s　%d 个可行起点'%(c.ds,v.sum()))
   for ix,(u,col) in enumerate(zip(masks,colors)):
    a.scatter(xx[u],yy[u],marker='s',s=3.25 if ix>=2 else 2.45,lw=0,c=col,alpha=(.94 if ix>=2 else (.38 if h else .85)),zorder=5,rasterized=True)
   for i in c.cur:
    if np.max(abs(c.cur[i].position-center))>rad or i in [558,560]:continue
    off={97:(-26,5),556:(-22,11),6:(14,-14),3:(12,6),558:(-14,-12),560:(12,-14),89:(-20,6),555:(23,-13),95:(22,6),557:(18,-12),559:(-23,5)}.get(i,(13,12))
    actor(a,c,i,off,txt='行人89' if i==89 else None,co=ego if i==c.e else (target if i in (95,557) else aux))
   scale(a,rad,4)
 f.legend(handles=[Line2D([],[],marker='s',markerfacecolor=co,markeredgecolor='#466578',mew=.45,markersize=7,ls='none',label=l) for co,l in zip(colors,['回放分离','回放接触','漏报','多报'])],ncol=4,fontsize=8.2,handletextpad=.1,columnspacing=2,loc='center',bbox_to_anchor=(.5,.03),borderpad=0)
 df=pd.DataFrame(report,columns='ds rec id frame method valid hits miss fp'.split());print(df);df.to_csv(m.out/'spatial4.csv',index=False)
 save(f,'compare4')
def replace8():
 key=('exiD',79,197,5150)
 c=current(key);i=195;j=1;k=16;q=19
 g=gap(c,i,k,j);t=np.flatnonzero(g<=0)[0]
 assert c.sel==q and c.tab.hit[k] and not c.tab.hit[q] and c.tab.road[k] and c.tab.road[q]
 gt=c.gt[i];a0=c.xy[j,k,t];a1=c.xy[j,q,t];p=gt[t,:2]
 print('FIG8',t+1,'at',a0,a1,p,'gaps',g[t],gap(c,i,q,j)[t],gap(c,i,q,j).min(),c.margin[:,:,q].min())
 print('IDs',[(v,np.round(c.gt[v][t,:2]-p,1)) for v in c.ids])
 print(c.tab.loc[[0,k,q],['action','w','h','hit','road']]);print('BASE',c.ref)
 f,ax=layout(1,3,2.18,.275,.235,gap=.026)
 for h,a in enumerate(ax[0]):
  header(a,['(a) 观测时刻，0 s','(b) 仅转向，2.88 s','(c) 制动并转向，2.88 s'][h])
  act=k if h==1 else q
  center=(a1+p)*.5-[0,1.05] if h else (np.array(c.cur[i].position)+c.center)*.5
  rad=11.4 if h else 16.4
  mapview(a,c,center,rad)
  if not h:
   for u,v in [(c.e,(-18,23)),(192,(-11,-17)),(i,(15,20))]:actor(a,c,u,v,co=ego if u==c.e else (target if u==i else aux))
   for u in [c.e]:
    loc=np.array(c.cur[u].position);vec=np.array(c.cur[u].velocity)
    a.annotate('',xy=loc+vec*.32,xytext=loc+vec*.12,arrowprops=dict(arrowstyle='-|>',color='white',lw=1.05))
  else:
   loc=c.xy[j,act,t];track(a,c.xy[j,act,:t+1],ego,lw=1.55)
   track(a,gt[:t+1,:2],cyan,'--',1.4)
   tr=c.gt[187][t];actor(a,c,187,(28,-6),co=aux,pos=tr[:2],yaw=tr[2])
   edge='#ff7052' if h==1 else WHT
   actor(a,c,c.e,(-21,23),edge=edge,pos=loc,yaw=c.yaw[j,act,t])
   actor(a,c,i,(27,-8),edge=edge,pos=p,yaw=gt[t,2])
   if h==2:
    a.add_patch(Polygon(corners(a0,c.yaw[j,k,t],c.obj.dimensions[0],c.obj.dimensions[2]),ec=WHT,fc='none',lw=.87,ls='--',zorder=18))
    a.annotate('',xy=a0+[0,3.2],xytext=a1+[0,3.2],arrowprops=dict(arrowstyle='<->',shrinkA=0,shrinkB=0,lw=.95,color=WHT))
    a.text(*((a1+a0)*.5+[0,3.85]),'7.99 m',fontsize=8,ha='center',color=WHT,path_effects=[pe.withStroke(linewidth=2,foreground=ink)])
   note(a,.048,.9,'首次接触' if h==1 else '未接触')
  scale(a,rad,5 if not h else 3)
 keylines(f,[('自车候选路径',ego,'-'),('195 号车实测轨迹',cyan,'--'),('仅转向时的车身位置',white,'--')],y=.119)
 save(f,'maneuver4')
if __name__=='__main__':compare();replace8()
