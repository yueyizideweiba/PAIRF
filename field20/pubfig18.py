"""Georeferenced vehicle states in PufferDrive. All geometry shares the simulator translation."""
from plates17 import *
from egomap18 import data
import gzip,json
def draw():
 v,r,offset,k,g=data()
 raw=json.load(gzip.open(Path(os.environ['U'])/'raw/6643.json.gz'))
 assert raw['scenario_id']=='fbe0acda68cb076b'
 actors=[k,1,31,129]
 for i in actors:
    p=raw['objects'][i]['position'][0]
    assert v[0,i,8]==raw['objects'][i]['id'] and np.linalg.norm(v[0,i,:2]+offset-[p['x'],p['y']])<.01
 f=plt.figure(figsize=(width,2.73))
 for j,t in enumerate([3,24]):
    a=f.add_axes([.002+.338*j,.036,.327,.829])
    h=20;rng=2*h*.327*width/(2.73*.829)
    a.set(xlim=(17-rng/2,17+rng/2),ylim=(-5,35),aspect='equal',xticks=[],yticks=[])
    a.set_facecolor('#4a5b67');a.set_autoscale_on(False)
    header(a,['(a) 首次改选   0.3 s','(b) 交会时刻   2.4 s'][j])
    for line in a.spines.values():line.set_linewidth(.4);line.set_edgecolor('#3b5058')
    for l in raw['roads']:
        if l['type'] not in ('road_edge','road_line','lane','crosswalk'):continue
        p=np.array([[q['x'],q['y'],q.get('z',-34.)] for q in l['geometry']])
        if len(p)<2 or abs(np.median(p[:,2])+34)>3:continue
        p[:,:2]-=offset[None]
        if p[:,0].min()>40 or p[:,0].max()<-6 or p[:,1].min()>38 or p[:,1].max()<-8:continue
        if l['type']=='lane':a.plot(*p[:,:2].T,c='#8ca0a7',alpha=.72,lw=.54,zorder=0)
        elif l['type']=='crosswalk':a.add_patch(Polygon(p[:,:2],fc='#bbcbd3',alpha=.36,ec='#fafafa',lw=.6))
        else:a.plot(*p[:,:2].T,c='#f7fafc' if l['type']=='road_line' else '#eed38f',lw=.85,zorder=2,ls=(0,(5,3)) if l['type']=='road_line' else '-')
    for i,offid in zip(actors,[[(26,11),(-20,10),(21,-6),(9,-13)],[(25,-13),(-23,6),(-22,8),(16,10)]][j]):
        q=v[t,i]
        xx,yy,_,_,theta,L,w,z,obj,typ,rm=q
        assert not rm
        col=ego if i==k else target if i==31 else aux
        if j and i!=129:track(a,v[3:t+1,i,:2],col,'-' if i==k else '--',1.36,False)
        entity(a,S(cls='car' if typ==1 else 'pedestrian',dimensions=[w,0,L]),[xx,yy],np.pi/2-theta,col,('自车 ' if i==k else '行人 ' if i==129 else '')+str(int(obj)),offid)
    if j==1:scale(a,rng/2,5)
 u=f.add_axes([.745,.209,.24,.656])
 header(u,'(c) 自车与 576 的间隙')
 for y,c,ls,tag,marker in zip(g,['#0c6888','#ae4922'],['-','--'],['计入 P','去除 P'],['o','s']):
    x=np.arange(21,26)*.1
    u.plot(x,y[21:26],ls=ls,lw=1.35,c=c,marker=marker,ms=4.5,mec='white',mew=.55,label=tag)
    idx=np.argmin(y[:26])
    u.annotate('%.2f'%y[idx],(idx*.1,y[idx]),xytext=(-4 if idx==25 else -11,9 if idx==25 else -13),ha='center',textcoords='offset points',color=c,fontsize=8.38)
 u.set_xticks([2.1,2.2,2.3,2.4,2.5]);u.set_xlim(2.066,2.535);u.set_ylim(.46,4.98);u.set_yticks([1,2,3,4])
 u.set_xlabel('时间 / s',fontsize=8.35,labelpad=2);u.set_ylabel('投影间隙 / m',fontsize=8.35,labelpad=1)
 u.spines[['right','top']].set_visible(False)
 u.tick_params(labelsize=8,length=2,pad=2);u.grid(axis='y',color='#d9e1e8',lw=.5)
 u.legend(loc='upper right',fontsize=8,frameon=False,borderpad=.1,handlelength=1.8)
 savefig(f,'public18')
if __name__=='__main__':draw()
