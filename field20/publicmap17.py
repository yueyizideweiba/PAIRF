from plates17 import *
import json, gzip
def publayer():
 j=6378
 raw=json.load(gzip.open(Path(os.environ['U'])/f'raw/{j}.json.gz'))
 traces=[np.load(D/f'{j}_idm_{m}.npz') for m in ['paired','remove']]
 traj=[u['trace'] for u in traces]
 off=traces[0]['off'];k=int(traces[0]['ego'])
 assert int(traj[0][0,k,8])==410 and raw['scenario_id']=='a5684752a36551ab'
 assert np.allclose(traj[0][:11],traj[1][:11])
 for v in [24,25,26,27,k]:
    p=raw['objects'][v]['position'][0]
    assert np.linalg.norm(traj[0][0,v,:2]+off-[p['x'],p['y']])<.1 and traj[0][0,v,8]==raw['objects'][v]['id']
 de=traj[0][:61,k,0]-traj[1][:61,k,0]
 print('delta X',de[57],de.min(),de.max())
 f=plt.figure(figsize=(width,2.83))
 axes=[f.add_axes([.005,y,.616,.413]) for y in [.496,.018]]
 for a,t,x,lab in zip(axes,[10,57],[16,78],['(a) 首次改选   1.0 s','(b) 重新规划后   5.7 s']):
    r=35.75;half=r*2.83*.413/(.616*width)
    a.set(xlim=(x-r,x+r),ylim=(6.3-half,6.3+half),aspect='equal',xticks=[],yticks=[])
    a.set_autoscale_on(False);a.set_facecolor('#576875')
    for line in a.spines.values():line.set_edgecolor('#889995');line.set_linewidth(.4)
    for l in raw['roads']:
        if l['type'] not in ('road_edge','road_line','lane'):continue
        p=np.array([[q['x'],q['y'],q.get('z',5)] for q in l['geometry']])
        if len(p)<2:continue
        p[:,:2]-=off[None]
        if p[:,0].min()>x+r or p[:,0].max()<x-r or abs(np.median(p[:,2])-5)>4:continue
        if l['type']=='lane':
            a.plot(*p[:,:2].T,lw=.4,color='#83949f',alpha=.75,zorder=0,solid_capstyle='round')
        else:a.plot(*p[:,:2].T,lw=.8,color='#f9fbff' if l['type']=='road_line' else '#f2db9c',zorder=2,linestyle=(0,(5,3)) if l['type']=='road_line' else '-')
    for v,q in enumerate(traj[0][t]):
        xx,yy,_,_,theta,L,w,z,obj,typ,rm=q
        if rm or typ!=1 or abs(xx-x)>r or not (a.get_ylim()[0]<yy<a.get_ylim()[1]) or abs(z-5)>3:continue
        col=ego if v==k else target if v in [24,25] else aux
        offid={410:(4,14),374:(3,-11),375:(-5,11),376:(12,-12),377:(-8,-11),387:(-15,-8),388:(14,2)}.get(obj,(0,11))
        if t==57 and v==k:offid=(-17,12)
        if t==57 and v in (24,25,k):
            path=traj[0][40:t+1,v,:2]
            track(a,path,ego if v==k else cyan,'-' if v==k else '--',1.2,False)
        entity(a,S(cls='car',dimensions=[w,0,L]),[xx,yy],np.pi/2-theta,col,('自车 ' if v==k else '')+str(int(obj)),offid)
    if t==57:
        q=traj[1][t,k];a.add_patch(Polygon(corners(q[:2],np.pi/2-q[4],q[6],q[5]),fc='none',ec='#ffede8',lw=1.12,ls='--',zorder=22))
    note(a,.95,.87,lab,size=8.4,align='right') if t==10 else note(a,.03,.874,lab,size=8.36)
    scale(a,r,5) if t==57 else None
 u=f.add_axes([.701,.218,.285,.668])
 header(u,'(c) 自车位置变化')
 u.axhline(0,ls='--',c='#45535d',lw=.8)
 u.plot(np.arange(61)*.1,de,color='#006783',lw=1.6,zorder=4)
 u.scatter([5.7],[de[57]],s=24,ec='white',lw=.72,fc='#a93d1a',zorder=7)
 u.annotate('%.2f m'%de[57],xy=(5.7,de[57]),xytext=(-37,-12),textcoords='offset points',color='#a93d1a',fontsize=8.5)
 u.axvline(1,color='#888f9a',ls=':',lw=.9)
 u.set_xlim(0,6.2);u.set_xticks([0,1,2,3,4,5,6]);u.spines[['right','top']].set_visible(False)
 u.tick_params(labelsize=8,length=2,pad=2);u.grid(axis='y',color='#d9e1e8',lw=.5)
 u.set_xlabel('时间 / s',fontsize=8.35,labelpad=2);u.set_ylabel('地图横坐标差 / m',fontsize=8.3,labelpad=1)
 savefig(f,'public17')
if __name__=='__main__':publayer()
