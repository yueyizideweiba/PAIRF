from scenes import *
def cases(t):
    return dict(
      left=cut(28,12,2.10,t,branch='oppL'),
      crossing=cut(28,12,1.85,t),
      merge=merge(30,13,1.60,t),
      middle=stopped(offset=t))
def camera(name,c):
    c['camera']=[-193,2,42,84] if name in ('crossing','left') else [35,202,44,84]
    c['steps']=135;return c
if __name__=='__main__':
    pilot={k:camera(k,c) for k,c in cases(0.).items()}
    Path('show.json').write_text(json.dumps(pilot,indent=1))
    study={}
    for i,(dt,ds,dx,law) in enumerate([(-.12,.35,-2.,'idm'),(.1,-.35,2.,'safe'),(-.08,-.35,1.,'safe'),(.08,.35,-1.,'idm')]):
        alt=dict(
          left=cut(28,12+ds,2.10+dt,dx,branch='oppL'),
          crossing=cut(28,12+ds,1.85+dt,dx),
          merge=merge(30,13+ds,1.60+dt,dx),
          middle=stopped(32+2*dt,14+ds,offset=dx,lead=13.5+dx))
        for k,c in alt.items():
            c['law']=law
            c['delay']=[0,11+i,11-i,7+i,8,10]
            study[k+str(i)]=camera(k,c)
    Path('study.json').write_text(json.dumps(study,indent=1))
