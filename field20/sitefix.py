import recheck as rc,stable as st
from recheck import *
rc.work=out/'corrected'
rc.work.mkdir(exist_ok=True)
st.stabilize()
for f in sorted(site.glob('highD_*')):
    rc.process(f)
    rows=st.fetch(f)
    data=[[e,t['frame'],*st.official(p,audit=True)] for e,t,p in rows]
    pd.DataFrame(data,columns='e f stable calls low high'.split()).to_csv(rc.work/(f.name+'.stable'),index=False)
