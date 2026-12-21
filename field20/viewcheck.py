"""Check logged locations against original CSV and recording-specific image scales."""
from recheck import *
def check():
    data=pd.concat([pd.read_csv(f) for f in sorted(out.glob('view_*.csv'))],ignore_index=True)
    data=data.drop_duplicates(['dataset','recording','frame','id'])
    q=[]
    for (ds,r),part in data.groupby(['dataset','recording']):
        t,c,scale=raw(ds,int(r))
        for v in part.itertuples():
            row=t.loc[(v.id,v.frame)]
            assert v.cls==c[v.id]
            pos=np.array([row.xCenter,row.yCenter])
            pixel=pos*np.array([1,1 if ds=='highD' else -1])/scale
            sz=(row.width,row.length) if min(row.width,row.length)>0 else dims[v.cls]
            err=[abs(pos-[v.X,v.Y]).max(),abs(pixel-[v.column,v.row]).max(),
                 abs(np.angle(np.exp(1j*(row.yaw-v.yaw)))),abs(np.array(sz)-[v.width,v.length]).max()]
            assert max(err)<1e-5,(ds,r,v.id,v.frame,err)
            q.append([ds,r,v.frame,v.id,v.cls,*err])
    a=pd.DataFrame(q,columns='ds recording frame id cls meter pixel rad size'.split())
    print(len(a),a.iloc[:,5:].max())
    a.to_csv(out/'verified_views.csv',index=False)
if __name__=='__main__':check()
