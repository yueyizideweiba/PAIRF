"""Numerical resolution check with identical origins and the same public PDE code."""
from external_field import drift,groups,out,measure
import pandas as pd,numpy as np
def run():
    rows=[]
    for z,e,os,g,y in groups():
        values=drift(e,os,g,dx=1.)
        ap,rc=measure(y,values) if y.any() and not y.all() else (np.nan,np.nan)
        rows.append((z.ds,z.r,z.e,z.f,ap,rc))
    d=pd.DataFrame(rows,columns='ds r e f ap recall'.split())
    d.to_csv(out/'drift_fine.csv',index=False)
    print(d.groupby(['ds','r'])[['ap','recall']].mean().mean())
if __name__=='__main__':run()
