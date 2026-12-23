import subprocess,io,os,pandas as pd
from pathlib import Path
def trace(s=64,i=51517626,j=427):
 z=subprocess.run(['./driver',str(s),str(j+1),str(i)],env={**os.environ,'ONLY':str(j),'TRACE':'1'},capture_output=True,check=True)
 x=pd.read_csv(io.BytesIO(z.stderr),names='mode step sequence brake de offset v dr r ar dc c ac gapRC gapER mask xF f heading theta delay choice'.split())
 z=pd.read_csv(io.BytesIO(z.stdout))
 return x,z
if __name__=='__main__':
 x,z=trace();x.to_csv('example.csv',index=False)
