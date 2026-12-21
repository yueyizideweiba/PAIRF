"""Retrieve additional older scenes solely to audit lane-geometry overlap."""
from pathlib import Path
import os
from concurrent import futures
import functools
import pandas as pd
from fetchlib import fetch
db=pd.read_csv(Path(__file__).with_name("prior_data.csv"),dtype={'scenario':str})
with futures.ThreadPoolExecutor(6) as ex:
 for (i,f,s,h),r in zip(ex.map(fetch,zip(db.j,db.file)),db.itertuples()):
    assert (i,f,s,h)==(r.j,r.file,r.scenario,r.sha256),i
    if i%100==0:print(i,flush=True)
