"""Replay saved decision states through the current loopback display. No CARLA server needed."""
import sys
import os
import time
import io
import shutil
import subprocess
import tempfile
import socket
from pathlib import Path
from urllib.request import urlopen
from PIL import Image
import numpy as np
base=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as d:
    w=Path(d)
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        port=s.getsockname()[1]
    proc=subprocess.Popen([sys.executable,'-B',str(base/'live.py')],env=dict(os.environ,LIVE_ROOT=d,VIEW_PORT=str(port)),stdout=subprocess.PIPE,text=True)
    try:
        addr=proc.stdout.readline().strip()
        assert addr=='http://127.0.0.1:'+str(port)
        assert urlopen(addr+'/',timeout=2).status==200
        files=sorted((base/'records'/'middle').glob('state*.npz'))
        assert len(files)==28
        check=np.loadtxt(base/'timing.log',skiprows=1)
        rows=[]
        for i,f in enumerate(files):
            shutil.copyfile(f,w/'writing.tmp')
            os.replace(w/'writing.tmp',w/'live.npz')
            row=np.fromstring(proc.stdout.readline().strip(),sep=' ')
            assert len(row)==4
            np.testing.assert_allclose(row[:3],check[i,:3],rtol=0,atol=1e-6)
            with urlopen(addr+'/live.jpg?t='+str(i),timeout=2) as f:
                pic=Image.open(io.BytesIO(f.read()))
                pic.load()
                assert pic.size==(1600,900)
            rows.append(row)
            print(i, *row[1:])
        a=np.array(rows)
        print('28 archived states, render + JPEG in ms, median',np.median(a[:,3]),'max',a[:,3].max())
    finally:
        proc.terminate()
        proc.wait(timeout=8)
