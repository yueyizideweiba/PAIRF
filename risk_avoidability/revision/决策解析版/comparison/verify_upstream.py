"""Optional verification against the CARLA authors' tagged 0.9.15 sources."""
from pathlib import Path
import hashlib,urllib.request,concurrent.futures

def check(line):
    expected,file=line.split()
    url='https://raw.githubusercontent.com/carla-simulator/carla/0.9.15/PythonAPI/carla/'+file
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url,timeout=8) as response:data=response.read()
            break
        except OSError:
            if attempt==3:raise
    actual=hashlib.sha256(data).hexdigest()
    if expected!=actual:raise ValueError((file,expected,actual))
    return 'verified '+file
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    for result in pool.map(check,Path('agents.sha256').read_text().splitlines()):print(result)
