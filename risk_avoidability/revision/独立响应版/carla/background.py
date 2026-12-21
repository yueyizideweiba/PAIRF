"""Paired safety ablation. Censor measurements at first reported contact."""
from pathlib import Path
import types
source=Path('simulate.py').read_text()
source=source.replace("snap=w.get_snapshot()","snap=w.get_snapshot()\n            if events and step>1:break\n            if ped is not None and snap.find(ped.id) is None:break")
# Retain first-contact events if the actor was removed on the next world tick.
source=source.replace('sorted(e for e in events if e[0]<=logs[-1][\'frame\'])','sorted(events)')
simulate=types.ModuleType('paired')
exec(compile(source,'simulate.py','exec'),simulate.__dict__)
from traffic import driving
def disable_pedestrian_check(i,refs,obs,now,cruise,law,van):
    return driving(i,refs,obs[:3]+(None,),now,cruise,law,van)
if __name__=='__main__':
    simulate.driving=disable_pedestrian_check
    simulate.main()
