"""Decouple longitudinal right-of-way decisions from lateral risk transfer.
Only steer differently if ego would steer. Match the current braking command.
No state, ID, simulator label or scenario switches enter the added constraint.
"""
from transfer21 import *
import inspect
src=inspect.getsource(reserve21.rank)
src=src.replace('    bg=e',"""    if 'lock' in mode:ok&=cmd[None,:]==cmd[r,None]
    bg=e""")
reserve21.cmd=cmd
exec(src,vars(reserve21))
refit21.rank=reserve21.rank
more=[('outside',k,8932459+683*j,1152) for j,k in enumerate(families)]
outside=[('final',k,5190161+71*j,768) for j,k in enumerate(families+['restart','resume','aware','cross','reveal','watch','courtesy','queue','commit','cautious'])]
def prepare(k):
    if k in families:a.trial17=a.unseen17=simulator()
    else:select_environment(k)
modes='bufferreservelock bufferreservelockplain bufferreservelockraw'.split()
if __name__=='__main__':
    import os
    batch=more+outside+groups
    for tag,kind,s,n in batch[int(sys.argv[1])::int(sys.argv[2])]:
        prepare(kind)
        run(tag,kind,s,n,modes+(['hold','solo'] if tag=='final' else []))
