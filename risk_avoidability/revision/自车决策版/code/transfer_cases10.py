"""Trace a benefit and a failure of P vs. the identical controller without P."""
import traffic10,unseen10
from trace10 import get_trace
if __name__=='__main__':
    get_trace(unseen10,'aware',1840577,2048,1671,['mean','protect'],'novel')
    get_trace(traffic10,'resume',978013,1024,253,['mean','protect'],'primary')

