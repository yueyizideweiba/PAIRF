"""Matched 10,368-case experiment. Change only the nominal crossing projection
relative to fixed_*.csv.gz. Environment and response re-ranking retain y=0.
The base field20/roll15.* files are never modified.
"""
import ctypes
import os
import sys
from pathlib import Path

from branch27 import s
import split17

def aligned_nominal_model():
    if os.environ.get("FIXED", "1") != "1":
        raise RuntimeError("This experiment requires a road-fixed crossing line.")
    # The two calls in action21.world use the same global C++ entry point.
    assert s.a.predict17 is split17.predict17
    assert split17.predict17.__globals__ is vars(split17)
    library = ctypes.CDLL(str(Path(__file__).resolve().with_name("aligned_roll27.so")))
    library.paired.argtypes = split17.extra.paired.argtypes
    library.paired.restype = split17.extra.paired.restype
    assert library._handle != split17.extra._handle
    split17.extra = library

KINDS = s.SHIFT + s.NEW + s.BASE
MODES = "hold ref drop direct worst tail pair raw".split()

if __name__ == "__main__":
    tag, part, parts, n, seed, *policies = sys.argv[1:]
    assert (tag, int(n), int(seed), policies) == ("aligned", 576, 41361999, MODES)
    assert len(KINDS) == len(set(KINDS)) == 18
    aligned_nominal_model()
    for j, kind in enumerate(KINDS):
        if j % int(parts) == int(part):
            s.run(tag, kind, int(seed) + 761*j, int(n), True, policies)
