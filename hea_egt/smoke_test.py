"""usage: python smoke_test.py VARIANT MINLP_TIME [alloy indices...]"""
import sys as _s
import time
import numpy as np
from data import Data
from known_alloys import KNOWN_ALLOYS
from problem import HEAProblem
from game import replicator_validate

variant, tl = _s.argv[1], float(_s.argv[2])
idx = [int(x) for x in _s.argv[3:]] or list(range(len(KNOWN_ALLOYS)))
D = Data(variant)
for i in idx:
    alloy = KNOWN_ALLOYS[i]
    P = HEAProblem(alloy, D, minlp_time=tl)
    T = 0.8 * np.dot(P.c_known, [D.tm[e] for e in P.el])
    t0 = time.time()
    res = P.evaluate(P.c_known, T)
    t1 = time.time() - t0
    t0 = time.time()
    rv = replicator_validate(P.system(T), P.c_known, alloy["target"], n_starts=10)
    print(f"{alloy['name']:<14} T={T:5.0f}K obs={alloy['observed']:<7} MINLP={res['constitution']:<9} "
          f"{[(l, round(f, 3)) for l, f in res['phases']]} cert={res['certified_nash']} r={res['br_rounds']} "
          f"margin={res['margin']:+.3f} [{t1:.1f}s] | repl {rv['n_converged']}/{rv['n_starts']} "
          f"{sorted(set(rv['outcomes']))} [{time.time()-t0:.1f}s]", flush=True)
