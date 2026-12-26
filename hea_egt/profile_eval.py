import cProfile, pstats, time
import numpy as np
from data import Data
from known_alloys import KNOWN_ALLOYS
from problem import HEAProblem

D = Data("M1")
P = HEAProblem(KNOWN_ALLOYS[0], D, minlp_time=0.5)
T = 0.8 * np.dot(P.c_known, [D.tm[e] for e in P.el])
pr = cProfile.Profile()
t0 = time.time()
pr.enable()
for u in np.random.default_rng(0).uniform(-1, 1, (3, P.dim)):
    P(u)
pr.disable()
print(f"3 evals: {time.time()-t0:.1f}s")
pstats.Stats(pr).sort_stats("cumulative").print_stats(18)
