import time
import numpy as np
from data import Data
from known_alloys import KNOWN_ALLOYS
from problem import HEAProblem

D = Data("M1")
worst = 0.0
tf = ts = 0.0
for alloy in KNOWN_ALLOYS:
    P = HEAProblem(alloy, D)
    for T in (0.6, 0.8, 0.95):
        T = T * np.dot(P.c_known, [D.tm[e] for e in P.el])
        sys = P.system(T)
        for ref in sys.bases:
            mu = sys.mu(ref if ref != "BCC" else "BCC", P.c_known)
            for ph in sys.bases:
                t0 = time.time(); f, _ = sys.driving_force(ph, mu); tf += time.time() - t0
                t0 = time.time(); s, _ = sys.driving_force_scipy(ph, mu); ts += time.time() - t0
                worst = max(worst, f - s)
                if f - s > 1e-3:
                    print(f"{alloy['name']} T={T:.0f} ref={ref} ph={ph}: fast={f:+.4f} scipy={s:+.4f}")
print(f"max(fast - scipy) = {worst:+.2e} RT  (positive => fast missed a lower minimum)")
print(f"time fast={tf:.1f}s scipy={ts:.1f}s")
