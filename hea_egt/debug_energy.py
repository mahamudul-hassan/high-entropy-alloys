import numpy as np
from data import Data
from known_alloys import KNOWN_ALLOYS
from problem import HEAProblem

D = Data()
for idx in [0, 5, 7]:
    alloy = KNOWN_ALLOYS[idx]
    P = HEAProblem(alloy, D)
    T = 0.8 * np.dot(P.c_known, [D.tm[e] for e in P.el])
    sys = P.system(T)
    c = P.c_known
    print(f"\n{alloy['name']}  T={T:.0f}K  RT={sys.RT:.0f} J/mol  phases={P.phases}")
    for b in sys.bases:
        if b == "BCC":
            g, eta = sys.g("BCC", c)
            print(f"  g_{b:3s} = {g*sys.RT/1000:+8.3f} kJ/mol   (order max|eta|={np.max(np.abs(eta)):.3f})")
        else:
            s = sys._struct(b, c)[0]
            print(f"  g_{b:3s} = {sys.g_dis(b, c)*sys.RT/1000:+8.3f} kJ/mol   (struct excess {s*sys.RT/1000:+.2f})")
