"""Benchmark set: 10 well-documented HEAs / MPEAs with their experimentally
reported phase constitution.

`target` names the set of model phases that counts as the observed
structure: 'BCC' covers both disordered A2 and ordered B2, because
AlCoCrFeNi is A2+B2.
"""

KNOWN_ALLOYS = [
    # name,               composition (molar ratios),                      observed phase,  target phases
    dict(name="CoCrFeMnNi",     comp=dict(Co=1, Cr=1, Fe=1, Mn=1, Ni=1),    observed="FCC",    target=["FCC"],
         ref="Cantor et al. 2004, Mater. Sci. Eng. A"),
    dict(name="CoCrFeNi",       comp=dict(Co=1, Cr=1, Fe=1, Ni=1),          observed="FCC",    target=["FCC"],
         ref="widely reported single-phase FCC"),
    dict(name="CoCrNi",         comp=dict(Co=1, Cr=1, Ni=1),                observed="FCC",    target=["FCC"],
         ref="Gludovatz et al. 2016, Nat. Commun."),
    dict(name="Al0.3CoCrFeNi",  comp=dict(Al=0.3, Co=1, Cr=1, Fe=1, Ni=1),  observed="FCC",    target=["FCC"],
         ref="AlxCoCrFeNi series (FCC for x<~0.5)"),
    dict(name="AlCoCrFeNi",     comp=dict(Al=1, Co=1, Cr=1, Fe=1, Ni=1),    observed="BCC+B2", target=["BCC", "B2"],
         ref="AlxCoCrFeNi series (BCC/B2 for x>~0.9)"),
    dict(name="NbMoTaW",        comp=dict(Nb=1, Mo=1, Ta=1, W=1),           observed="BCC",    target=["BCC"],
         ref="Senkov et al. 2010, Intermetallics"),
    dict(name="NbMoTaVW",       comp=dict(Nb=1, Mo=1, Ta=1, V=1, W=1),      observed="BCC",    target=["BCC"],
         ref="Senkov et al. 2010, Intermetallics"),
    dict(name="HfNbTaTiZr",     comp=dict(Hf=1, Nb=1, Ta=1, Ti=1, Zr=1),    observed="BCC",    target=["BCC"],
         ref="Senkov et al. 2011, J. Alloys Compd."),
    dict(name="HfNbTiZr",       comp=dict(Hf=1, Nb=1, Ti=1, Zr=1),          observed="BCC",    target=["BCC"],
         ref="reported single-phase BCC (as-cast)"),
    dict(name="DyGdHoTbY",      comp=dict(Dy=1, Gd=1, Ho=1, Tb=1, Y=1),     observed="HCP",    target=["HCP"],
         ref="Feuerbacher et al. 2015, Mater. Lett."),
]


def normalized(comp):
    s = float(sum(comp.values()))
    return {k: v / s for k, v in comp.items()}
