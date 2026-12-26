## A. Known composition, T scanned over the search bound 0.55-0.95 Tm (variant M1)

| Alloy | Observed | Model equilibrium at 0.55 / 0.65 / 0.75 / 0.85 / 0.95 Tm | Framework = model (T points) | Model = experiment at (T/Tm) | Strict ESS | VEC rule |
|---|---|---|---|---|---|---|
| CoCrFeMnNi | FCC | FCC / FCC / FCC / FCC / FCC | 9/9 | 0.55–0.95 | ✔ | FCC (VEC 8.00) |
| CoCrFeNi | FCC | FCC / FCC / FCC / FCC / FCC | 9/9 | 0.55–0.95 | ✔ | FCC (VEC 8.25) |
| CoCrNi | FCC | HCP / FCC+HCP / FCC+HCP / FCC / FCC | 9/9 | 0.85–0.95 | ✔ | FCC (VEC 8.33) |
| Al0.3CoCrFeNi | FCC | FCC+B2 / FCC+B2 / FCC+B2 / FCC+B2 / FCC+B2 | 9/9 | none | ✘ | FCC+BCC (VEC 7.88) |
| AlCoCrFeNi | BCC+B2 | FCC+B2 / FCC+B2 / FCC+B2 / FCC+B2 / FCC+B2 | 9/9 | none | ✘ | FCC+BCC (VEC 7.20) |
| NbMoTaW | BCC | BCC / BCC / BCC / BCC / BCC | 9/9 | 0.55–0.95 | ✔ | BCC (VEC 5.50) |
| NbMoTaVW | BCC | BCC / BCC / BCC / BCC / BCC | 9/9 | 0.55–0.95 | ✔ | BCC (VEC 5.40) |
| HfNbTaTiZr | BCC | BCC / BCC / BCC / BCC / BCC | 9/9 | 0.55–0.95 | ✔ | BCC (VEC 4.40) |
| HfNbTiZr | BCC | BCC / BCC / BCC / BCC / BCC | 9/9 | 0.55–0.95 | ✔ | BCC (VEC 4.25) |
| DyGdHoTbY | HCP | HCP / HCP / HCP / HCP / HCP | 9/9 | 0.55–0.95 | ✔ | BCC (VEC 3.00) |

**Framework vs model** (certified Nash and MINLP G <= every replicator equilibrium): **90/90** (alloy, T) points.  
**Model vs experiment** (observed phase reproduced at some T in the bound): **8/10**; strict ESS (also all 20 replicator starts): 8/10; empirical VEC rule: 7/9

## B. Generation by search (validated runs / runs)

| Alloy | SAC success | TPE success | SAC evals to 1st hit | TPE evals to 1st hit | SAC s/run | TPE s/run | closest found comp. to known (at.%) |
|---|---|---|---|---|---|---|---|
| CoCrFeMnNi | 1/3 | 3/3 | 0.0 | 0.3 | 86 | 56 | 13.3 |
| CoCrFeNi | 3/3 | 3/3 | 0.0 | 0.3 | 78 | 53 | 19.4 |
| CoCrNi | 3/3 | 3/3 | 0.0 | 3.3 | 76 | 55 | 24.6 |
| Al0.3CoCrFeNi | 0/3 | 0/3 | 22.5 | 13.0 | 243 | 249 | – |
| AlCoCrFeNi | 3/3 | 1/3 | 14.3 | 18.0 | 260 | 284 | 14.2 |
| NbMoTaW | 3/3 | 3/3 | 0.0 | 0.0 | 34 | 30 | 4.1 |
| NbMoTaVW | 3/3 | 3/3 | 0.0 | 0.0 | 36 | 31 | 14.0 |
| HfNbTaTiZr | 3/3 | 3/3 | 0.0 | 0.0 | 41 | 38 | 7.4 |
| HfNbTiZr | 3/3 | 3/3 | 0.0 | 0.0 | 62 | 42 | 14.9 |
| DyGdHoTbY | 3/3 | 3/3 | 0.0 | 0.0 | 57 | 36 | 9.2 |

Total: SAC 25/30, TPE 25/30

### Validated compositions found (one per successful run)

- AlCoCrFeNi [SAC run 0]: Al35 Co8 Cr30 Fe22 Ni5  T=1586 K  → B2, margin +0.444 RT, replicator 20/20
- AlCoCrFeNi [SAC run 1]: Al35 Co14 Cr35 Fe9 Ni7  T=1525 K  → B2, margin +0.188 RT, replicator 20/20
- AlCoCrFeNi [SAC run 2]: Al34 Co13 Cr35 Fe10 Ni8  T=1568 K  → B2, margin +0.164 RT, replicator 20/20
- AlCoCrFeNi [TPE run 2]: Al33 Co12 Cr29 Fe20 Ni6  T=1538 K  → B2, margin +0.327 RT, replicator 20/20
- CoCrFeMnNi [SAC run 0]: Co18 Cr9 Fe35 Mn14 Ni24  T=1707 K  → FCC, margin +0.161 RT, replicator 20/20
- CoCrFeMnNi [TPE run 0]: Co11 Cr5 Fe31 Mn30 Ni23  T=1552 K  → FCC, margin +0.158 RT, replicator 20/20
- CoCrFeMnNi [TPE run 1]: Co8 Cr7 Fe30 Mn20 Ni35  T=1644 K  → FCC, margin +0.174 RT, replicator 20/20
- CoCrFeMnNi [TPE run 2]: Co17 Cr7 Fe23 Mn25 Ni28  T=1603 K  → FCC, margin +0.140 RT, replicator 20/20
- CoCrFeNi [SAC run 0]: Co26 Cr5 Fe34 Ni35  T=1774 K  → FCC, margin +0.189 RT, replicator 20/20
- CoCrFeNi [SAC run 1]: Co5 Cr5 Fe45 Ni45  T=1600 K  → FCC, margin +0.240 RT, replicator 20/20
- CoCrFeNi [SAC run 2]: Co7 Cr5 Fe44 Ni44  T=1593 K  → FCC, margin +0.235 RT, replicator 20/20
- CoCrFeNi [TPE run 0]: Co5 Cr6 Fe46 Ni44  T=1570 K  → FCC, margin +0.237 RT, replicator 20/20
- CoCrFeNi [TPE run 1]: Co10 Cr5 Fe41 Ni45  T=1636 K  → FCC, margin +0.227 RT, replicator 20/20
- CoCrFeNi [TPE run 2]: Co6 Cr6 Fe44 Ni43  T=1743 K  → FCC, margin +0.236 RT, replicator 20/20
- CoCrNi [SAC run 0]: Co47 Cr5 Ni48  T=1060 K  → FCC, margin +0.114 RT, replicator 20/20
- CoCrNi [SAC run 1]: Co47 Cr5 Ni48  T=1576 K  → FCC, margin +0.112 RT, replicator 20/20
- CoCrNi [SAC run 2]: Co43 Cr9 Ni48  T=1630 K  → FCC, margin +0.101 RT, replicator 20/20
- CoCrNi [TPE run 0]: Co44 Cr7 Ni49  T=1586 K  → FCC, margin +0.106 RT, replicator 20/20
- CoCrNi [TPE run 1]: Co45 Cr7 Ni49  T=1335 K  → FCC, margin +0.109 RT, replicator 20/20
- CoCrNi [TPE run 2]: Co47 Cr5 Ni48  T=1120 K  → FCC, margin +0.114 RT, replicator 20/20
- DyGdHoTbY [SAC run 0]: Dy8 Gd35 Ho11 Tb11 Y35  T=946 K  → HCP, margin +0.237 RT, replicator 20/20
- DyGdHoTbY [SAC run 1]: Dy11 Gd10 Ho35 Tb10 Y35  T=932 K  → HCP, margin +0.261 RT, replicator 20/20
- DyGdHoTbY [SAC run 2]: Dy9 Gd23 Ho22 Tb11 Y35  T=953 K  → HCP, margin +0.240 RT, replicator 20/20
- DyGdHoTbY [TPE run 0]: Dy19 Gd10 Ho24 Tb15 Y31  T=952 K  → HCP, margin +0.233 RT, replicator 20/20
- DyGdHoTbY [TPE run 1]: Dy15 Gd11 Ho26 Tb21 Y27  T=936 K  → HCP, margin +0.240 RT, replicator 20/20
- DyGdHoTbY [TPE run 2]: Dy16 Gd18 Ho15 Tb16 Y35  T=931 K  → HCP, margin +0.248 RT, replicator 20/20
- HfNbTaTiZr [SAC run 0]: Hf22 Nb18 Ta17 Ti27 Zr16  T=1824 K  → BCC, margin +0.260 RT, replicator 20/20
- HfNbTaTiZr [SAC run 1]: Hf5 Nb5 Ta30 Ti31 Zr29  T=1398 K  → BCC, margin +0.280 RT, replicator 20/20
- HfNbTaTiZr [SAC run 2]: Hf9 Nb16 Ta35 Ti28 Zr12  T=1891 K  → BCC, margin +0.389 RT, replicator 20/20
- HfNbTaTiZr [TPE run 0]: Hf10 Nb18 Ta34 Ti32 Zr6  T=1461 K  → BCC, margin +0.393 RT, replicator 20/20
- HfNbTaTiZr [TPE run 1]: Hf8 Nb20 Ta31 Ti33 Zr8  T=1601 K  → BCC, margin +0.406 RT, replicator 20/20
- HfNbTaTiZr [TPE run 2]: Hf5 Nb27 Ta31 Ti32 Zr5  T=1409 K  → BCC, margin +0.468 RT, replicator 20/20
- HfNbTiZr [SAC run 0]: Hf10 Nb39 Ti39 Zr12  T=1419 K  → BCC, margin +0.255 RT, replicator 20/20
- HfNbTiZr [SAC run 1]: Hf6 Nb24 Ti45 Zr25  T=1900 K  → BCC, margin +0.176 RT, replicator 20/20
- HfNbTiZr [SAC run 2]: Hf18 Nb42 Ti35 Zr5  T=1892 K  → BCC, margin +0.292 RT, replicator 20/20
- HfNbTiZr [TPE run 0]: Hf13 Nb22 Ti19 Zr46  T=1932 K  → BCC, margin +0.187 RT, replicator 20/20
- HfNbTiZr [TPE run 1]: Hf5 Nb42 Ti48 Zr5  T=1558 K  → BCC, margin +0.329 RT, replicator 20/20
- HfNbTiZr [TPE run 2]: Hf5 Nb41 Ti44 Zr10  T=1307 K  → BCC, margin +0.277 RT, replicator 20/20
- NbMoTaVW [SAC run 0]: Nb20 Mo34 Ta17 V5 W24  T=2637 K  → BCC, margin +0.392 RT, replicator 20/20
- NbMoTaVW [SAC run 1]: Nb34 Mo30 Ta14 V6 W16  T=1665 K  → BCC, margin +1.284 RT, replicator 20/20
- NbMoTaVW [SAC run 2]: Nb26 Mo32 Ta17 V5 W20  T=2659 K  → BCC, margin +0.371 RT, replicator 20/20
- NbMoTaVW [TPE run 0]: Nb32 Mo29 Ta17 V5 W17  T=2490 K  → BCC, margin +0.441 RT, replicator 20/20
- NbMoTaVW [TPE run 1]: Nb25 Mo25 Ta21 V5 W23  T=1656 K  → BCC, margin +1.394 RT, replicator 20/20
- NbMoTaVW [TPE run 2]: Nb34 Mo23 Ta7 V6 W29  T=2048 K  → BCC, margin +0.942 RT, replicator 20/20
- NbMoTaW [SAC run 0]: Nb34 Mo34 Ta5 W27  T=2067 K  → BCC, margin +0.910 RT, replicator 20/20
- NbMoTaW [SAC run 1]: Nb40 Mo23 Ta5 W32  T=1776 K  → BCC, margin +1.328 RT, replicator 20/20
- NbMoTaW [SAC run 2]: Nb23 Mo27 Ta29 W21  T=2646 K  → BCC, margin +0.417 RT, replicator 20/20
- NbMoTaW [TPE run 0]: Nb43 Mo32 Ta5 W20  T=1977 K  → BCC, margin +0.994 RT, replicator 20/20
- NbMoTaW [TPE run 1]: Nb41 Mo29 Ta6 W25  T=2054 K  → BCC, margin +0.932 RT, replicator 20/20
- NbMoTaW [TPE run 2]: Nb47 Mo26 Ta5 W22  T=2420 K  → BCC, margin +0.509 RT, replicator 20/20
