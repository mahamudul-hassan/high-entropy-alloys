## A. Known composition, T scanned over the search bound 0.55-0.95 Tm (variant M1@0.5@-2000@7.4)

| Alloy | Observed | Model equilibrium at 0.55 / 0.65 / 0.75 / 0.85 / 0.95 Tm | Framework = model (T points) | Model = experiment at (T/Tm) | Strict ESS | VEC rule |
|---|---|---|---|---|---|---|
| CoCrFeMnNi | FCC | FCC / FCC / FCC / FCC / FCC | 9/9 | 0.55–0.95 | ✔ | FCC (VEC 8.00) |
| CoCrFeNi | FCC | FCC / FCC / FCC / FCC / FCC | 9/9 | 0.55–0.95 | ✔ | FCC (VEC 8.25) |
| CoCrNi | FCC | FCC / FCC / FCC / FCC / FCC | 9/9 | 0.55–0.95 | ✔ | FCC (VEC 8.33) |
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
| CoCrFeMnNi | 3/3 | 3/3 | 0.0 | 0.3 | 101 | 67 | 12.2 |
| CoCrFeNi | 2/3 | 2/3 | 0.0 | 0.3 | 338 | 64 | 20.3 |
| CoCrNi | 3/3 | 3/3 | 0.0 | 0.3 | 346 | 319 | 15.2 |
| Al0.3CoCrFeNi | 3/3 | 3/3 | 13.3 | 14.3 | 272 | 245 | 7.5 |
| AlCoCrFeNi | 3/3 | 3/3 | 13.3 | 18.0 | 449 | 559 | 14.1 |
| NbMoTaW | 3/3 | 3/3 | 0.0 | 0.0 | 60 | 48 | 3.9 |
| NbMoTaVW | 3/3 | 3/3 | 0.0 | 0.0 | 48 | 50 | 15.0 |
| HfNbTaTiZr | 3/3 | 3/3 | 0.0 | 0.0 | 54 | 36 | 7.4 |
| HfNbTiZr | 3/3 | 3/3 | 0.0 | 0.0 | 57 | 42 | 20.0 |
| DyGdHoTbY | 3/3 | 3/3 | 0.0 | 0.0 | 60 | 40 | 8.7 |

Total: SAC 29/30, TPE 29/30

### Validated compositions found (one per successful run)

- Al0.3CoCrFeNi [SAC run 0]: Al7 Co34 Cr11 Fe13 Ni35  T=1472 K  → FCC, margin +0.218 RT, replicator 20/20
- Al0.3CoCrFeNi [SAC run 1]: Al5 Co29 Cr10 Fe28 Ni29  T=1275 K  → FCC, margin +0.182 RT, replicator 20/20
- Al0.3CoCrFeNi [SAC run 2]: Al5 Co27 Cr8 Fe26 Ni33  T=1400 K  → FCC, margin +0.343 RT, replicator 20/20
- Al0.3CoCrFeNi [TPE run 0]: Al5 Co18 Cr14 Fe33 Ni30  T=1551 K  → FCC, margin +0.246 RT, replicator 20/20
- Al0.3CoCrFeNi [TPE run 1]: Al5 Co28 Cr23 Fe16 Ni28  T=1542 K  → FCC, margin +0.160 RT, replicator 20/20
- Al0.3CoCrFeNi [TPE run 2]: Al5 Co32 Cr11 Fe20 Ni32  T=1472 K  → FCC, margin +0.265 RT, replicator 20/20
- AlCoCrFeNi [SAC run 0]: Al34 Co10 Cr28 Fe21 Ni7  T=1570 K  → B2, margin +0.471 RT, replicator 20/20
- AlCoCrFeNi [SAC run 1]: Al35 Co10 Cr35 Fe12 Ni8  T=942 K  → B2, margin +0.471 RT, replicator 20/20
- AlCoCrFeNi [SAC run 2]: Al33 Co20 Cr33 Fe8 Ni6  T=1515 K  → B2, margin +0.390 RT, replicator 20/20
- AlCoCrFeNi [TPE run 0]: Al32 Co5 Cr30 Fe26 Ni6  T=1179 K  → B2, margin +0.577 RT, replicator 20/20
- AlCoCrFeNi [TPE run 1]: Al35 Co9 Cr31 Fe15 Ni10  T=1178 K  → B2, margin +0.470 RT, replicator 20/20
- AlCoCrFeNi [TPE run 2]: Al35 Co13 Cr28 Fe16 Ni8  T=1417 K  → B2, margin +0.493 RT, replicator 20/20
- CoCrFeMnNi [SAC run 0]: Co28 Cr5 Fe14 Mn26 Ni27  T=1193 K  → FCC, margin +0.285 RT, replicator 20/20
- CoCrFeMnNi [SAC run 1]: Co30 Cr8 Fe9 Mn24 Ni30  T=1493 K  → FCC, margin +0.276 RT, replicator 20/20
- CoCrFeMnNi [SAC run 2]: Co26 Cr5 Fe5 Mn32 Ni32  T=1192 K  → FCC, margin +0.278 RT, replicator 20/20
- CoCrFeMnNi [TPE run 0]: Co29 Cr5 Fe11 Mn23 Ni33  T=1701 K  → FCC, margin +0.277 RT, replicator 20/20
- CoCrFeMnNi [TPE run 1]: Co24 Cr10 Fe14 Mn16 Ni35  T=1007 K  → FCC, margin +0.354 RT, replicator 20/20
- CoCrFeMnNi [TPE run 2]: Co26 Cr9 Fe10 Mn20 Ni35  T=1058 K  → FCC, margin +0.338 RT, replicator 20/20
- CoCrFeNi [SAC run 1]: Co15 Cr19 Fe20 Ni46  T=1220 K  → FCC, margin +0.323 RT, replicator 20/20
- CoCrFeNi [SAC run 2]: Co5 Cr16 Fe45 Ni34  T=1123 K  → FCC, margin +0.300 RT, replicator 20/20
- CoCrFeNi [TPE run 1]: Co5 Cr23 Fe27 Ni46  T=1600 K  → FCC, margin +0.300 RT, replicator 20/20
- CoCrFeNi [TPE run 2]: Co17 Cr20 Fe13 Ni50  T=1256 K  → FCC, margin +0.307 RT, replicator 20/20
- CoCrNi [SAC run 0]: Co21 Cr29 Ni50  T=1047 K  → FCC, margin +0.279 RT, replicator 20/20
- CoCrNi [SAC run 1]: Co26 Cr26 Ni49  T=1042 K  → FCC, margin +0.287 RT, replicator 20/20
- CoCrNi [SAC run 2]: Co27 Cr23 Ni50  T=1054 K  → FCC, margin +0.303 RT, replicator 20/20
- CoCrNi [TPE run 0]: Co23 Cr27 Ni50  T=1115 K  → FCC, margin +0.272 RT, replicator 20/20
- CoCrNi [TPE run 1]: Co19 Cr31 Ni50  T=1136 K  → FCC, margin +0.261 RT, replicator 20/20
- CoCrNi [TPE run 2]: Co23 Cr27 Ni50  T=1092 K  → FCC, margin +0.275 RT, replicator 20/20
- DyGdHoTbY [SAC run 0]: Dy8 Gd35 Ho11 Tb11 Y35  T=946 K  → HCP, margin +0.237 RT, replicator 20/20
- DyGdHoTbY [SAC run 1]: Dy11 Gd10 Ho35 Tb10 Y35  T=932 K  → HCP, margin +0.261 RT, replicator 20/20
- DyGdHoTbY [SAC run 2]: Dy13 Gd17 Ho29 Tb13 Y28  T=940 K  → HCP, margin +0.239 RT, replicator 20/20
- DyGdHoTbY [TPE run 0]: Dy19 Gd10 Ho24 Tb15 Y31  T=952 K  → HCP, margin +0.233 RT, replicator 20/20
- DyGdHoTbY [TPE run 1]: Dy15 Gd11 Ho26 Tb21 Y27  T=936 K  → HCP, margin +0.240 RT, replicator 20/20
- DyGdHoTbY [TPE run 2]: Dy16 Gd18 Ho15 Tb16 Y35  T=931 K  → HCP, margin +0.248 RT, replicator 20/20
- HfNbTaTiZr [SAC run 0]: Hf22 Nb18 Ta17 Ti27 Zr16  T=1824 K  → BCC, margin +0.260 RT, replicator 20/20
- HfNbTaTiZr [SAC run 1]: Hf5 Nb5 Ta30 Ti31 Zr29  T=1398 K  → BCC, margin +0.280 RT, replicator 20/20
- HfNbTaTiZr [SAC run 2]: Hf9 Nb16 Ta35 Ti28 Zr12  T=1891 K  → BCC, margin +0.389 RT, replicator 20/20
- HfNbTaTiZr [TPE run 0]: Hf10 Nb18 Ta34 Ti32 Zr6  T=1461 K  → BCC, margin +0.393 RT, replicator 20/20
- HfNbTaTiZr [TPE run 1]: Hf8 Nb20 Ta31 Ti33 Zr8  T=1601 K  → BCC, margin +0.406 RT, replicator 20/20
- HfNbTaTiZr [TPE run 2]: Hf5 Nb27 Ta31 Ti32 Zr5  T=1409 K  → BCC, margin +0.468 RT, replicator 20/20
- HfNbTiZr [SAC run 0]: Hf13 Nb41 Ti41 Zr5  T=2017 K  → BCC, margin +0.188 RT, replicator 20/20
- HfNbTiZr [SAC run 1]: Hf6 Nb24 Ti45 Zr25  T=1900 K  → BCC, margin +0.176 RT, replicator 20/20
- HfNbTiZr [SAC run 2]: Hf10 Nb34 Ti46 Zr10  T=1490 K  → BCC, margin +0.249 RT, replicator 20/20
- HfNbTiZr [TPE run 0]: Hf13 Nb22 Ti19 Zr46  T=1932 K  → BCC, margin +0.187 RT, replicator 20/20
- HfNbTiZr [TPE run 1]: Hf5 Nb42 Ti48 Zr5  T=1558 K  → BCC, margin +0.329 RT, replicator 20/20
- HfNbTiZr [TPE run 2]: Hf5 Nb41 Ti44 Zr10  T=1307 K  → BCC, margin +0.277 RT, replicator 20/20
- NbMoTaVW [SAC run 0]: Nb24 Mo19 Ta30 V5 W22  T=1692 K  → BCC, margin +1.197 RT, replicator 20/20
- NbMoTaVW [SAC run 1]: Nb31 Mo29 Ta5 V8 W27  T=1689 K  → BCC, margin +1.149 RT, replicator 20/20
- NbMoTaVW [SAC run 2]: Nb24 Mo26 Ta22 V5 W22  T=2123 K  → BCC, margin +0.727 RT, replicator 20/20
- NbMoTaVW [TPE run 0]: Nb30 Mo32 Ta5 V5 W28  T=1846 K  → BCC, margin +1.045 RT, replicator 20/20
- NbMoTaVW [TPE run 1]: Nb19 Mo30 Ta30 V5 W16  T=1867 K  → BCC, margin +0.995 RT, replicator 20/20
- NbMoTaVW [TPE run 2]: Nb29 Mo19 Ta19 V5 W29  T=2225 K  → BCC, margin +0.650 RT, replicator 20/20
- NbMoTaW [SAC run 0]: Nb36 Mo26 Ta15 W23  T=2390 K  → BCC, margin +0.503 RT, replicator 20/20
- NbMoTaW [SAC run 1]: Nb34 Mo33 Ta5 W28  T=2229 K  → BCC, margin +0.657 RT, replicator 20/20
- NbMoTaW [SAC run 2]: Nb28 Mo21 Ta23 W28  T=2257 K  → BCC, margin +0.667 RT, replicator 20/20
- NbMoTaW [TPE run 0]: Nb43 Mo32 Ta5 W20  T=1977 K  → BCC, margin +0.883 RT, replicator 20/20
- NbMoTaW [TPE run 1]: Nb41 Mo29 Ta6 W25  T=2054 K  → BCC, margin +0.828 RT, replicator 20/20
- NbMoTaW [TPE run 2]: Nb47 Mo26 Ta5 W22  T=2420 K  → BCC, margin +0.436 RT, replicator 20/20
