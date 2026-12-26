## Discovery mode: 5-element refractory HEAs, single-phase BCC at 0.6 and 0.9 Tm, low density

Pool: Ti, V, Cr, Zr, Nb, Mo, Hf, Ta, W; variant M1@0.5@-2000@7.4; lightweight term w=0.5, rho_ref=9.0 g/cm3

### SAC vs TPE (same budget)

| Method | runs | best reward (mean +/- sd) | best-so-far @20 / 40 / 60 / 80 evals | validated top-3 candidates | s/run |
|---|---|---|---|---|---|
| SAC | 8 | 2.755 +/- 0.013 | 2.659 / 2.720 / 2.748 / 2.755 | 21/24 | 255 |
| TPE | 8 | 2.758 +/- 0.011 | 2.715 / 2.746 / 2.753 / 2.758 | 21/24 | 217 |

### Validated candidates (distinct element sets: 14)

| Alloy (at.%) | rho (g/cm3) | Tm_mix (K) | VEC (rule) | delta % | Omega | margin 0.6/0.9 Tm (RT) | dataset | max Laves pair (dataset frac) | found by |
|---|---|---|---|---|---|---|---|---|---|
| Ti35 V34 Cr19 Zr6 Mo6 | 5.93 | 2140 | 4.84 (BCC) | 5.04 | 5.4 | +0.51/+0.19 | **new** | Cr-Zr 41% | SAC+TPE |
| Ti34 V27 Cr11 Zr7 Nb21 | 6.21 | 2214 | 4.70 (BCC) | 4.92 | 9.8 | +0.46/+0.15 | known: BCC+Sec. | Cr-Nb 45% | SAC+TPE |
| Ti33 V33 Zr11 Nb17 Mo6 | 6.27 | 2233 | 4.61 (BCC) | 4.96 | 16.6 | +0.42/+0.14 | known: BCC; BCC+Laves | V-Zr 24% (low) | SAC+TPE |
| Ti25 V27 Cr30 Nb13 Mo5 | 6.47 | 2227 | 5.09 (BCC) | 3.85 | 5.9 | +0.69/+0.22 | **new** | Cr-Nb 45% | SAC+TPE |
| Ti32 V32 Cr26 Mo5 Ta5 | 6.57 | 2196 | 4.99 (BCC) | 3.77 | 5.6 | +0.60/+0.20 | **new** | Cr-Ta 54% | SAC |
| Ti29 V27 Cr27 Nb12 Hf5 | 6.67 | 2198 | 4.93 (BCC) | 5.09 | 5.8 | +0.54/+0.20 | **new** | Cr-Hf 100% | TPE |
| Ti28 V24 Zr22 Nb22 Hf5 | 6.77 | 2246 | 4.46 (BCC) | 6.05 | 138.7 | +0.30/+0.12 | known: BCC; BCC+Laves | V-Zr 24% (low) | SAC+TPE |
| Ti30 V29 Cr30 Mo6 W5 | 6.79 | 2231 | 5.12 (BCC) | 3.54 | 5.8 | +0.68/+0.22 | **new** | Cr-W 48% | SAC |
| Ti34 V33 Zr12 Mo16 Ta6 | 6.85 | 2268 | 4.70 (BCC) | 5.11 | 9.3 | +0.46/+0.16 | **new** | V-Zr 24% (low) | TPE |
| Ti30 V24 Cr28 Mo13 Hf5 | 6.89 | 2222 | 5.07 (BCC) | 4.94 | 5.7 | +0.63/+0.24 | **new** | Cr-Hf 100% | SAC |
| Ti34 V31 Cr5 Nb24 Ta6 | 6.90 | 2300 | 4.71 (BCC) | 3.28 | 17.1 | +0.51/+0.13 | **new** | Cr-Ta 54% | SAC |
| Ti32 Cr6 Zr17 Nb15 Mo30 | 7.19 | 2393 | 4.86 (BCC) | 5.10 | 6.9 | +0.57/+0.22 | **new** | Cr-Nb 45% | SAC |
| Ti31 V13 Zr20 Nb27 Ta8 | 7.24 | 2340 | 4.48 (BCC) | 5.10 | 32.7 | +0.37/+0.12 | known: BCC+BCC | V-Zr 24% (low) | SAC+TPE |
| Ti33 V24 Nb20 Mo13 W9 | 7.82 | 2456 | 4.90 (BCC) | 2.67 | 10.1 | +0.62/+0.17 | **new** | Ti-W 31% | TPE |

Rediscovered element sets present in the dataset: 4; of these, reported BCC-only: 1
New element sets: 10; new with max pair Laves fraction < 25%: 1
  - Ti34 V33 Zr12 Mo16 Ta6: rho 6.85 g/cm3, Tm 2268 K, max Laves pair V-Zr 24%
