## Discovery mode: 5-element refractory HEAs, single-phase BCC at 0.6 and 0.9 Tm, low density

Pool: Ti, V, Cr, Zr, Nb, Mo, Hf, Ta, W; variant M1@0.5@-2000@7.4; lightweight term w=0.5, rho_ref=9.0 g/cm3

### SAC vs TPE (same budget)

| Method | runs | best reward (mean +/- sd) | best-so-far @20 / 40 / 60 / 80 evals | validated top-3 candidates | s/run |
|---|---|---|---|---|---|
| SAC | 8 | 2.717 +/- 0.031 | 2.599 / 2.687 / 2.713 / 2.717 | 24/24 | 272 |
| TPE | 8 | 2.734 +/- 0.041 | 2.619 / 2.700 / 2.724 / 2.734 | 24/24 | 231 |

### Validated candidates (distinct element sets: 13)

| Alloy (at.%) | rho (g/cm3) | Tm_mix (K) | VEC (rule) | delta % | Omega | margin 0.6/0.9 Tm (RT) | dataset | max Laves pair (dataset frac) | found by |
|---|---|---|---|---|---|---|---|---|---|
| Ti34 V19 Zr17 Nb22 Mo9 | 6.52 | 2279 | 4.58 (BCC) | 5.16 | 23.2 | +0.40/+0.14 | known: BCC; BCC+Laves | V-Zr 24% (low) | SAC+TPE |
| Ti32 V34 Zr7 Nb21 Hf5 | 6.64 | 2239 | 4.56 (BCC) | 5.12 | 35.9 | +0.37/+0.13 | known: BCC; BCC+Laves | V-Zr 24% (low) | SAC+TPE |
| Ti33 Zr33 Nb23 Mo5 Ta6 | 7.02 | 2312 | 4.39 (BCC) | 5.05 | 24.2 | +0.29/+0.13 | known: BCC+BCC | Nb-Zr 13% (low) | TPE |
| Ti31 V24 Zr10 Nb29 Ta6 | 7.02 | 2329 | 4.58 (BCC) | 4.58 | 859.2 | +0.44/+0.12 | known: BCC+BCC | V-Zr 24% (low) | SAC+TPE |
| Ti28 V27 Zr18 Mo21 Ta5 | 7.11 | 2314 | 4.75 (BCC) | 5.75 | 8.5 | +0.50/+0.17 | **new** | V-Zr 24% (low) | SAC+TPE |
| Ti29 V32 Nb27 Mo7 Hf5 | 7.12 | 2331 | 4.72 (BCC) | 4.07 | 23.3 | +0.47/+0.14 | known: BCC | Nb-V 22% (low) | SAC+TPE |
| Ti27 V32 Nb27 Mo9 Ta5 | 7.32 | 2391 | 4.82 (BCC) | 2.88 | 18.7 | +0.59/+0.14 | known: BCC | Nb-V 22% (low) | SAC |
| Ti32 V21 Zr11 Mo30 Hf6 | 7.33 | 2333 | 4.81 (BCC) | 5.38 | 7.8 | +0.51/+0.21 | **new** | V-Zr 24% (low) | SAC+TPE |
| Ti31 Zr20 Nb31 Mo9 Hf9 | 7.52 | 2367 | 4.49 (BCC) | 4.96 | 53.1 | +0.30/+0.15 | known: BCC; BCC+Sec. | Nb-Zr 13% (low) | SAC+TPE |
| V18 Zr31 Nb32 Mo12 Hf6 | 7.97 | 2453 | 4.74 (BCC) | 6.44 | 24.5 | +0.46/+0.15 | **new** | V-Zr 24% (low) | TPE |
| Ti30 V24 Nb19 Hf22 Ta5 | 8.58 | 2342 | 4.48 (BCC) | 5.74 | 522.2 | +0.25/+0.13 | **new** | Nb-V 22% (low) | SAC |
| V33 Zr9 Nb26 Mo26 Ta6 | 8.62 | 2582 | 5.17 (BCC) | 4.75 | 10.5 | +0.84/+0.18 | **new** | V-Zr 24% (low) | SAC |
| Ti26 V27 Mo23 Hf7 Ta16 | 9.09 | 2486 | 4.90 (BCC) | 4.31 | 12.1 | +0.58/+0.17 | **new** | Ti-V 21% (low) | SAC |

Rediscovered element sets present in the dataset: 7; of these, reported BCC-only: 4
New element sets: 6; new with max pair Laves fraction < 25%: 6
  - Ti28 V27 Zr18 Mo21 Ta5: rho 7.11 g/cm3, Tm 2314 K, max Laves pair V-Zr 24%
  - Ti32 V21 Zr11 Mo30 Hf6: rho 7.33 g/cm3, Tm 2333 K, max Laves pair V-Zr 24%
  - V18 Zr31 Nb32 Mo12 Hf6: rho 7.97 g/cm3, Tm 2453 K, max Laves pair V-Zr 24%
  - Ti30 V24 Nb19 Hf22 Ta5: rho 8.58 g/cm3, Tm 2342 K, max Laves pair Nb-V 22%
  - V33 Zr9 Nb26 Mo26 Ta6: rho 8.62 g/cm3, Tm 2582 K, max Laves pair V-Zr 24%
  - Ti26 V27 Mo23 Hf7 Ta16: rho 9.09 g/cm3, Tm 2486 K, max Laves pair Ti-V 21%
