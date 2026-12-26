## Discovery mode: 5-element refractory HEAs, single-phase BCC at 0.6 and 0.9 Tm, low density

Pool: Ti, V, Cr, Zr, Nb, Mo, Hf, Ta, W; variant M1@0.5@-2000@7.4; lightweight term w=0.5, rho_ref=9.0 g/cm3

### SAC vs TPE (same budget)

| Method | runs | best reward (mean +/- sd) | best-so-far @20 / 40 / 60 / 80 evals | validated top-3 candidates | s/run |
|---|---|---|---|---|---|
| SAC | 1 | 2.663 +/- 0.000 |  | 3/3 | 46 |
| TPE | 1 | 2.537 +/- 0.000 |  | 3/3 | 38 |

### Validated candidates (distinct element sets: 6)

| Alloy (at.%) | rho (g/cm3) | Tm_mix (K) | VEC (rule) | delta % | Omega | margin 0.6/0.9 Tm (RT) | dataset | max Laves pair (dataset frac) | found by |
|---|---|---|---|---|---|---|---|---|---|
| Ti33 V20 Cr17 Zr12 Mo18 | 6.46 | 2225 | 4.90 (BCC) | 5.79 | 5.5 | +0.56/+0.22 | **new** | Cr-Zr 41% | TPE |
| Ti23 V24 Nb23 Mo20 Hf10 | 8.02 | 2434 | 4.88 (BCC) | 4.53 | 14.0 | +0.54/+0.18 | known: BCC | Nb-V 22% (low) | SAC |
| Ti20 Zr26 Nb18 Mo14 Ta22 | 9.08 | 2570 | 4.68 (BCC) | 4.75 | 59.6 | +0.50/+0.15 | known: BCC+BCC | Nb-Zr 13% (low) | TPE |
| Ti24 V9 Zr26 Mo12 Ta28 | 9.11 | 2502 | 4.62 (BCC) | 5.38 | 21.4 | +0.46/+0.13 | **new** | V-Zr 24% (low) | TPE |
| Ti19 V21 Nb21 Mo11 Ta28 | 9.94 | 2646 | 4.92 (BCC) | 2.86 | 20.3 | +0.73/+0.15 | known: BCC | Nb-V 22% (low) | SAC |
| V33 Zr8 Nb9 Mo24 Ta25 | 10.28 | 2683 | 5.16 (BCC) | 4.79 | 11.9 | +0.82/+0.17 | **new** | V-Zr 24% (low) | SAC |

Rediscovered element sets present in the dataset: 3; of these, reported BCC-only: 3
New element sets: 3; new with max pair Laves fraction < 25%: 2
  - Ti24 V9 Zr26 Mo12 Ta28: rho 9.11 g/cm3, Tm 2502 K, max Laves pair V-Zr 24%
  - V33 Zr8 Nb9 Mo24 Ta25: rho 10.28 g/cm3, Tm 2683 K, max Laves pair V-Zr 24%
