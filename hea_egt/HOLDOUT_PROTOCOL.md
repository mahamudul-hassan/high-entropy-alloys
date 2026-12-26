# External hold-out evaluation: pre-registered protocol

Written 2026-12-25, BEFORE the model was run on any hold-out row. The data file
`external_data/new_holdout_all.csv` (built by `build_holdout.py`, tiers fixed beforehand) is frozen
from this point. Any later change to the data or the model must be reported as a deviation.

## Data
- Rows in tier A or B only. Tiers EXCLUDE and OUT are not scored.
- Observed label → family:
  - FCC+FCC → FCC.
  - BCC+HCP → HCP.
  - B2 and L12 are already folded into BCC and FCC.
- Rows whose elements lack model data are skipped and counted.

## Model (fixed)
- `M1@0.5@-2000@7.4` (θ* from the training split).
- Phase family from phases with molar fraction ≥ 0.05 (XRD detection rule, adopted in M3_PROTOCOL §13).
- Evaluated at each row's anneal temperature T_K, not at 0.85 Tm.
- Same MINLP solver, time limit and certificate as in calibration.

## Primary endpoint
- Accuracy on tier A+B rows whose composition is NOT in the MPEA dataset ("new" rows), with a Wilson 95 % CI.

## Secondary endpoints (descriptive)
1. Tier A new rows only.
2. All tier A+B rows, including compositions already in MPEA.
3. Per composition: majority correctness over its conditions.
4. The same rows evaluated at 0.85 Tm, to show the effect of using the anneal temperature.
5. Certified fraction.

## Baselines on the same rows
- **VEC rule** (feasibility.vec_rule): temperature independent.
- **Random forest** (300 trees, min_samples_leaf 3, seed 0) on the classic descriptors VEC, δ, ΔH_mix, ΔS_mix, Ω, Tm:
  - Trained on ALL in-scope MPEA benchmark alloys (build_cases); none of the hold-out new compositions are in MPEA by construction.
  - The forest is temperature independent.
- Paired comparison of model vs each baseline: exact McNemar test on the primary rows.

## Reporting
- All numbers are reported whatever they are.
- The test split of the MPEA benchmark is NOT touched.

## Outcome (run once, 2026-12-25; eval_holdout.py → results/holdout_eval.json)

**Primary endpoint:** tier A+B, new compositions, n = 92 rows from 61 compositions.

| Method | Accuracy | 95 % CI |
|---|---|---|
| Model at anneal T | 0.793 | [0.700, 0.864] |
| Model at 0.85 Tm | 0.804 | |
| VEC rule | 0.761 | |
| Random forest | 0.793 | |

- Certified: 0.946.
- McNemar, model vs VEC: 7 vs 4, p = 0.55. Model vs random forest: 9 vs 9, p = 1.0.

**Secondary endpoints**

| Subset | n | Model at anneal T | VEC rule | Random forest | Note |
|---|---|---|---|---|---|
| Tier A new | 31 | 0.710 | 0.742 | 0.581 | |
| All A+B rows | 124 | 0.823 | 0.815 | 0.806 | |
| Refractory-type new | 47 | 0.979 | 0.979 | 0.979 | all methods equal |
| 3d-type new | 45 | 0.600 | 0.533 | 0.600 | |

- Per composition (majority over conditions), new compositions: 0.852 (n = 61).
- Using the anneal temperature instead of 0.85 Tm did not improve accuracy.
