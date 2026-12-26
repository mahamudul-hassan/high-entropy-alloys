# Calibration 4 — model M3 (phase-specific CALPHAD interactions). Pre-registered protocol

Written 2026-12-25, BEFORE any M3 result was computed.

## Motivation (training split only, known before this protocol)
- Most training errors are 3d/Al alloys predicted FCC + BCC/B2 where a single phase is observed.
- Diagnosis: M1 uses one liquid-derived Miedema W_ij (= 4 dH_mix) in every phase. The Bragg-Williams
  B2 ordering energy is therefore |W_bcc|/4, which is set by the same W.
- PPO and replicator checks showed the solver is not the cause (1/106 failures, flagged by the certificate).

## Model M3 (no new fitted parameter)
- W_ij^phase = L0_ij(T) of FCC_A1 / BCC_A2 / HCP_A3 / LIQUID from the MatCalc open databases
  (mc_ni v2.036 > mc_fe v2.062 > mc_al v2.037 priority) where assessed. Miedema 4 dH_mix elsewhere.
- Only L0 is used (no L1.., no ternary terms, no magnetic terms).
- B2 ordering: the fully ordered excess at x = 1/2 equals the CALPHAD value E_AB(T) (mc_fe BCC_B2 split
  model; Al-Co from mc_ni NIAL). This sets Wo = 4E - Wd. Pairs without B2 data keep Bragg-Williams Wo = Wd.
- Everything else (SGTE unaries, Miedema structural curve, VEC term, solver, certificate,
  T = 0.85 Tm, same cases, same split seed 2026) is unchanged.

## Variants evaluated (fixed list)
M3@0.5@-2000@7.4 (theta* of M1 unchanged), M3@0@-2000@7.4, M3@0.5@0@7.4, M3@0@0@7.4.
- lambda = 0 is included because the structural curve partly double-counts structure already present in the
  assessed L0.
- s = 0 is included because the VEC term was fitted to compensate the M1 bias.
- M1@0.5@-2000@7.4 is re-run with the refactored code as a regression check. It must reproduce the
  calibration-3 training rows exactly: accuracy 0.7083, certified 0.9583.

## Decision rule (TRAINING split only)
- Best M3 variant = highest training accuracy (tie: higher certified fraction).
- Adopt it if its accuracy is >= 3 percentage points above M1's AND its certified fraction is at most 5 points
  below M1's.
- Because 4 variants are compared, the selected accuracy is optimistically biased. This must be stated.
- Also reported, as descriptive only: accuracy on the 3d/Al and refractory subsets.

## Test data
- If M3 is adopted, the test split is evaluated ONCE (third use, reported as such).
- The confirmatory test is the new external annealed hold-out (external_data/new_holdout.csv), collected
  independently by the author.
- If M3 is not adopted, that negative result is reported.

## 8. Outcome of the pre-registered run (calibrate4, 2026-12-25)
- M1 accuracy 0.7083, certified 0.9464. Two M1 rows changed certification only (True -> False, same phase;
  both are slow 5-6 element alloys, 40-70 s, near the MINLP time limit), so certified is 0.9464, not 0.9583.
- Best M3 = M3@0@-2000@7.4: accuracy 0.4702, certified 0.9821. **M3 NOT adopted.** This is reported as a
  negative result.
- Subsets: on 3d/Al alloys (n = 94) M3@0@-2000 scored 0.617 against M1's 0.553. On refractory alloys (n = 38)
  it scored 0.211 against 0.974.
- Diagnosis: 44 of 168 alloys were predicted HCP, most of them refractory BCC alloys. The cause is the
  mc_ni L0(HCP_A3,Nb,Ti) = -100600 - 63.4T, which is -227 kJ/mol at 2000 K (mc_fe gives +13600 for the
  same parameter).
- Such parameters are only meaningful together with their database's own unaries and higher-order L terms.
  Using L0 alone on top of SGTE unaries is inconsistent for pairs outside the systems each database was
  assessed for.

## 9. Post-hoc amendment M3b (written AFTER seeing section 8; exploratory)
- M3b = M3, but CALPHAD L0 and B2 data are used only for pairs whose two elements both lie in
  {Al, Co, Cr, Cu, Fe, Mn, Ni, Ti, V}. These are the steel, superalloy and Al-alloy systems the MatCalc
  databases were assessed for. Every other pair uses Miedema as in M1.
- A screen at 1500 K found no 3d/Al pair whose L0 deviates from Miedema W by more than 80 kJ/mol, apart
  from Fe-Ti and Ni-Ti, which deviate moderately and plausibly.
- Variants (fixed): M3b@0.5@-2000@7.4 and M3b@0@-2000@7.4. Compared against the calibrate4 M1 rows.
- Same decision rule as section 7.
- Because this rule was chosen after seeing the training results, a training gain is NOT evidence. M3b can
  only be confirmed on data not used here, i.e. the external annealed hold-out. The test split is not used
  for M3b.

## 10. Outcome of M3b (calibrate5, 2026-12-25; exploratory)
- M3b@0.5@-2000: accuracy 0.7083 (identical to M1), certified 0.9881.
- M3b@0@-2000: accuracy 0.7321, certified 0.9821. This is +2.4 points, which misses the +3 rule, so M3b is not
  adopted.
- Paired comparison with M1: 18 alloys fixed and 14 broken. McNemar exact p = 0.60, not significant.
- Fixed: 14 Al-rich BCC/B2 alloys that M1 called FCC+BCC, and 3 low-Al FCC alloys. This is exactly the
  Al/B2 weakness diagnosed for M1.
- Broken: mostly Cr/Mo/Mn/Cu-containing FCC alloys, now predicted FCC+BCC, plus 5 predictions containing
  LIQ at 0.85 Tm. The likely cause is the same: L0-only data are inconsistent with the SGTE unaries, and the
  VEC term was fitted for M1.
- Subsets: 3d/Al 0.553 -> 0.617; refractory unchanged at 0.974; other 0.833 -> 0.778.

## 11. Direct CALPHAD baseline (calphad_baseline.py, 2026-12-25; descriptive)
- Full MatCalc equilibrium in pycalphad: all phases the database defines for the alloy's elements, the same
  0.85 Tm, 94 3d/Al training alloys, phases above 2 % kept.
- At 0.85 Tm, LIQUID exceeds 2 % in 62/94 alloys (mc_fe) and 52/94 (mc_ni). The rule-of-mixtures Tm overestimates
  the solidus of Al-containing alloys, so this temperature is partly above the CALPHAD solidus.
- Accuracy against the label: mc_fe 0.234, mc_ni 0.319 (liquid counted as wrong). With liquid ignored and the family
  taken from the solid phases: mc_fe 0.468, mc_ni 0.574. On the same alloys: M1 0.553, M3b 0.617.
- Conclusion: the open MatCalc databases, used as complete models, do not beat M1/M3b on these HEAs. They were not
  assessed for multi-principal-element compositions. A full-CALPHAD payoff built from them is therefore unlikely
  to raise 3d/Al accuracy; an HEA-specific database (e.g. TCHEA) would be needed.

## 12. Pre-registered: XRD detection threshold (written BEFORE looking at any phase fractions)
- Observation: 44 of M1's 49 training errors predict "FCC+BCC" for an alloy reported as single-phase. The model's
  classifier counts any phase with fraction > 0.001 (game.MIN_PHASE). Laboratory XRD usually cannot detect a
  minor phase below about 3-5 vol%, and the MPEA labels come mostly from XRD.
- Rule: a predicted phase is "reported" only if its molar fraction is >= 0.05 (standard XRD detection limit;
  fixed in advance, NOT tuned). The phase family is recomputed from the reported phases.
- This changes only the comparison with experiment (measurement model). Thermodynamics, solver and certificate
  are unchanged.
- Evaluated: M1@0.5@-2000@7.4 on the TRAINING split (re-run to record fractions). Adopt if training accuracy rises
  by >= 3 points. Accuracy at thresholds 0.01-0.10 is reported as a descriptive sensitivity curve only.
- Test split: not used. Confirmation is on the external annealed hold-out.

## 13. Outcome of section 12 (calibrate6, 2026-12-25)
- At threshold 0.001 the re-run reproduces M1 exactly: 0.7083 overall; 3d/Al 0.553, refractory 0.974, other 0.833.
- At threshold 0.05 (pre-registered): 0.7440, i.e. +3.6 points. **ADOPTED.** Subsets: 3d/Al 0.596, refractory 0.974,
  other 0.889.
- Paired comparison: 6 alloys fixed, 0 broken. Exact McNemar p = 0.031.
- Sensitivity, descriptive only: 0.01 -> 0.708, 0.03 -> 0.726, 0.07 -> 0.744, 0.10 -> 0.762. The 0.10 value was
  NOT chosen because it was not pre-registered.
- Remaining errors: 38 of 43 still "FCC+BCC" for single-phase alloys. Their minor phase is large (median 19 %), so
  they are real model errors, not detection artefacts.
- The VEC rule (0.780) is still ahead of the model (0.744).

## 14. Pre-registered: magnetic Gibbs energy (M4), written BEFORE any M4 result
- M4 = M1 + G_mag per phase (magnetic.py): the SGTE/Inden-Hillert-Jarl model with pure-element TC/BMAGN, AFM
  factors and p taken from mc_fe v2.062, and linear mixing of Tc and beta. No fitted parameters.
- G_mag is added to the structural term, so it enters g, mu, the polish, the certificate and the replicator.
  The SCIP global objective omits it; the best-response certificate checks the final state with the full
  payoff.
- Finite-difference check: max|mu − fd| ≤ 3.4e-10 (FCC, HCP, ordered BCC).
- Motivation: in the hold-out error analysis, Fe-rich BCC alloys were predicted FCC+BCC. SGTE unaries without
  G_mag make BCC Fe unstable. The M1 VEC term (s = −2000 J/mol per VEC on FCC) was calibrated without magnetism
  and adds −1.2 kJ/mol to Fe's FCC.
- Because of this interaction, θ is re-scanned jointly (fixed list): M4@λ@s@7.4 with λ ∈ {0.5, 0} and
  s ∈ {−2000, −1000, 0}, giving 6 variants.
- Training split only; scored with the adopted 5 % XRD threshold at 0.85 Tm.
- Reference: M1 with threshold 0.05 = 0.7440 (calibrate6).
- Rule: adopt the best M4 variant if accuracy ≥ 0.7740 (+3 points) AND certified ≥ M1 certified − 5 points.
  Six variants are compared, so the selected value is optimistic.
- The external hold-out is frozen. A re-evaluation of it with an adopted M4 would be its SECOND use and must be
  reported as such (deviation from HOLDOUT_PROTOCOL).

## 15. Outcome of section 14 (calibrate7, 2026-12-25)
- The best M4 variant is M4@0.5@-2000@7.4: accuracy 0.7440, certified 0.946. This is identical to M1. **NOT adopted.**
- The other variants are lower: s = −1000 gives 0.738/0.702; s = 0 gives 0.732 (λ = 0.5) and 0.625 (λ = 0).
- Removing the VEC term does not help, even with magnetism present.
- Conclusion: with linear mixing of Tc and β, the magnetic term is too small at 0.85 Tm to change the phase
  families in the training set. It remains a physically correct component, but it is not adopted as a model
  change.
