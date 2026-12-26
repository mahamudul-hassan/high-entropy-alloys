## Large benchmark: MPEA dataset (Borg et al. 2020), variant M1

Filtering: out_of_scope_intermetallic=221, scored=344, conflicting_labels=2, excluded_C_B_Si=62, excluded_missing_data=1 

| Set | n | Model @0.85 Tm (primary) | Model, any T (lenient) | VEC rule | Model certified at all T |
|---|---|---|---|---|---|
| All scored | 344 | 224/344 (65.1%) | 240/344 (69.8%) | 266/344 (77.3%) | 224/344 (65.1%) |
| Out-of-sample | 338 | 218/338 (64.5%) | 234/338 (69.2%) | 260/338 (76.9%) | 218/338 (64.5%) |
| In-sample (dev. alloys) | 6 | 6/6 (100.0%) | 6/6 (100.0%) | 6/6 (100.0%) | 6/6 (100.0%) |

### By observed family (out-of-sample, primary metric)

| Observed | n | Model | VEC rule |
|---|---|---|---|
| FCC | 78 | 34/78 (43.6%) | 51/78 (65.4%) |
| BCC | 169 | 112/169 (66.3%) | 142/169 (84.0%) |
| FCC+BCC | 82 | 72/82 (87.8%) | 67/82 (81.7%) |
| HCP | 9 | 0/9 (0.0%) | 0/9 (0.0%) |

### Confusion matrix, model @0.85 Tm (rows = observed, columns = predicted; out-of-sample)

| obs \ pred | FCC | BCC | FCC+BCC | HCP | B2+HCP+LIQ | FCC+B2+LIQ | FCC+LIQ | HCP+LIQ |
|---|---|---|---|---|---|---|---|---|
| FCC | 34 | 0 | 36 | 2 | 0 | 0 | 6 | 0 |
| BCC | 0 | 112 | 48 | 9 | 0 | 0 | 0 | 0 |
| FCC+BCC | 5 | 0 | 72 | 3 | 0 | 1 | 0 | 1 |
| HCP | 3 | 5 | 0 | 0 | 1 | 0 | 0 | 0 |

### Confusion matrix, VEC rule (out-of-sample)

| obs \ pred | FCC | BCC | FCC+BCC |
|---|---|---|---|
| FCC | 51 | 0 | 27 |
| BCC | 0 | 142 | 27 |
| FCC+BCC | 11 | 4 | 67 |
| HCP | 2 | 6 | 1 |

Agreement (out-of-sample): both right 203, model only 15, VEC only 57, both wrong 63

Runtime per alloy (4 temperatures): mean 24.8s, max 110.6s
