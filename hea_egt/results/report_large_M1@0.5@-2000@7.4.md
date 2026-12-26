## Large benchmark: MPEA dataset (Borg et al. 2020), variant M1@0.5@-2000@7.4

Filtering: out_of_scope_intermetallic=221, scored=344, conflicting_labels=2, excluded_C_B_Si=62, excluded_missing_data=1 

| Set | n | Model @0.85 Tm (primary) | Model, any T (lenient) | VEC rule | Model certified at all T |
|---|---|---|---|---|---|
| All scored | 344 | 239/344 (69.5%) | 244/344 (70.9%) | 266/344 (77.3%) | 296/344 (86.0%) |
| Out-of-sample | 338 | 233/338 (68.9%) | 238/338 (70.4%) | 260/338 (76.9%) | 290/338 (85.8%) |
| In-sample (dev. alloys) | 6 | 6/6 (100.0%) | 6/6 (100.0%) | 6/6 (100.0%) | 6/6 (100.0%) |

### By observed family (out-of-sample, primary metric)

| Observed | n | Model | VEC rule |
|---|---|---|---|
| FCC | 78 | 42/78 (53.8%) | 51/78 (65.4%) |
| BCC | 169 | 114/169 (67.5%) | 142/169 (84.0%) |
