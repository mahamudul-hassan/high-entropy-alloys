# Elements as players: certified game-theoretic phase prediction and discovery of high-entropy alloys

Code and data for the manuscript

> M. H. Siddique, *Elements as players: a certified game-theoretic framework for phase prediction and
> discovery of refractory high-entropy alloys* (submitted to npj Computational Materials).

Elements are the players of a population game, crystal structures (liquid, FCC, HCP, BCC/B2) are their
strategies, and payoffs are negative chemical potentials, so the Gibbs energy is the potential of the game.
A mixed-integer nonlinear program (SCIP) finds the equilibrium, a best-response certificate checks it, and
replicator dynamics validate it independently. An outer optimizer (soft actor-critic or Optuna TPE)
searches compositions and temperatures.

## Layout

| Path | Content |
|---|---|
| `hea_egt/data.py` | Thermodynamic data: SGTE unaries, Miedema mixing and structural energies, elemental properties |
| `hea_egt/thermo.py` | Gibbs energies, chemical potentials (payoffs) and invasion (tangent-plane) test |
| `hea_egt/minlp.py` | MINLP inner solver and the certification loop |
| `hea_egt/game.py` | Phase classification, equal-payoff test, replicator dynamics |
| `hea_egt/problem.py`, `outer.py` | Design problem, reward, SAC and TPE outer optimizers |
| `hea_egt/run_benchmark.py` | Development-alloy check and inverse searches |
| `hea_egt/benchmark_large.py` | 344-alloy benchmark on the MPEA dataset |
| `hea_egt/calibrate*.py`, `rescan_lambda.py` | Calibration on the training split; L1₂ test (`calibrate3.py`) |
| `hea_egt/laves_auc.py`, `discovery.py` | Laves-risk score and discovery campaigns |
| `hea_egt/baseline_compare.py` | Certified solver vs. uncertified baselines |
| `hea_egt/results/` | All generated results (JSON) used in the paper |
| `hea_egt/tdb_loader.py`, `calphad_params.py` | Reader for the MatCalc open TDB files; phase-specific $L_0$ and B2 energies (model M3) |
| `hea_egt/magnetic.py` | SGTE / Inden–Hillert–Jarl magnetic Gibbs energy (model M4) |
| `hea_egt/calibrate4.py`–`calibrate7.py`, `calphad_baseline.py` | Pre-registered payoff tests (M3, M3b, XRD detection rule, M4) and the direct CALPHAD baseline |
| `hea_egt/M3_PROTOCOL.md`, `HOLDOUT_PROTOCOL.md` | Pre-registered protocols, written before each run, with their outcomes |
| `hea_egt/build_holdout.py`, `eval_holdout.py` | Curated external hold-out of heat-treated alloys (tiers) and its single pre-registered evaluation |
| `hea_egt/external_data/new_holdout_*.csv`, `SOURCES.md` | Hold-out data with sources, DOIs and verbatim evidence |
| `paper/` | Manuscript, Supplementary Information, and the scripts that generate every number, figure and table |

## Installation

Python 3.12. Install the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

`espei` and `matminer` are used only as data sources (the SGTE unary file and the Miedema tables); they can
be installed with `--no-deps` if their full dependency sets are not wanted.

## Data

- **MPEA dataset** (Borg et al., *Sci. Data* 7, 430 (2020)): not included. Download it from the original
  publication and place it at `hea_egt/external_data/MPEA_dataset.csv`.
- **MatCalc open thermodynamic databases** mc_fe 2.062, mc_ni 2.036 and mc_al 2.037 (© MatCalc Engineering,
  https://www.matcalc.at): included unmodified in `hea_egt/external_data/tdb/` under the Open Database
  License (ODbL) v1.0. `tdb_loader.py` removes MatCalc-only commands and fixes syntax at load time.
  The derived files `calphad_cache.json` and `magnetic_params.json` are also made available under the ODbL.
- **External hold-out**: compiled by the author from the cited publications (`new_holdout_all.csv`, tiers
  and evidence; `SOURCES.md`). The publications themselves (PDFs) are not redistributed.

## Reproducing the paper

```
cd hea_egt
python run_benchmark.py --variant "M1@0.5@-2000@7.4"            # development alloys + inverse searches
python benchmark_large.py --variant "M1@0.5@-2000@7.4"          # 344-alloy benchmark
python calibrate.py; python calibrate2.py                       # calibration (uses the test split)
python rescan_lambda.py; python calibrate3.py                   # final-code rescan, L1_2 test (training only)
python laves_auc.py
python discovery.py; python discovery.py --laves-constraint
python baseline_compare.py
python calibrate4.py; python calibrate5.py; python calibrate6.py; python calibrate7.py   # payoff tests
python calphad_baseline.py
python build_holdout.py; python eval_holdout.py                  # external hold-out (run once)
cd ../paper
python compute_stats.py; python compute_stats_extra.py; python make_figures.py; python generate_tables.py; python generate_si_tables.py
pdflatex main; bibtex main; pdflatex main; pdflatex main
```

Random seeds are fixed in the code. Runtimes on a four-core desktop processor range from minutes
(development alloys) to about one hour (benchmark, discovery).

## Licence

The code is released under the MIT licence (see `LICENSE`). Third-party data keep their own licences:
the MatCalc databases and the files derived from them are under the ODbL v1.0 (see *Data*).
