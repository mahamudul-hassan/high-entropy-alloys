# External data sources (status 2026-12-25)

PDFs are in `papers/`. Extracted rows are in `new_holdout_candidates.csv`.

## A. Hold-out papers: PDF available and read

| # | Paper | DOI | New alloy? |
|---|---|---|---|
| 02 | Duan 2026, Materials | https://doi.org/10.3390/ma19163551 | yes |
| 04 | Guo P 2025, Metals | https://doi.org/10.3390/met15030292 | yes |
| 05 | Jiang C 2024, Entropy | https://doi.org/10.3390/e26110897 | yes (Si0.3) |
| 06 | Korir 2025, Materials | https://doi.org/10.3390/ma18235364 | yes |
| 08 | Le M.D. 2026, J. Sci. Tech. | https://doi.org/10.56651/lqdtu.jst.v4.n1.1127.pce | yes |
| 10 | Liang 2024, Coatings | https://doi.org/10.3390/coatings14060658 | yes |
| 13 | Zhang S 2026, Entropy | https://doi.org/10.3390/e28010110 | yes |
| 21 | Wang X 2022, Materials | https://doi.org/10.3390/ma15031215 | no |
| 22 | Yang H 2022, Metals | https://doi.org/10.3390/met12020178 | no |
| 24 | Hou 2023, Materials | https://doi.org/10.3390/ma16227161 | no |
| 25 | Jiang J 2025, Metals | https://doi.org/10.3390/met15060681 | no |
| 26 | Biermair 2023, Materials | https://doi.org/10.3390/ma16072821 | yes |

## B. Hold-out papers: PDF still needed

Free to read, but the site blocked automated download (open them in a browser):

| # | Paper | DOI | New alloy? |
|---|---|---|---|
| 03 | Gao P 2026, China Foundry | https://doi.org/10.1007/s41230-026-5277-0 | yes |
| 11 | Muhammad F 2024, Metalurgi | https://doi.org/10.55981/metalurgi.2024.745 | yes |
| 12 | Wu C 2021, Trans. Nonferrous Met. Soc. China | https://doi.org/10.1016/s1003-6326(21)65534-6 | yes |
| 16 | Dasari 2023, J. Appl. Phys. | https://doi.org/10.1063/5.0138924 | no |
| 19 | Lozinko 2021, Mater. Sci. Eng. A | https://doi.org/10.1016/j.msea.2021.142558 | no |
| 20 | Palguna 2023, Scripta Mater. | https://doi.org/10.1016/j.scriptamat.2023.115887 | no |

Paywalled (need library access):

| # | Paper | DOI | New alloy? |
|---|---|---|---|
| 01 | Chiu 2021, Mater. Chem. Phys. | https://doi.org/10.1016/j.matchemphys.2021.125194 | yes |
| 07 | Kovalev 2024, Adv. Eng. Mater. | https://doi.org/10.1002/adem.202401107 | yes |
| 09 | Le M.D. 2024, Mater. Sci. Forum | https://doi.org/10.4028/p-0gqx2z | yes |
| 15 | Chen P.Y. 2024, J. Mater. Sci. | https://doi.org/10.1007/s10853-024-09790-3 | no |
| 17 | Gao Z 2026, SPIE proc. | https://doi.org/10.1117/12.3106728 | no |
| 18 | Hadavi 2025, Mater. Corros. | https://doi.org/10.1002/maco.202414718 | no |
| 23 | Zhang X 2022, J. Alloys Compd. | https://doi.org/10.1016/j.jallcom.2022.166896 | no |

No DOI found (Chinese journal):

| # | Paper | New alloy? |
|---|---|---|
| 14 | Cao L 2024, Cailiao Gongcheng, AlxCoCrFeNi (0.5≤x≤0.8) | no |

## C. Datasets

| Dataset | DOI | Status |
|---|---|---|
| MPEA dataset (Borg et al. 2020), the main benchmark | in `MPEA_dataset.csv` | have |
| Gorsse et al. 2018, Data in Brief: HEA/CCA mechanical-property database | https://doi.org/10.1016/j.dib.2018.11.111 | supplement (`datasets_raw/supp_PMC6290247/mmc1.pdf`) downloaded, not yet parsed |
| Couzinié et al. 2018, Data in Brief: refractory HEA compilation | https://doi.org/10.1016/j.dib.2018.10.071 | supplement contains only images; the data tables are in the article body (to be parsed) |
| Pei et al. 2020, npj Comput. Mater.: solid-solution formation (~1200 alloys) | https://doi.org/10.1038/s41524-020-0308-7 | need: Supplementary files via browser (Nature blocked automated download) |
| MatCalc open TDBs: mc_fe 2.062, mc_ni 2.036, mc_al 2.037 (ODbL) | — | have (`tdb/`) |
