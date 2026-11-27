# Reproduction of the results of the article

One command runs the scripts of this folder in the right order:

```
python analysis/reproduce.py --data DATA [--validate] [--figures] [--measurements] [--k2-reference] [--baseline FOLDER] [--dry-run]
```

`DATA` is the root folder of the data record (`DATA/v1.0`: core set, `DATA/ml_v1.0`: ML set; see `DATA_CARD.md`). Without options the
command writes the tables (`analysis/output/tables.json`), which need only the summary files `cases.jsonl` (about 0.15 GB).
`--validate` also checks the HDF5 files and the manifests. `--figures` needs matplotlib. The steps marked heavy below take hours.
Outputs go to `analysis/output/` (environment variable `CYLSCAT_ANALYSIS_OUT`); figures and their numbers (JSON) to `output/figures/`.

| Result of the article | Script | Input | Cost |
|---|---|---|---|
| Counts of the two sets: cases, tiers, range of ka, cases without a finite element solution, share of the bars that rest on two solvers or on the exact series, tiers of the far field, the near field and the current | `tables.py` | `cases.jsonl` | light |
| Table "Distribution of the tiers per family" | `tables.py` | `cases.jsonl` | light |
| Table "Measured differences of the 2 193 Tier 1 cases of the core set", the class that sets δ_F, δ_F > δ_c | `tables.py` | `cases.jsonl` | light |
| Table "The ten largest error bars of each set" | `tables.py` | `cases.jsonl` | light |
| Computational cost per ka (Nystrom nodes, finite element degrees of freedom, time, peak memory) | `tables.py` | `cases.jsonl` | light |
| Test run (Tier 0 and Tier 1 of four cases) | `tests/cpu_test.py` | none | a few minutes |
| Scoring of a solution against a stored case; loader and metric of the ML set | `cylscat.score`, `cylscat.benchmark.mlset` (`tests/test_score.py`, `tests/test_mlset.py`) | data record | light |
| One case of the catalogue | `examples/solve_case.py`, `examples/read_case.py` | shape, ka, polarization | light |
| The data sets themselves | `cylscat.production.core`, `cylscat.production.ml` (see `README.md`, "Reproducing the data sets") | catalogues | very heavy |
| Figure "Geometry of the problem" (S1) | `figures/fig_S1_geometry.py` | catalogues | light |
| Figure "Coverage of the cases" (S2) | `figures/fig_S2_coverage.py` | `cases.jsonl` of both sets | light |
| Figure "Calibration of the error bars" (S3) | `figures/fig_S3_calibration.py` | `cases.jsonl`; `INPUTS/quad_reference_summary.json` (optional) | light |
| Figure "Error bars of all the cases" (S7) | `figures/fig_S7_error_bars.py` | `cases.jsonl` of both sets | light |
| Figure of the example case (S0, near field of a cavity with a neck) | `figures/fig_S0_example_case.py` | `E_resonance.h5`, `INPUTS/s0_field.npz/.json`, output of S9 | light (inputs: see below) |
| Figure "Quasi-resonances of the cavities" (S9) | `figures/fig_S9_cavity_resonances.py`; the scan: `cylscat.production.cavity_resonance` | `E_resonance.h5`, `cases.jsonl`, `INPUTS/s9_backscatter_*.json` | light (scan: heavy) |
| Figure "Sampling of the angles of incidence" (S10) | `figures/fig_S10_sampling.py` | HDF5 files `C_ka{10,30,100,200,400}.h5`; `INPUTS/g1b_sample_error.json`, `INPUTS/supervised_*.json` (optional panels) | light |
| Limits of the finite element solver (S4: corner refinement, order, PML) | `figures/measurement/S4_fem_limits.py` -> `figures/fig_S4_fem_limits.py` | new solver runs; `INPUTS/g1_reference.json`, `INPUTS/pml_scan.json` | heavy |
| Nodes of the Nystrom solver at sharp corners (S5) | `figures/measurement/S5_sharp_corners.py` -> `figures/fig_S5_sharp_corners.py` | new solver runs; binary128 reference | heavy |
| Consistency indicators against the error (S6) | `figures/measurement/S6_indicators.py` -> `figures/fig_S6_indicators.py` | new solver runs; S5 measurement; binary128 reference | heavy |
| Corner exponents of the surface current (S8) | `figures/measurement/S8_corner_exponents.py`, `S8_corner_exponents_check.py` -> `figures/fig_S8_corner_exponents.py` | HDF5 files and new fits | heavy |
| Quadruple precision reference of the Tier 2 bar, sensitivity C_k | `k2_reference/` (`quad_nystrom.py`, `validate_quad.py`, `run_reference.py`, `ka_sensitivity.py`; see its README) | `DATA/v1.0`; gfortran with binary128 | heavy |
| Learned baseline on Y-geo (FNO) | `ml_baseline/` (`prepare_ygeo.py`, `run.sh`, `train_fno_ygeo.py`, `summary.py`, `b3_breakdown.py`, `exclusion_effect.py`; see its README) | grids of the ML set; PyTorch (optional dependency) | heavy |

`reproduce.py --figures` checks the inputs of each figure first and skips a figure whose input is missing (the list is `REQUIRES` in
`reproduce.py`). Figures S4, S5, S6 and S8 read the outputs of `--measurements`, and S5 and S6 read the output of `--k2-reference`.

## Inputs that this package does not produce

Some figures read files that were produced in the working repository of the article by scripts that are not part of this package
(they are listed for completeness). They are read from `analysis/inputs/` (environment variable `CYLSCAT_ANALYSIS_INPUTS`).
These files are not distributed with version 1.0 of the program or of the data records, so the figures and panels that need them
cannot be redrawn from this package alone; `reproduce.py --figures` skips them. The counts and the tables of the article do not
depend on them.

| File | Used by | Content |
|---|---|---|
| `s0_field.npz`, `s0_field.json` | S0 | near field of the example case on a grid, computed with both solvers |
| `s9_backscatter_U_1.json`, `s9_backscatter_neck_1_25.json` | S9 | backscattering width over ka for two cavities (same grid and discretization as the scan) |
| `g1b_sample_error.json`, `supervised_extra4x.json`, `supervised_repeat4x.json` | S10 (optional panels) | errors of the preliminary sampling test of the learned model |
| `quad_reference_summary.json` | S3 (optional) | summary of the binary128 reference over all tested cases |
| `quad_reference_columns.json` | `k2_reference/ka_sensitivity.py` (optional) | deviations per column against the binary128 reference |
| `g1_reference.json`, `pml_scan.json` | S4 | earlier finite element test and the PML scan point that is not rerun (peak memory close to the limit) |

## Check of the scripts

These scripts are renamed versions of the working scripts of the article. Each file was checked against the syntax tree of its
working version: same structure and same numbers, only names, texts and data paths differ. All eleven figure scripts were run on
converted inputs and gave the same numbers in their JSON files as the working versions (and the same pixels for S0 to S3). The
Fortran module of the binary128 solver gives bit-identical results to its working version, and the FNO of the baseline gives
bit-identical outputs and gradients. The measurement scripts, the binary128 production runs and the training were not rerun.
