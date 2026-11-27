# cylscat: a cross-verified, error-budgeted benchmark for two-dimensional electromagnetic scattering by obstacles with corners and cavities

> Repository: https://github.com/sburakc/cylindrical-scattering-benchmark. The Python import name is `cylscat`.

This repository holds the code that produced the benchmark data of the accompanying article (see `CITATION.cff`). It also holds the
frozen shape catalogues and splits. The data themselves are archived separately in two Zenodo records of version 1.0: the core set
(DOI 10.5281/zenodo.24581419) and the ML set (DOI 10.5281/zenodo.24581421); see the data card `DATA_CARD.md`.

Each case is the time-harmonic scattering of a plane wave by an infinitely long perfectly conducting (PEC) cylinder. The cylinder
has a smooth, polygonal or cavity-shaped cross-section. Both polarizations are covered: TM (Dirichlet) and TE (Neumann). The
electrical size ka of the core set ranges from 0.56 to 400, where a is the radius of the smallest circle that encloses the cross-section.
For every case the benchmark stores the far-field matrix, the boundary current, the near field and an **error bar**. The error bar
belongs to one of three tiers of evidence:

| Tier | Evidence | Error bar | Threshold |
|---|---|---|---|
| Tier 0 | exact series (circle), evaluated independently of the solvers with mpmath (30 target digits, 45 working digits) | measured error δ_e + τ | 10⁻¹⁰ |
| Tier 1 | two independent solvers: Nystrom (boundary integral) and FEM with a perfectly matched layer | δ_c + δ_F (difference of the two solvers + estimate of the error of the FEM solution) | 10⁻⁵ |
| Tier 2 | self-convergence of the Nystrom solution (FEM solution not available or not in agreement within the threshold) | max(2·max(δ_s, δ_η), κ₁ε, 10⁻¹¹) | 10⁻⁶ |

The definitions, the gates (optical theorem, S unitarity, reciprocity, interior field) and the calibration of the bars are given in
the article. The thresholds are stored with every case (`verification/thresholds`). The bar of the near field holds on the
measurement points of the case: the circle of radius a + 0.5λ and the axis of a cavity, and in the ML set also two subsets of the
near-field grid. It is not stated at other points.

## Contents

```
src/cylscat/
  benchmark/      shape catalogue (catalog_v1.json, 77 shapes), case schema and identifiers, HDF5 writer and reader,
                  strict JSON writer, data validator, ML catalogue and splits (ml_catalog_v1.json, splits.json, ml_fem_margin_v1.json),
                  scan of the cavity quasi-resonances (cavity_resonances.json), sensitivity of the far field to ka
                  (ck_resonance.json), loader and metric of the ML set (mlset.py)
  score.py        scoring of a solution against a stored case (error, error bar, tier, pass)
  engine/bie/     Nystrom solver (combined-field integral equation; Martensen-Kussmaul splitting, Maue identity, Kress sigmoid grading at corners)
  engine/fem/     FEM-PML solver (NGSolve / Netgen), built from the case definition only (independent of the Nystrom code)
  engine/exact/   exact series for the circle (mpmath)
  engine/verification/  verification pipeline: solvers -> indicators -> δ values -> tier and error bar; corner-exponent check
  engine/ml/      generator of the 1 000 ML shapes, reduced pipeline of the ML set, grids of the near field, record writer
  production/     drivers that produced the core set (core.py), the ML set (ml.py) and the resonance scan (cavity_resonance.py)
tests/            cpu_test.py (test run), test_score.py, test_mlset.py
examples/         solving and reading one case
analysis/         scripts of the tables and figures of the article (analysis/README.md)
```

## Installation

Tested with Python 3.13.13 and the versions in `requirements.txt` (macOS arm64). `pyproject.toml` therefore requires Python ≥ 3.13.
The pinned numpy and scipy need Python ≥ 3.12; Python 3.10 to 3.12 were not tested. In the unpacked program folder:

```
python3.13 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip install .                # installs the package cylscat (required for `python -m cylscat...` and `import cylscat`)
```

The scripts in `tests/` and `examples/` also run from the source tree without the last step, since they add `src/` to the path.
On another platform, `python -m pip install .` alone installs the dependencies from `pyproject.toml` without the pinned versions.

## Test run (CPU, a few minutes at most)

```
python tests/cpu_test.py                              # last line: CPU TEST RUN: PASSED
python tests/test_score.py tests/output/cpu_test.h5   # scoring module on the four cases of the test run (no data download)
```

The test solves 4 cases (circle and square, ka = 30, TM and TE). It makes 22 checks on the four cases against `tests/expected/`
and one check of the JSON output:

- Tier 0 for the circle, with a measured error ≤ 10⁻¹⁰. The Tier 1 formula is also checked against the measured error, in each field.
- Tier 1 for the square, with a bar ≤ 10⁻⁵ that lies within a factor of 10 of the expected bar.
- Agreement of the Nystrom far field with the expected one to ≤ 10⁻⁹.
- The same case identifiers as in the data.
- Gates passed.
- Strict JSON in every output.

The exit code is 0 when all checks pass, and the last line is `CPU TEST RUN: PASSED`. Output: `tests/output/` (`cpu_test.h5`,
`cpu_test_summary.json`, `cpu_test_far.npz`).

`tests/test_score.py` scores the stored fields, noisy and conjugated copies, copies with one NaN and, for the circle, the exact
series in double precision against the cases of `cpu_test.h5` (61 checks; also `python tests/test_score.py DATA/v1.0`, which uses
`A_ka1.h5`). `tests/test_mlset.py` checks the loader and the metric of the ML set; its first part needs no data
(`python tests/test_mlset.py DATA/ml_v1.0`).

Measured on an Apple M5 Max (18 cores, 36 GB, macOS arm64), Python 3.13.13, with 8 FEM threads and 4 BLAS threads:
**about 30 s wall time (29–33 s in two runs), 1.3 GB peak memory** (resident set size), all checks passed.

## Solving or reading a case

```
python examples/solve_case.py square 10 TM out.h5     # one case through the full verification pipeline
python examples/read_case.py DATA/v1.0/B_ka10.h5      # tier, error bar, backscattering and forward scattering of a stored case
python examples/user_polygon.py 2 TM user.h5           # tiered reference for a polygon that is not in the catalogue
```

A polygon that is not in the catalogue is scaled to the unit enclosing circle with `cylscat.engine.bie.geometry.polygon_normalize`
and passed to `make_case` as `dict(family=..., shape=..., geometry=dict(kind="polygon", vertices=...))`; the pipeline is the same as for
the catalogue shapes. The catalogue keeps interior angles of at least 20°, and the node rule was checked only within that range.

In Python:

```python
from cylscat.benchmark.shapes import shape
from cylscat.benchmark.schema import make_case
from cylscat.engine.verification.pipeline import case_run
record = case_run(make_case(shape("L"), 10.0, "TE"), nthreads=4, threads=4)
record["verification"]["tier"], record["verification"]["error_bar"]
```

Units: wavelength λ = 1 and unit incident amplitude, with time convention e^{jωt}. The far field is defined by
u_s ≈ sqrt(2/(πkρ)) e^{−j(kρ−π/4)} f(φ).

## Scoring a solution

`cylscat.score` compares a solution with a stored case of the core set and returns, for each field, the relative L2 error against
the stored reference, the stored error bar and tier, and the verdict. PASS means: error ≤ max(tolerance, effective bar), where the
effective bar is the stored bar (not smaller than the rounding of the stored array). It is a threshold test against the stored
reference, not a proof that the solution is correct. A NaN or Inf in the solution gives the error inf (FAIL). The far field, the near
field on the measurement points and the boundary current can be scored; the definitions are in the docstring of `score.py`.

```python
from cylscat.benchmark.shapes import shape
from cylscat.benchmark.schema import make_case
from cylscat.score import case_points, score_case
case_id = make_case(shape("square"), 10.0, "TM")["case_id"]     # identifier of a catalogue case: 9cf783fb51ce, file C_ka10.h5
P = case_points(case_id, data="DATA/v1.0")      # observation and incidence angles, measurement points, current nodes
r = score_case(case_id, far=my_far(P["far"]["phi"], P["far"]["phi0"]), data="DATA/v1.0")   # r["far"]: error, bar, tier, pass
```

`data` is the data folder or one HDF5 file (faster: the file of the family and ka, e.g. `DATA/v1.0/C_ka10.h5`).
- **far:** an array f(φ_i; φ0_j) of the shape of `far/F` (M0 × M0), or a dict `{"F": (M0, M0), "F_8": (1440, 8)}` with the patterns at
  the 8 comparison angles, or a function f(phi, phi0). The bar covers both parts; with "F" alone the result is marked "partial".
- **near:** a dict `{"ring": (720, 8), "cavity": (64, 8)}` (the collection "cavity" only for a cavity) of u_s at `near/<collection>/point_xy`
  and the angles `near/phi0_8`, or a function us(x, y, phi0).
- **current:** an array (N, 32) at the nodes `current/node_xy` and the angles `current/phi0_32`, or a function density(x, y, phi0).

From the command line: `python -m cylscat.score CASE_ID --data DATA/v1.0 --far f.npy|f.npz [--near n.npz] [--current c.npy]`
(`f.npz` with the keys F and/or F_8; `--points p.npz` writes the points; `--time-convention -iwt` accepts a solution with the time
convention e^{−iωt}). The exit code is 0 when every scored field passes.

The machine-learning set has its own loader and metric (`cylscat.benchmark.mlset`; tasks U, J, Y-geo, Y-φ0, splits B0 to B4):

```python
from cylscat.benchmark import mlset
S = mlset.load("DATA/ml_v1.0", "J", "B2")
for case, x in S:
    r = mlset.metric("J", my_model(case, x), x)   # masked relative L2 error per sample
S4 = mlset.load("DATA/ml_v1.0", "U", "B4", core_data="DATA/v1.0")   # B4 of U and J also reads the core cases of the four Y-φ0 shapes
```

`mlset.metric` returns the masked complex relative L2 error of each sample (and its mean and median). It is a score for
comparing models; it gives no pass or fail and no Tier 1 decision. The error bars of the samples are in the records of the set.

## Reproducing the data sets

The data of version 1.0 were produced with the drivers in `src/cylscat/production/`. Each case runs in a separate process. At the
start of a run the code is copied to a snapshot, and the digest of the copy is written to every record (`code_stamp`).

```
python -m cylscat.production.core --items --slice grid ka400 resonance   # plan only: cases, expected tier, time, memory, disk
python -m cylscat.production.core --slice ka10 small --workers 3         # slices without the heavy cases
python -m cylscat.production.core --slice ka150_200 ka100 --flag --workers 3
python -m cylscat.production.core --slice ka400 resonance
python -m cylscat.production.core --finish                               # merge the case files, write MANIFEST.sha256
python -m cylscat.production.ml --run --slice ml y_phi0 --data-path DATA/ml_v1.0
python -m cylscat.production.ml --finish --data-path DATA/ml_v1.0
python -m cylscat.benchmark.validate                                     # default folder: cylscat/data/v1.0
```

- **Quasi-resonances.** The resonance slice is solved at the refined peaks `ka_peak` (6 decimals) of
  `benchmark/cavity_resonances.json`. This is the default of `--resonance-region` and the setting of version 1.0. The option
  `--resonance-region ka` uses the 3-decimal values of the scan and gives 72 other cases with other identifiers.
  `python -m cylscat.production.cavity_resonance` repeats the scan, and its option `--refine` refines the peaks.
- **Memory rule.** At ka ≥ 100 the core driver measures the free memory before each case with the finite element solver
  (macOS tools `vm_stat` and `sysctl`, the setting of version 1.0; on Linux `/proc/meminfo`, MemAvailable). The local drivers need
  macOS or Linux; on other systems the memory measurement raises an error. The ML set of version 1.0 was computed on Linux with
  `--batch`, which makes no memory measurement. A case without enough memory is solved without the finite element solver and is tested for
  Tier 2. The tiers at the largest values of ka therefore depend on the machine. In version 1.0, the 40 cases at ka = 200 were
  rerun on a machine with more memory (`DATA_CARD.md`, "Provenance fields").
- The driver options are described in the docstrings of `production/core.py` and `production/ml.py`.

## Reproducing the results of the article

```
python analysis/reproduce.py --data DATA [--validate] [--figures] [--measurements] [--k2-reference] [--baseline FOLDER]
```

Without options the command reproduces the counts and the tables of the article that follow from the summary files `cases.jsonl`
(tiers, measured differences, the ten largest bars, the computational cost per ka). `--validate` checks the data record, `--figures`
draws the figures, and the other options run the heavy measurements, the quadruple precision reference and the learned baseline.
The list of the results, their scripts, inputs and costs is in `analysis/README.md`.

## Data layout (one HDF5 file per family and ka slice, one group per case)

| Path | Content |
|---|---|
| `/<case_id>` attrs | `schema_version`, `family`, `shape`, `shape_id`, `material`, `ka`, `polarization`, `time_convention`, `unit`, `case_json` |
| `geometry/` | `vertices` (M×2) or Fourier coefficients `ac`, `bs`, `center`, `scale`, or `b_a` (ellipse); `corners/` `psi_deg`, `n`, `edge_lambda`; attrs `kind`, `perimeter`, `area` |
| `far/` | `F` (M0×M0, complex128, observation × incidence), `phi`, `phi0`; attr `band_tail` |
| `far_8/` | `F` (1440×8): Nystrom far field at the 8 incidence angles of the FEM comparison; `phi`, `phi0_8` |
| `current/` | `density` (N×32; TM ∂u/∂n, TE u), `node_xy`, `weight`, `phi0_32`, `speed`, `mask`, `rho_corner`, `solved`, `reliable`, `fem_trace_8`, `nystrom_solved_8` |
| `near/` | `phi0_8`; `<collection>/point_xy`, `<collection>/us` (point×8, complex128) |
| `verification/` attrs | `tier`, `tier_far`, `tier_near`, `tier_current`, `error_bar` (+ `_far`, `_near`, `_current`), `delta_*_far/_near`, `tau`, `gates_passed`, `flags`, `thresholds`, `indicators`, `solvers`, `delta` (JSON) |

The ML set uses the same names with a lean layout. It adds `subfamily`, the near-field grids `grid/` and `grid_phi0/` (complex64), and
`validation/`. The full list of fields, the storage types and the splits are in `DATA_CARD.md`. The rule for quantities that do not
apply is in `src/cylscat/benchmark/h5io.py`: they are JSON `null` and absent numeric attributes, never NaN.

**Identifiers.** `case_id` and `shape_id` are the first 12 hexadecimal digits of a SHA-256 digest of the canonical case or shape
definition. The digest uses the key vocabulary of schema 1.0 (`benchmark/schema.py`, `_ID_KEYS_V1`), so the identifiers of the
published data stay valid. A case can therefore be recomputed and matched with its stored group by identifier.

## Licences and citation

- Code: MIT (`LICENSE`).
- Data: CC BY 4.0 (`LICENSE-DATA.md`). This includes the JSON files in `src/cylscat/benchmark/` (shape catalogues, splits and
  tables): they are shipped with the code, but they are data under CC BY 4.0.
- Please cite the article given in `CITATION.cff`.
