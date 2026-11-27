# Data card: cylscat benchmark, version 1.0

> This data card covers both collections of version 1.0. They are archived as two Zenodo records: the core set (DOI 10.5281/zenodo.24581419) and the ML set (DOI 10.5281/zenodo.24581421). The files of each record form the folder `DATA/v1.0/` or `DATA/ml_v1.0/`.

## Summary

Two-dimensional time-harmonic scattering of a plane wave by perfectly conducting (PEC) cylinders, TM and TE polarization.
Every case carries a tier of evidence and an error bar (Tier 0: exact series, Tier 1: two independent solvers, Tier 2:
self-convergence; definitions in the article and in `README.md`). There are two collections:

| Collection | Shapes | Cases | Tier 0 / Tier 1 / Tier 2 | Rejected | Size (HDF5) |
|---|---|---|---|---|---|
| core set (`DATA/v1.0/`) | 77 (5 families) | 2 268 | 30 / 2 193 / 45 | 0 | 11.7 GB in 82 files |
| ML set (`DATA/ml_v1.0/`) | 1 000 + 4 core shapes (Y-φ0 slice) | 8 024 | 6 / 7 872 / 146 | 0 | 18.0 GB in 28 files |

`DATA` is the root folder of the data record. The sizes are the sums of the file sizes in `MANIFEST.sha256` of version 1.0.
The electrical size ka ranges from 0.56 to 400 in the core set and from 5 to 40 in the ML set.

Licence: CC BY 4.0 (`LICENSE-DATA.md`). Code: MIT. Citation: `CITATION.cff`.

## Core set

- **Families** (catalogue `src/cylscat/benchmark/catalog_v1.json`):
  - A: circle (1 shape)
  - B: smooth curves, i.e. ellipses, random Fourier curves and a star-shaped curve (24)
  - C: convex polygons, i.e. regular polygons, rectangles, rhombi, triangles and random convex polygons (24)
  - D: re-entrant polygons, i.e. L, T, plus, arrowheads, a five-pointed star and random re-entrant polygons (16)
  - E: cavities, i.e. thin-walled U cavities and necked cavities (12)
- **Electrical sizes.** ka ∈ {1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200} for every shape (a = radius of the smallest
  circle that encloses the cross-section).
  ka = 400 is added for 20 shapes (40 cases). The quasi-resonances of the cavities add 72 cases (file `E_resonance.h5`;
  values `ka_peak` of `cavity_resonances.json`, between 0.56 and 11.5, so 18 cases are below ka = 1).
- **Tiers by group:**

  | Group | Tier 0 | Tier 1 | Tier 2 |
  |---|---|---|---|
  | grid | 28 | 2 126 | 2 |
  | ka = 400 | 2 | 0 | 38 |
  | resonance | 0 | 67 | 5 |

- **Files:**
  - `<family>_ka<ka>.h5` and `E_resonance.h5`: the case groups.
  - `cases.jsonl`: one summary line per case, the same fields as the `verification` attributes.
  - `runs.jsonl`: run log, one line per run.
  - `cases_replaced.jsonl`: earlier lines of cases that were rerun.
  - `summary.json`: counts.
  - `fem_estimate.json`: FEM dry-run estimates.
  - `code_stamp.json`: digest of the code tree that produced the data. It describes the original code tree before the English
    export: it carries the short commit hash of the private development repository and the SHA-256 digests of the original files,
    so these digests do not match the files of this package.
  - `MANIFEST.sha256`.

## ML set

- **Shapes** (`ml_catalog_v1.json`, generator `engine/ml/generator.py`, frozen): 1 000 shapes in four subfamilies.
  - smooth: 400 Fourier curves
  - polygon: 400 polygons with interior angles ≥ 60°
  - sharp: 100 polygons with sharp corners
  - cavity: 100 cavities
- **Cases.** ka ∈ {5, 10, 20, 40} × TM / TE × 1 000 shapes = 8 000 cases.
  The **Y-φ0** slice adds 24 cases: circle, square, L and U_1 at ka ∈ {10, 20, 40}, TM and TE, each with a dense set of random
  incidence angles (`grid_phi0/`).
- **Verification.** The ML set uses a reduced verification: FEM at four incidence angles instead of eight. The estimate δ_F of the
  error of the FEM solution is measured for every case, and it is cross-checked against the table `ml_fem_margin_v1.json`. Details are in the attribute `verification/simplification`.
- **Files:**
  - `M_<subfamily>_ka<ka>.h5` and `Yphi0_ka<ka>.h5`: the case groups.
  - `cases.jsonl` (also as `cases.jsonl.gz`), `runs.jsonl`, `summary.json`, `code_stamp.json`.
  - `splits.json`.
  - `yphi0_id_map.json`: see Identifiers below.

### Splits (`splits.json`)

The split of a shape is fixed by a digest of its name and the frozen salt. It does not depend on the order of generation.

| Split | Content | Shapes |
|---|---|---|
| B0 | training: 80 % of the smooth curves and of the polygons with interior angles ≥ 60° | 639 |
| B1 | common test set: B0 shapes at held-out incidence angles φ0 (Y-geo: angles 6 and 7 of 8; J: 8 of 32; U: one quarter of the columns) | (B0) |
| B2 | unseen shape: the remaining 20 % of the same 800 shapes | 159 |
| B3 | out of family: cavities (100) and sharp polygons (100), absent from training | 200 |
| B4 | ka extrapolation: ML set at ka = 40 (all shapes); core set at ka = 50–200 (tasks U and J). Y-geo has no grid at ka = 40; the four Y-φ0 shapes have grids at ka = 40 | — |

Every column of the far-field matrix can be recovered from the full matrix of a B0 case, so the held-out angles only define a
common test set for comparing models. B1 is not a test of generalization; new shapes, new families and larger ka are tested by B2,
B3 and B4.

Tasks:

- U: far-field matrix.
- J: boundary current.
- Y-geo: near-field grid, ka ≤ 20.
- Y-φ0: dense incidence angles.

### Flagged shapes (data kept, not in the published splits)

`ml_smooth_0238` and `ml_smooth_0293` have a defective finite element geometry: the perimeter of the FEM mesh differs from that of
the curve by 9.8–161 %. Their FEM comparison is therefore not valid. Their 8 cases each are Tier 2, on the Nystrom solution alone.

- The data are **not deleted**.
- The ML catalogue lists both shapes under `flagged_shapes` (`flagged: true`, `reason`).
- `splits.json` removes them from B0 (`ml_smooth_0238`) and B2 (`ml_smooth_0293`), and records this under `excluded`
  (`shapes`, `removed_from`, `reason`).

Before the flags, B0 had 640 shapes and B2 had 160. The map `shape_split` of `splits.json` (shape → split, all 1 000 shapes)
still assigns `ml_smooth_0238` to B0 and `ml_smooth_0293` to B2. The published splits are the `shapes` lists of B0, B2 and B3
together with `excluded`; `cylscat.benchmark.mlset.load` uses them and restores the two shapes only with `include_excluded=True`.

## Storage

| Quantity | Type | Collection |
|---|---|---|
| far-field matrix `far/F` (M0 × M0, observation × incidence) | complex128 | both |
| boundary current `current/density` (N × 32) | complex128 (core), **complex64** (ML) | both |
| near field `near/<collection>/us` | complex128 | core |
| near-field grids `grid/us` (8 × 128 × 128), `grid_phi0/us` (n × 128 × 128) | **complex64** (0 outside the mask) | ML |
| masks, reliability flags | uint8 | both |
| scalar quantities and JSON text | float64 attributes / strict JSON (no NaN, no Infinity; not applicable = `null` or absent) | both |

The error bars are measured on the double-precision solution. Single precision adds a relative rounding of at most 2⁻²⁴ ≈ 6·10⁻⁸ to
the stored ML current and grids; on the circle, the measured rounding against the exact series is 2.3·10⁻⁸ to 2.6·10⁻⁸. Elements that overflow complex64 are written as 0. Their count is in `single_precision_overflow`, and
all of them have `reliable` = 0.

**Rule for single-precision arrays.** A bar smaller than the rounding level cannot be seen in a stored single-precision array.
When a solution is compared with such an array, the effective bar is max(bar, rounding level), with the rounding level
2⁻²⁴ ≈ 6.0·10⁻⁸ (relative). For the double-precision arrays the rounding level is 2⁻⁵³ ≈ 1.1·10⁻¹⁶. `cylscat.score` applies this
rule (`bar_effective`, `storage_rounding`).

Units: λ = 1 and unit incident amplitude, time convention e^{jωt}. The far field is defined by
u_s ≈ sqrt(2/(πkρ)) e^{−j(kρ−π/4)} f(φ).

## Auxiliary file: sensitivity to ka (`ck_resonance.json`)

`src/cylscat/benchmark/ck_resonance.json` is not part of the case records, and the HDF5 files of version 1.0 are unchanged. It
lists, for 213 cases of the core set (the 72 cases of the quasi-resonance slice and the cases of the quadruple precision reference
test), the relative sensitivity of the far field to the electrical size

C_k = ‖∂F/∂ ln(ka)‖ / ‖F‖,

for each of the 8 incidence columns of `far_8` (L2 norm over the 1 440 observation angles). C_k was measured with the Nystrom
solver in double precision at the discretization of the stored record (same N, p = 16, η = k) by a central difference with
ka(1 ± τ), τ = 10⁻⁹. The file also gives the linearity check against a one-sided difference with 10τ (largest deviation 8·10⁻⁵)
and the difference between the recomputed and the stored far field (0 in all 213 cases). To first order, a relative error δ in ka,
or in the scale of the geometry at fixed k, changes the far field by about δ·C_k relative to its norm. The largest C_k of a
case ranges from 0.73 to 2.8·10⁵. It exceeds 10³ in 8 cases, all in the quasi-resonance slice (largest value outside it: 523). Fields: `case_id`, `shape`, `family`,
`ka`, `polarization`, `slice`, `tier` (of version 1.0), `N`, `phi0_deg`, `C_k`, `C_k_largest`, `C_k_median`, `eps_C_k_largest`
(= 2⁻⁵² · `C_k_largest`), `shift_tau`, `linearity`, `rerun_difference`; the method is in the field `method` of the file.

## Scoring

`cylscat.score.score_case` compares a solution with a stored core case (far field, near field on the measurement points, boundary
current) and applies the bar, the tier and the storage rule above. `cylscat.benchmark.mlset` loads the tasks and splits of the ML
set and evaluates the relative L2 error per sample. See `README.md`, "Scoring a solution".

## Identifiers

- `case_id` and `shape_id`: the first 12 hexadecimal digits of the SHA-256 digest of the canonical case or shape definition. The
  digest uses the key vocabulary of schema 1.0 (`benchmark/schema.py`).
- **Y-φ0 records.** In the original data, 16 of the 24 Y-φ0 records carry the identifier of a core case with the same definition.
  Their fields differ: the Y-φ0 records use a reduced verification and add the dense φ0 grid. In the English data every Y-φ0 record
  is therefore stored under `yphi0_id = sha256("Y_phi0:" + case_id)[:12]`. It keeps the core identifier in `core_case_id`, and the
  table `yphi0_id_map.json` lists all 24 pairs. The code (`production/ml.py`) still computes the core identifier of a Y-φ0 case. Use
  `core_case_id` to match a recomputed case with its stored record.

## Provenance fields

Every case records:

- solver settings: `verification/solvers`
- the code stamp
- the date and the run time
- the platform of the run
- an environment summary

The platform is named by the operating system, the processor architecture and the linear algebra library. Two platforms occur:

| Platform | Cases |
|---|---|
| `macOS arm64 (Accelerate)` | 2 228 core cases (all except the 40 below) |
| `Linux x86-64 (OpenBLAS)` | 40 core cases at ka = 200, rerun with the FEM solver on a machine with more memory (their earlier records are among the lines of `cases_replaced.jsonl`); all 8 024 ML cases |

Where the platform is written:

- every case group: attribute `verification/machine`
- ML set: field `site` of `cases.jsonl` and `runs.jsonl`; the environment summary `env` of `cases.jsonl` (Python and package versions, operating system, architecture, core count)
- the 40 rerun core cases: field `machine` of `cases.jsonl` and `runs.jsonl` (`site`, hardware, operating system, Python and package versions)

These fields describe how the data were produced. They are not part of the benchmark quantities. A case recomputed with the code
writes `verification/machine` as `<architecture> <system> <release>` (Python `platform` module) in place of the platform label.

## Known limitations

- PEC only. Two dimensions. Plane-wave incidence.
- The ka extrapolation of the near field (task Y-geo, split B4) rests on the four fixed shapes of the task Y-φ0 only, because the
  ML shapes have no near-field grid at ka = 40.
- Tier 2 cases (45 in the core set, 146 in the ML set) have no independent second solver at the stated accuracy. Their bar is a
  convergence estimate (see the article).
- In cornered TM cases the current next to a corner is masked. The masked current has its own tier (`tier_current`), and the whole
  boundary current has a separate label (`tier_current_full`).
