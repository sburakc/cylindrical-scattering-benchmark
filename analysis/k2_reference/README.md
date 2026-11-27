# Quadruple-precision reference (Tier 2 bar test)

These scripts measure the true error of the double-precision Nystrom solutions of version 1.0 against an independent Nystrom solver that works in IEEE binary128 (about 33 digits). The solver
solves the same boundary integral equation (direct CFIE, Kress quadrature) with separate code, so its own error lies far below the rounding plateau of double precision. An exact solution
exists only for the circle.

| Script | What it does | Output (`OUT/k2_reference/`) |
|---|---|---|
| `quad_nystrom.py` | The binary128 solver. A Fortran module is embedded as a string; it is compiled with gfortran at the first use and called through `ctypes`. The matrix is stored as a complex128 + complex64 pair, and the system is solved by iterative refinement with a double-precision LU of the engine as preconditioner (the residual is summed in double-double). Far field, near field and density interpolation are in binary128. | (module) |
| `validate_quad.py` | Validation of the solver in 7 sections: libquadmath Bessel functions against mpmath; binary128 FFT against numpy; matrix entries against the engine; double-double against binary128 residual; circle against the exact series (mpmath, 45 digits); polygons against the engine and N, 1.5N, 2N convergence; FFT against direct-sum interpolation. | `quad_validation.json` |
| `run_reference.py` | Driver: reads the v1.0 records (`DATA/v1.0/cases.jsonl` and the HDF5 groups) and solves three binary128 levels per case: `tab` (same discretization as the record), `fine` (1.5N, η = 2k) and `coarse` (N/1.5). Record keys: `rounding` = record − tab, `true` = record − fine, `separation` = tab − fine and `separation_coarse` = coarse − tab (discretization errors in exact arithmetic), `interior_residual` (interior field zero). | `quad_reference_cases.jsonl` (one line per case, appended); `--scan`: `quad_reference_scan.jsonl`; `--second`: `quad_reference_second.jsonl` |
| `ka_sensitivity.py` | C_k = ‖∂F/∂ln(ka)‖ / ‖F‖ by central differences with the double-precision engine (no binary128), compared column by column with the deviation measured against the reference. | `ka_sensitivity.json` |

## Requirements

- gfortran with binary128 `real(16)` (libquadmath Bessel functions), OpenMP and the `ieee_fma` intrinsic of `ieee_arithmetic`; `gfortran` must be on the `PATH`. Tested with GNU Fortran 16.2.0 on macOS arm64.
- Python with numpy, scipy, mpmath and h5py, and the package itself (`src/cylscat`, found through `../../src`).

## Environment variables

| Variable | Default | Use |
|---|---|---|
| `CYLSCAT_QUAD_BUILD` | `<system temporary folder>/cylscat_qnys` | build folder of the Fortran library (rebuilt only when the source changes); when it is set, `run_reference.py` also stores the fine reference fields in `<folder>/fine_fields/` (needed by `--second`) |
| `CYLSCAT_DATA` | `../../DATA` | data record (`v1.0/` is read) |
| `CYLSCAT_ANALYSIS_OUT` | `../output` | output folder (`k2_reference/` inside it) |
| `CYLSCAT_ANALYSIS_INPUTS` | `../inputs` | optional input `quad_reference_columns.json` of `ka_sensitivity.py` (per-column deviations, produced by a working script that is not in the package); without it the comparison is skipped |
| `CYLSCAT_PEAK_FLAG` | `~/.cache/cylscat/PEAK_FLAG` | while this file exists, the drivers start no new case |

## Commands

```
python validate_quad.py [bessel fft matrix residual circle polygon interp]   # all sections when none is named
python run_reference.py --list                       # plan: cases, levels, memory estimate (no computation)
python run_reference.py --run [--set core|resonance|extra1|final|extra2] [--threads 6]
python run_reference.py --single SHAPE KA POL [--no-fine] [--no-coarse] [--p-fine 16] [--output FILE] [--threads 8]
python run_reference.py --both SHAPE KA              # both polarizations in one process (shared Bessel values)
python run_reference.py --scan [--selection tier2_te|m5_te|tier2_tm|tier2_ab] [--list] [--n-min N] [--n-max N]
python run_reference.py --second SHAPE KA POL [--p-fine 20] [--factor 4 3]   # second fine reference against the stored first one
python ka_sensitivity.py SHAPE KA POL [--tau 1e-9] [--threads 4]
python ka_sensitivity.py --all [--threads 3]          # resonance slice + all fully tested cases
```

The scripts have no `--help` option; the usage is in their docstrings. `validate_quad.py` runs in about one minute with 4 threads on an 18-core Apple silicon machine.

## Heavy runs

The production runs (`run_reference.py --run` and `--scan`, `ka_sensitivity.py --all`) are heavy. For all case sets, `--list` reports 184 cases and 11 169 million binary128 matrix entries
(joint runs scaled by 0.66). A single process may need up to about 11 GB (larger cases use a smaller fine factor or skip the fine level). Before each level the driver waits until free + inactive memory is at
least max(6 GB, estimate + 1 GB) and the swap does not grow; this check uses the macOS tools `vm_stat` and `sysctl` (elsewhere it is skipped).
