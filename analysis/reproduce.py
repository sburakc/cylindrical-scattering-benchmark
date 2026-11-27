"""Single command that reproduces the results of the article that are covered by this package.

    python analysis/reproduce.py --data DATA [--validate] [--figures] [--measurements] [--k2-reference] [--baseline FOLDER]
                                 [--core DATA/v1.0] [--ml DATA/ml_v1.0] [--out analysis/output] [--inputs analysis/inputs] [--dry-run]

DATA is the root folder of the data record (DATA/v1.0: core set, DATA/ml_v1.0: ML set). Steps, in this order:
  1. --validate      `cylscat.benchmark.validate` on each data folder (strict JSON, HDF5 attributes, identifiers, MANIFEST); light.
  2. (always)        `analysis/tables.py`: counts, tiers per family, measured differences of the Tier 1 cases, the ten largest bars and
                     the computational cost per ka (OUT/tables.json); needs only the summary files `cases.jsonl`; light.
  3. --measurements  the measurement scripts of the figures (`figures/measurement/`): new solver runs (FEM limits, sharp corners,
                     indicators, corner exponents); HEAVY (hours; finite element runs up to about 6 GB).
  4. --k2-reference  the binary128 reference (`k2_reference/`): validation, the reference runs and the ka sensitivity; HEAVY
                     (184 cases, up to about 11 GB per process; needs gfortran with binary128).
  5. --figures       the figure scripts (`figures/fig_S*.py`, matplotlib). Figures S0, S1, S2, S3, S7, S9 and S10 read the data
                     record and the package; S0, S3, S4, S9 and S10 also read inputs from INPUTS (files of the working repository that this
                     package does not produce, see analysis/README.md); S4, S5, S6 and S8 read the outputs of step 3, and S5 and S6
                     the output of step 4. A figure whose input is missing is skipped and reported (REQUIRES below).
  6. --baseline FOLDER  the learned baseline (`ml_baseline/`): data preparation into FOLDER (about 7.5 GB), training of two seeds
                     (PyTorch on the Apple MPS device, about 3.5 h per seed), summary and the two evaluations; HEAVY.
Environment passed to every step: PYTHONPATH=<package>/src, CYLSCAT_DATA, CYLSCAT_ANALYSIS_OUT, CYLSCAT_ANALYSIS_INPUTS.
--dry-run prints the commands without running them. The exit code is 0 when every step that ran passed.
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
FIG = os.path.join(HERE, "figures")
MEAS = os.path.join(FIG, "measurement")
K2 = os.path.join(HERE, "k2_reference")
MLB = os.path.join(HERE, "ml_baseline")
FIGURES = ["fig_S1_geometry.py", "fig_S2_coverage.py", "fig_S3_calibration.py", "fig_S7_error_bars.py", "fig_S9_cavity_resonances.py",
           "fig_S0_example_case.py", "fig_S10_sampling.py", "fig_S4_fem_limits.py", "fig_S5_sharp_corners.py", "fig_S6_indicators.py",
           "fig_S8_corner_exponents.py"]
# Inputs that a figure needs (D = data record, O = output folder, I = INPUTS); a figure with a missing input is skipped and reported.
REQUIRES = {
    "fig_S0_example_case.py": ["D/v1.0/E_resonance.h5", "I/s0_field.npz", "I/s0_field.json", "O/figures/S9_cavity_resonances.json"],
    "fig_S1_geometry.py": [],
    "fig_S2_coverage.py": ["D/v1.0/cases.jsonl", "D/ml_v1.0/cases.jsonl"],
    "fig_S3_calibration.py": ["D/v1.0/cases.jsonl", "D/ml_v1.0/cases.jsonl"],
    "fig_S7_error_bars.py": ["D/v1.0/cases.jsonl", "D/ml_v1.0/cases.jsonl"],
    "fig_S9_cavity_resonances.py": ["D/v1.0/cases.jsonl", "D/v1.0/E_resonance.h5", "I/s9_backscatter_U_1.json", "I/s9_backscatter_neck_1_25.json"],
    "fig_S10_sampling.py": ["D/v1.0/cases.jsonl"] + [f"D/v1.0/C_ka{k}.h5" for k in (10, 30, 100, 200, 400)],
    "fig_S4_fem_limits.py": ["O/figures/S4_fem_limits_measurement.jsonl", "I/g1_reference.json", "I/pml_scan.json"],
    "fig_S5_sharp_corners.py": ["O/figures/S5_sharp_corners_measurement.jsonl", "O/k2_reference/quad_reference_cases.jsonl", "D/v1.0/cases.jsonl"],
    "fig_S6_indicators.py": ["O/figures/S6_indicators_measurement.jsonl.gz", "O/figures/S5_sharp_corners_measurement.jsonl",
                             "O/k2_reference/quad_reference_cases.jsonl", "D/v1.0/cases.jsonl"],
    "fig_S8_corner_exponents.py": ["O/figures/S8_corner_exponents_measurement.json.gz", "O/figures/S8_corner_exponents_check.json"],
}
MEASUREMENTS = [["S4_fem_limits.py"], ["S5_sharp_corners.py"], ["S6_indicators.py"], ["S6_indicators.py", "--gzip"],
                ["S8_corner_exponents.py"], ["S8_corner_exponents_check.py"]]


def steps(a):
    """List of (name, command, heavy) in the order of the module docstring."""
    py = sys.executable
    out = []
    if a.validate:
        for d in [a.core] + ([a.ml] if a.ml else []):
            out.append((f"validate {d}", [py, "-m", "cylscat.benchmark.validate", d], False))
    cmd = [py, os.path.join(HERE, "tables.py"), "--core", a.core, "--out", os.path.join(a.out, "tables.json")]
    out.append(("tables", cmd + (["--ml", a.ml] if a.ml else []), False))
    if a.measurements:
        for m in MEASUREMENTS:
            out.append(("measurement " + " ".join(m), ["nice", "-n", "10", py, os.path.join(MEAS, m[0])] + m[1:], True))
    if a.k2_reference:
        out.append(("k2 validation", [py, os.path.join(K2, "validate_quad.py")], True))
        out.append(("k2 reference runs", [py, os.path.join(K2, "run_reference.py"), "--run"], True))
        out.append(("k2 ka sensitivity", [py, os.path.join(K2, "ka_sensitivity.py"), "--all"], True))
    if a.figures:
        for f in FIGURES:
            out.append(("figure " + f, [py, os.path.join(FIG, f)], False, REQUIRES[f]))
    if a.baseline:
        b = os.path.abspath(a.baseline)
        out.append(("baseline data", ["nice", "-n", "10", py, os.path.join(MLB, "prepare_ygeo.py"), b], True))
        out.append(("baseline training", ["bash", os.path.join(MLB, "run.sh"), b], True))
        out.append(("baseline summary", [py, os.path.join(MLB, "summary.py")], False))
        out.append(("baseline B3 breakdown", [py, os.path.join(MLB, "b3_breakdown.py"), b], False))
        out.append(("baseline exclusion effect", [py, os.path.join(MLB, "exclusion_effect.py"), b], False))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default=os.environ.get("CYLSCAT_DATA", os.path.join(ROOT, "DATA")), help="root folder of the data record")
    ap.add_argument("--core", default=None, help="core-set folder (default DATA/v1.0)")
    ap.add_argument("--ml", default=None, help="ML-set folder (default DATA/ml_v1.0 when it exists)")
    ap.add_argument("--out", default=os.environ.get("CYLSCAT_ANALYSIS_OUT", os.path.join(HERE, "output")))
    ap.add_argument("--inputs", default=os.environ.get("CYLSCAT_ANALYSIS_INPUTS", os.path.join(HERE, "inputs")))
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--figures", action="store_true")
    ap.add_argument("--measurements", action="store_true")
    ap.add_argument("--k2-reference", dest="k2_reference", action="store_true")
    ap.add_argument("--baseline", metavar="FOLDER", default=None, help="working folder of the learned baseline (about 7.5 GB)")
    ap.add_argument("--dry-run", dest="dry_run", action="store_true")
    a = ap.parse_args(argv)
    a.core = a.core or os.path.join(a.data, "v1.0")
    if a.ml is None and os.path.isdir(os.path.join(a.data, "ml_v1.0")):
        a.ml = os.path.join(a.data, "ml_v1.0")
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src") + os.pathsep + os.environ.get("PYTHONPATH", ""),
               CYLSCAT_DATA=os.path.abspath(a.data), CYLSCAT_ANALYSIS_OUT=os.path.abspath(a.out),
               CYLSCAT_ANALYSIS_INPUTS=os.path.abspath(a.inputs))
    status, report = 0, []
    base = dict(D=a.data, O=a.out, I=a.inputs)
    for name, cmd, heavy, *req in steps(a):
        print(f"\n== {name}{' (heavy)' if heavy else ''}\n$ " + " ".join(cmd), flush=True)
        missing = [os.path.join(base[r[0]], r[2:]) for r in (req[0] if req else []) if not os.path.exists(os.path.join(base[r[0]], r[2:]))]
        if missing:
            print("   skipped, missing input: " + ", ".join(missing), flush=True)
            report.append((name, "skipped (missing input: " + ", ".join(os.path.basename(m) for m in missing) + ")"))
            continue
        if a.dry_run:
            report.append((name, "not run (dry run)"))
            continue
        rc = subprocess.call(cmd, env=env)
        report.append((name, "passed" if rc == 0 else f"exit code {rc}"))
        status |= rc != 0
    print("\nreproduce:")
    for name, r in report:
        print(f"  {name:45s} {r}")
    skipped = sum(1 for _, r in report if r.startswith("skipped"))
    print(("all steps that ran passed" if status == 0 else "a step failed (see above)") + (f"; {skipped} skipped for missing inputs" if skipped else ""))
    return 1 if status else 0


if __name__ == "__main__":
    sys.exit(main())
