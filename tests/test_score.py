"""Unit test of `cylscat.score` on stored cases of the benchmark.

    python tests/test_score.py tests/output/cpu_test.h5   (after `python tests/cpu_test.py`; no download needed)
    python tests/test_score.py [DATA_FOLDER]              (default: DATA/v1.0; any folder with A_ka1.h5 of the core set)

The argument is one HDF5 file or a data folder (then its file A_ka1.h5: the two circle cases, TM and TE, ka = 1).
Checks 0 need no data. Checks 1 to 6 run on every case of the file (check 4 on the circle only):
  0. the measures: a NaN or Inf in the solution gives the error inf, a row that is not finite in the reference is left out;
  1. the stored reference itself scores 0 in every field and passes;
  2. a copy with relative complex Gaussian noise of level s scores within 1 % of the expected error
     (the expected error is the relative L2 norm of the noise actually added);
  3. time convention: the complex conjugate scores 0 with time_convention="-iwt" and does not pass with the default;
  4. an independent solution: the exact series of the circle (double precision, `engine.exact.circle.exact_circle`) given as functions
     of the angles and of the points scores at the level of the stored Tier 0 bar (far field, near field);
  5. wrong shapes and unknown collections raise ValueError; the command line writes the expected inputs and scores a file;
  6. a copy of the stored reference with one NaN (far-field matrix, 1440 x 8 patterns, near field, current) does not pass.
Exit code 0 when all checks pass.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "src")))
from cylscat.score import score_case, case_points, _read, rel_l2, rel_l2_columns, _worst   # noqa: E402
from cylscat.engine.exact.circle import exact_circle                          # noqa: E402

FAIL = []


def check(name, cond, info=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name} {info}")
    if not cond:
        FAIL.append(name)


def _one_nan(x, row=0):
    y = np.array(x, complex)
    y[row, 0] = np.nan
    return y


def noisy(x, s, rng):
    n = s * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape)) / np.sqrt(2) * np.abs(x)
    return x + n, float(np.linalg.norm(n) / np.linalg.norm(x))


def measures():
    """Checks 0: no data needed."""
    rng = np.random.default_rng(1)
    B = rng.standard_normal((50, 4)) + 1j * rng.standard_normal((50, 4))
    A = B.copy(); A[7, 2] = np.nan
    check("0 NaN in the solution: column error inf", rel_l2_columns(A, B)[0] == np.inf)
    A[7, 2] = np.inf
    check("0 Inf in the solution: column error inf", rel_l2_columns(A, B)[0] == np.inf)
    check("0 NaN in the solution: matrix error inf", rel_l2(A, B) == np.inf)
    Bn = B.copy(); Bn[3, :] = np.nan
    e, _, dropped = rel_l2_columns(B, Bn)
    check("0 row not finite in the reference is left out", e == 0.0 and dropped == 1, f"(error {e}, rows left out {dropped})")
    check("0 worst of the parts with a NaN is inf", _worst([1e-9, np.nan]) == np.inf and _worst([np.nan, 1e-9]) == np.inf)


def main(data):
    import h5py
    measures()
    path = data if os.path.isfile(data) else os.path.join(data, "A_ka1.h5")
    with h5py.File(path, "r") as f:
        ids = sorted(f.keys())
    rng = np.random.default_rng(20261127)
    for cid in ids:
        R = _read(cid, path)
        print(f"{cid}: {R['shape']} ka = {R['ka']:g} {R['polarization']} ({R['tier']})")
        far = {"F": R["far"]["F"], "F_8": R["far"]["F_8"]}
        near = {k: v["us"] for k, v in R["near"]["sets"].items()}
        cur = R["current"]["density"]
        r = score_case(cid, far=far, near=near, current=cur, data=path)
        check("1 reference scores 0", all(r[k]["error"] == 0.0 and r[k]["pass"] for k in ("far", "near", "current")))
        for s in (1e-3, 1e-7):
            Fn, e = noisy(R["far"]["F"], s, rng)
            got = score_case(cid, far=Fn, data=path)["far"]["error"]
            check(f"2 noisy far field s = {s:g}", abs(got / e - 1) < 0.01, f"(error {got:.4e}, expected {e:.4e})")
        Fn8, _ = noisy(R["far"]["F_8"], 1e-5, rng)
        col = np.max(np.linalg.norm(Fn8 - R["far"]["F_8"], axis=0) / np.linalg.norm(R["far"]["F_8"], axis=0))
        got = score_case(cid, far={"F_8": Fn8}, data=path)["far"]["error"]
        check("2 noisy 1440 x 8 patterns (largest column)", abs(got / col - 1) < 0.01, f"(error {got:.4e}, expected {col:.4e})")
        cn, _ = noisy(cur, 1e-4, rng)
        rows = R["current"]["mask"] if R["current"]["measure"] == "outside_corners" else np.ones(len(cur), bool)   # nodes of the stored measure
        w = R["current"]["weight"][rows]
        exp_c = np.max(np.sqrt(np.sum(w[:, None] * np.abs(cn[rows] - cur[rows]) ** 2, 0) / np.sum(w[:, None] * np.abs(cur[rows]) ** 2, 0)))
        got = score_case(cid, current=cn, data=path)["current"]["error"]
        check("2 noisy current (L2(ds), largest column)", abs(got / exp_c - 1) < 0.01, f"(error {got:.4e}, expected {exp_c:.4e})")
        rc = score_case(cid, far=np.conj(R["far"]["F"]), near={k: np.conj(v) for k, v in near.items()}, current=np.conj(cur), data=path,
                        time_convention="-iwt")
        rd = score_case(cid, far=np.conj(R["far"]["F"]), data=path)
        check("3 conjugate with -iwt scores 0", all(rc[k]["error"] == 0.0 for k in ("far", "near", "current")))
        check("3 conjugate with +jwt fails", not rd["far"]["pass"], f"(error {rd['far']['error']:.3g})")
        for label, kw in (("far-field matrix", dict(far={"F": _one_nan(R["far"]["F"]), "F_8": R["far"]["F_8"]})),
                          ("1440 x 8 patterns", dict(far={"F": R["far"]["F"], "F_8": _one_nan(R["far"]["F_8"])})),
                          ("near field", dict(near={k: (_one_nan(v) if k == "ring" else v) for k, v in near.items()})),
                          ("current", dict(current=_one_nan(cur, row=int(np.flatnonzero(R["current"]["mask"])[0]))))):
            r6 = score_case(cid, data=path, **kw)
            fld = next(iter(kw))
            check(f"6 one NaN in the {label} does not pass", (not r6[fld]["pass"]) and r6[fld]["error"] == np.inf, f"(error {r6[fld]['error']})")
        ka, pol = R["ka"], R["polarization"]
        if R["shape"] != "circle":
            continue

        def f_exact(phi, phi0):
            return np.stack([exact_circle(ka, pol, p0, phi=phi)["f"] for p0 in phi0], axis=1)

        def us_exact(x, y, phi0):
            rho, ph = np.hypot(x, y), np.arctan2(y, x)
            return np.stack([exact_circle(ka, pol, p0, rho_k=2 * np.pi * rho, phi_rho=ph)["us"] for p0 in phi0], axis=1)

        re = score_case(cid, far=f_exact, near=us_exact, data=path)
        with h5py.File(path, "r") as f:
            de_far = float(f[cid]["verification"].attrs["delta_exact_far"]); de_near = float(f[cid]["verification"].attrs["delta_exact_near"])
        check("4 exact series (double precision) as the solution: far field passes at the Tier 0 level", re["far"]["error"] < 1e-12,
              f"(error {re['far']['error']:.2e}, stored bar {re['far']['bar']:.2e}, stored delta_exact_far {de_far:.2e})")
        check("4 exact series: near field passes at the Tier 0 level", re["near"]["error"] < 1e-12,
              f"(error {re['near']['error']:.2e}, stored bar {re['near']['bar']:.2e}, stored delta_exact_near {de_near:.2e})")
        for bad in (dict(far=np.zeros((3, 3))), dict(near={"nowhere": near["ring"]}), dict(current=cur[:5])):
            try:
                score_case(cid, data=path, **bad)
                check(f"5 bad input {list(bad)} raises", False)
            except ValueError:
                check(f"5 bad input {list(bad)} raises ValueError", True)
    with tempfile.TemporaryDirectory() as tmp:
        cid = ids[0]
        env = dict(os.environ, PYTHONPATH=os.path.abspath(os.path.join(HERE, "..", "src")))
        p = subprocess.run([sys.executable, "-m", "cylscat.score", cid, "--data", path, "--points", os.path.join(tmp, "p.npz")], env=env,
                           capture_output=True, text=True)
        P = np.load(os.path.join(tmp, "p.npz"))
        check("5 command line --points", p.returncode == 0 and "far_phi" in P.files and "current_node_xy" in P.files)
        R = _read(cid, path)
        np.savez(os.path.join(tmp, "far.npz"), F=R["far"]["F"], F_8=R["far"]["F_8"])
        p = subprocess.run([sys.executable, "-m", "cylscat.score", cid, "--data", path, "--far", os.path.join(tmp, "far.npz"),
                            "--json", os.path.join(tmp, "r.json")], env=env, capture_output=True, text=True)
        check("5 command line scores a file (exit 0, PASS)", p.returncode == 0 and "PASS" in p.stdout, p.stdout.strip().splitlines()[-1] if p.stdout else p.stderr[-200:])
    print(f"test_score: {'ALL PASSED' if not FAIL else 'FAILED: ' + ', '.join(FAIL)}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.path.join("DATA", "v1.0")))
