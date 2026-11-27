"""Tier 2 floor: SENSITIVITY of the solution to ka (physical condition number) against the systematic deviation of double precision.

Question. The "systematic deviation" measured against the quadruple reference (1e-13 … 8e-12 in cornered TE, 1e-11 … 3e-10 at the neck resonances) has
these properties: it does not change with N or with η (δ_s and δ_η see it in part), it does not change with a rotation of the geometry, it depends strongly
on the incidence direction, and it grows at resonance. All of them agree with a single cause [hypothesis under test]: the double-precision computation
solves the problem with parameters SHIFTED at the ε level (a = fl(ka / K), the products k |x − y|, the kernel functions). The shift is the same for every
discretization; its effect is as large as the sensitivity of the solution to the parameter:

        deviation  ≈  c · ε · C_k ,      C_k = ‖∂F / ∂ ln(ka)‖ / ‖F‖      (dimensionless; ≈ quality factor at resonance)

This script measures C_k with the engine ITSELF (double precision): central difference of the solutions at ka (1 ± τ), column by column at the eight
incidences of `far_8`. The quadruple code is not used. It then compares C_k column by column with the deviation measured for the record (quadruple
reference: INPUTS/quad_reference_columns.json, `e8`): if c = deviation / (ε C_k) is about constant from case to case and from column to column, the
hypothesis holds; otherwise it does not.

Output: OUT/k2_reference/ka_sensitivity.json.   Usage: python ka_sensitivity.py SHAPE KA POL [--tau 1e-9] [--threads 4]
                                                 python ka_sensitivity.py --all [--threads 3]   (resonance slice + fully tested cases; those not yet in the output)
Memory: one matrix of the engine (≤ 3 GB for N ≤ 6200). The engine is NOT changed.
"""
import os
import sys
import json
import time
import resource
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, HERE)
OUTPUT = os.path.join(os.environ.get("CYLSCAT_ANALYSIS_OUT", os.path.join(ROOT, "analysis", "output")), "k2_reference", "ka_sensitivity.json")
EPS = float(np.finfo(float).eps)


def run(name, ka, pol, tau=1e-9, threads=4, write=print):
    import run_reference as KS
    import quad_nystrom as Q
    t0 = time.time()
    S_ = KS.records()
    if (name, float(ka), pol) not in S_:                                # resonance slice: ka_peak has 7 digits; take the nearest record
        ka = min((k[1] for k in S_ if k[0] == name and k[2] == pol), key=lambda q: abs(q - float(ka)))
    s = S_[(name, float(ka), pol)]
    v = KS._read(s)
    nys = s["solvers"]["nystrom"]; N, nk = nys["N"], nys["n_edge"]
    geo = v["case"]["geometry"]; phi8 = v["phi8"]; phi0_8 = v["phi0_8"]
    KS.flag_wait(write)
    F = {}
    for et, kk in (("0", float(ka)), ("+", float(ka) * (1 + tau)), ("-", float(ka) * (1 - tau)), ("++", float(ka) * (1 + 10 * tau))):
        ny = Q.engine_nystrom(geo, kk, pol, N, nk, eta_fold=1.0, p=16, threads=threads, block=128)
        F[et] = ny.far(pol, ny.solve(pol, phi0_8), phi8)
        del ny
    n0 = np.linalg.norm(F["0"], axis=0)
    # consistency with the stored far field (same engine, same level): recomputation against the v1.0 record (must agree at rounding level)
    rerun = float((np.linalg.norm(F["0"] - v["F8"], axis=0) / n0).max())
    Ck = np.linalg.norm(F["+"] - F["-"], axis=0) / n0 / (2 * tau)             # central difference
    Ck_one = np.linalg.norm(F["+"] - F["0"], axis=0) / n0 / tau               # one-sided (linearity check)
    Ck_10 = np.linalg.norm(F["++"] - F["0"], axis=0) / n0 / (10 * tau)        # 10 τ (linearity check)
    # deviation measured in the same columns (quadruple reference)
    e8 = None
    path_s = os.path.join(os.environ.get("CYLSCAT_ANALYSIS_INPUTS", os.path.join(ROOT, "analysis", "inputs")), "quad_reference_columns.json")
    if os.path.exists(path_s):
        for x in json.load(open(path_s)):
            if x["shape"] == name and x["ka"] == float(ka) and x["pol"] == pol:
                e8 = np.array(x["e8"])
    B = KS.finished().get((name, float(ka), pol)) or {}
    dlt = s["delta"]
    out = dict(shape=name, family=s["family"], ka=float(ka), pol=pol, tier=s["tier"], N=int(N), tau=tau, kappa_eps=nys["kappa"] * EPS,
               incidence_deg=[float(np.degrees(q)) for q in phi0_8], C_k=[float(q) for q in Ck], C_k_one_sided=[float(q) for q in Ck_one], C_k_10tau=[float(q) for q in Ck_10],
               C_k_max=float(Ck.max()), C_k_median=float(np.median(Ck)), eps_C_k_max=float(EPS * Ck.max()),
               linearity=float(np.abs(Ck_10 / Ck - 1).max()), rerun_diff=rerun,
               m_far=max(dlt["self"]["far"], dlt["eta"]["far"]), e8=(None if e8 is None else [float(q) for q in e8]),
               rounding_far_8=(B.get("rounding") or {}).get("far_8"), true_far_8=(B.get("true") or {}).get("far_8"),
               ratio_column=(None if e8 is None else [float(q) for q in e8 / (EPS * Ck)]),
               time_s=time.time() - t0, peak_GB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30, date=time.strftime("%Y-%m-%dT%H:%M:%S"))
    write(f"  {name} ka = {ka:g} {pol} ({s['tier']}), N = {N}: C_k largest {Ck.max():.3g} (median {np.median(Ck):.3g}); ε C_k = {EPS * Ck.max():.2e}; "
          f"linearity (10 τ against τ) {out['linearity']:.1e}; recomputation against record {rerun:.1e}; {out['time_s']:.0f} s, peak {out['peak_GB']:.1f} GB")
    if e8 is not None:
        r = e8 / (EPS * Ck)
        write("    incidence (°)       : " + " ".join(f"{np.degrees(q):8.1f}" for q in phi0_8))
        write("    C_k                 : " + " ".join(f"{q:8.2e}" for q in Ck))
        write("    measured deviation e8: " + " ".join(f"{q:8.2e}" for q in e8))
        write("    e8 / (ε C_k)        : " + " ".join(f"{q:8.2f}" for q in r) + f"    (smallest {r.min():.2f}, largest {r.max():.2f}; in the worst column {e8.max() / (EPS * Ck[int(np.argmax(e8))]):.2f})")
    return out


def run_all(nt=3, write=print):
    """Resonance slice of v1.0 (72 cases) + all fully tested cases; those not yet in the output, from small N to large. The JSON is written after each case."""
    import run_reference as KS
    K = KS.records()
    A = {k for k, s in K.items() if s.get("slice") == "resonance"} | {k for k in KS.finished() if k in K}
    for name, ka, pol in sorted(A, key=lambda k: (K[k]["solvers"]["nystrom"]["N"], k)):
        T = json.load(open(OUTPUT)) if os.path.exists(OUTPUT) else []
        if any(x["shape"] == name and x["ka"] == ka and x["pol"] == pol for x in T):
            continue
        write(f"[{time.strftime('%H:%M:%S')}] sensitivity: {name} ka = {ka!r} {pol}")
        r = run(name, ka, pol, threads=nt, write=write)
        T = json.load(open(OUTPUT)) if os.path.exists(OUTPUT) else []
        T = [x for x in T if not (x["shape"] == name and x["ka"] == r["ka"] and x["pol"] == pol)] + [r]
        json.dump(T, open(OUTPUT + ".y", "w"), indent=1, ensure_ascii=False); os.replace(OUTPUT + ".y", OUTPUT)


if __name__ == "__main__":
    a = sys.argv[1:]
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    if a and a[0] == "--all":
        run_all(nt=(int(a[a.index("--threads") + 1]) if "--threads" in a else 3), write=lambda *q: print(*q, flush=True))
        sys.exit(0)
    name, ka, pol = a[0], float(a[1]), a[2]
    tau = float(a[a.index("--tau") + 1]) if "--tau" in a else 1e-9
    nt = int(a[a.index("--threads") + 1]) if "--threads" in a else 4
    print(f"[{time.strftime('%H:%M:%S')}] sensitivity: {name} ka = {ka:g} {pol}", flush=True)
    r = run(name, ka, pol, tau=tau, threads=nt, write=lambda *q: print(*q, flush=True))
    T = json.load(open(OUTPUT)) if os.path.exists(OUTPUT) else []
    T = [x for x in T if not (x["shape"] == name and x["ka"] == r["ka"] and x["pol"] == pol)] + [r]
    json.dump(T, open(OUTPUT, "w"), indent=1, ensure_ascii=False)
    print("→", os.path.relpath(OUTPUT, ROOT), flush=True)
