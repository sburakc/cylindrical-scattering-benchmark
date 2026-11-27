"""Sweep and FREEZING of the quasi-resonance ka values of the cavity family (E, 12 shapes): 3 quasi-resonance ka values per shape, found by a ka sweep of κ(A) or of the
field amplitude inside the cavity. Output: `cylscat/benchmark/cavity_resonances.json` (the production driver `production/core.py --slice resonance` reads it).

Method:
  1. Indicator: rms amplitude of the TOTAL field at the 64 measurement points on the cavity axis (the schema's `cavity` set: from 5 % above the floor up to the mouth plane),
     E(ka) = sqrt(mean |u_i + u_s|²); incidence along the mouth normal (the wave comes from the direction the mouth faces; the schema's 'normal of the cavity mouth' angle). Incident wave amplitude 1.
     κ₁(A) (CFIE system matrix, LAPACK zgecon) is also recorded: diagnostic.
  2. Sweep: ka = 0.30 … 12.00, step 0.02 (586 points), TM and TE separately. The sweep uses 0.25 times the node rule (128 nodes per edge; N = 1 024 or 1 536):
     enough for the peak POSITION (check: at the selected ka values E is recomputed with 0.5 times the rule and the difference is written to the record).
  3. Peaks: local maxima of E(ka) (larger than their neighbours, prominence ≥ 2 % of the largest peak); the position is refined to ± 1e-4 by golden-section search and rounded to 3 decimals (`ka`).
     `--refine` refines the frozen peaks to ± 1e-7 and stores them with 6 decimals (`ka_peak`); version 1.0 was produced at `ka_peak`.
  4. Selection (3 ka values per shape; BOTH polarizations run at each ka: 12 × 3 × 2 = 72 cases):
       ka_1 = highest TE peak, ka_2 = highest TM peak, ka_3 = among the remaining peaks, the one with the largest ratio to the highest peak of its own polarization
       (distance to the selected ones ≥ 0.3). The polarization whose peak a ka is is stored in the `target` field; the other polarization at the same ka is an OFF-resonance check case.
  Not covered: resonances at ka > 12; the peak is NOT the real part of the complex resonance frequency (the indicator depends on the incidence direction and on the axis points);
  the frozen ka values are 'near the peak' values; the paper gives the method and the sweep curve.

Usage:  python -m cylscat.production.cavity_resonance [--workers 6]      (≈ 10 min; single process peak < 1 GB); with --refine: refine the frozen peaks (peak_refine)
"""
import os, sys, json, time
for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.append(ROOT)
K = 2 * np.pi
KA_START, KA_LAST, KA_STEP = 0.30, 12.00, 0.02
FACTOR_SCAN, FACTOR_CHECK = 0.25, 0.5
OUTPUT = os.path.join(ROOT, "cylscat", "benchmark", "cavity_resonances.json")


def indicator(name, ka, factor=FACTOR_SCAN):
    """Returns: dict(TM=(E, κ₁), TE=(E, κ₁)) for one ka."""
    from cylscat.benchmark.shapes import shape
    from cylscat.benchmark.schema import make_case, measurement_points
    from cylscat.engine.bie.geometry import geo_build, node_rule
    from cylscat.engine.bie.nystrom2d import Nystrom
    from cylscat.engine.verification.indicators import near_many, fold_select
    v = make_case(shape(name), ka, "TM")
    geo = geo_build(v["geometry"], ka / K, 16)
    N = node_rule(geo, K, factor)
    ny = Nystrom(geo, K, N, eta=K, pole=("TM", "TE"), store=False, block=256, threads=2)
    p0, p1 = np.asarray(v["cavity_axis"], float)
    phi0 = float(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))          # the wave comes from the direction the mouth faces
    pt, fr = measurement_points(v)
    X, Y = pt["cavity"]
    ui = np.exp(1j * K * (X * np.cos(phi0) + Y * np.sin(phi0)))
    out = {}
    for pol in ("TM", "TE"):
        dens = ny.solve(pol, [phi0])
        us = near_many(ny, pol, dens, X, Y, fold=fold_select(ny, fr["cavity"], upper=64))[:, 0]
        out[pol] = (float(np.sqrt(np.mean(np.abs(ui + us) ** 2))), ny.condition(pol))
    return out


def scan(name):
    t0 = time.time()
    kas = np.round(np.arange(KA_START, KA_LAST + 1e-9, KA_STEP), 4)
    E = {"TM": [], "TE": []}; KAPPA = {"TM": [], "TE": []}
    for ka in kas:
        g = indicator(name, float(ka))
        for pol in ("TM", "TE"):
            E[pol].append(g[pol][0]); KAPPA[pol].append(g[pol][1])
    peaks = {}
    for pol in ("TM", "TE"):
        e = np.array(E[pol])
        L = []
        for i in range(1, len(e) - 1):
            if e[i] > e[i - 1] and e[i] >= e[i + 1]:
                # prominence: height of the peak above the higher of the deepest valleys on its two sides (up to a higher peak)
                left = i
                while left > 0 and e[left - 1] <= e[i]:
                    left -= 1
                right = i
                while right < len(e) - 1 and e[right + 1] <= e[i]:
                    right += 1
                prom = e[i] - max(np.min(e[left:i + 1]), np.min(e[i:right + 1]))
                L.append([i, float(e[i]), float(prom)])
        largest = max((x[1] for x in L), default=0.0)
        L = [x for x in L if x[2] >= 0.02 * largest]
        fine = []
        for i, ei, prom in L:
            a, b = float(kas[i - 1]), float(kas[i + 1])       # golden section (searches the maximum)
            gr = (np.sqrt(5) - 1) / 2
            c, d = b - gr * (b - a), a + gr * (b - a)
            fc, fd = indicator(name, c)[pol][0], indicator(name, d)[pol][0]
            while b - a > 2e-4:
                if fc > fd:
                    b, d, fd = d, c, fc
                    c = b - gr * (b - a); fc = indicator(name, c)[pol][0]
                else:
                    a, c, fc = c, d, fd
                    d = a + gr * (b - a); fd = indicator(name, d)[pol][0]
            ka_t = round(0.5 * (a + b), 3)
            fine.append(dict(ka=ka_t, E=max(fc, fd), prominence=prom, ka_grid=float(kas[i])))
        peaks[pol] = fine
    # selection
    select = []
    for pol in ("TE", "TM"):
        if peaks[pol]:
            t = max(peaks[pol], key=lambda x: x["E"])
            select.append(dict(ka=t["ka"], target=pol, E=t["E"], prominence=t["prominence"], rank="highest"))
    candidate = []
    for pol in ("TE", "TM"):
        if peaks[pol]:
            largest = max(x["E"] for x in peaks[pol])
            candidate += [dict(ka=x["ka"], target=pol, E=x["E"], prominence=x["prominence"], ratio=x["E"] / largest) for x in peaks[pol]]
    candidate.sort(key=lambda x: -x["ratio"])
    for x in candidate:
        if len(select) >= 3:
            break
        if all(abs(x["ka"] - s["ka"]) >= 0.3 for s in select):
            select.append(dict(ka=x["ka"], target=x["target"], E=x["E"], prominence=x["prominence"], rank="largest remaining ratio"))
    select.sort(key=lambda s: s["ka"])
    # check: indicator with a finer discretization at the selected ka values
    for s in select:
        g2 = indicator(name, s["ka"], FACTOR_CHECK)
        s["E_check"] = g2[s["target"]][0]
        s["E_relative_diff"] = abs(g2[s["target"]][0] - indicator(name, s["ka"])[s["target"]][0]) / g2[s["target"]][0]
        s["kappa"] = g2[s["target"]][1]
        s["E_other"] = g2["TM" if s["target"] == "TE" else "TE"][0]
    return name, dict(selected=select, peaks=peaks, sweep=dict(ka=kas.tolist(), E_TM=E["TM"], E_TE=E["TE"], kappa_TM=KAPPA["TM"], kappa_TE=KAPPA["TE"]),
                    time_s=time.time() - t0)


def peak_refine(x):
    """Refines the peak position around a selected ka (± 0.002) to ± 1e-7 with a finer discretization (0.5 times the rule). In high-Q (necked) cavities
    the peak is narrower than 0.001: a ka rounded to 3 decimals lies on the FLANK of the peak. Returns: (name, index, ka_peak (6 decimals), E_peak, half-width estimate)."""
    name, i, ka0, pol = x
    f = lambda ka: indicator(name, ka, FACTOR_CHECK)[pol][0]
    a, b = ka0 - 0.002, ka0 + 0.002
    gr = (np.sqrt(5) - 1) / 2
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd = f(c), f(d)
    while b - a > 2e-7:
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a); fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a); fd = f(d)
    kt = round(0.5 * (a + b), 6)
    Et = f(kt)
    # half width: distance at which E = E_peak / sqrt(2) (bisection, outward at most 0.05)
    lo, hi = 0.0, 1e-6
    while f(kt + hi) > Et / np.sqrt(2) and hi < 0.05:
        lo, hi = hi, hi * 4
    for _ in range(12):
        m = 0.5 * (lo + hi)
        if f(kt + m) > Et / np.sqrt(2):
            lo = m
        else:
            hi = m
    return name, i, kt, float(Et), float(0.5 * (lo + hi))


if __name__ == "__main__":
    from multiprocessing import Pool
    if "--refine" in sys.argv:
        from cylscat.benchmark import strictjson
        J = json.load(open(OUTPUT, encoding="utf-8"))
        jobs = [(name, i, s["ka"], s["target"]) for name, r in J["shapes"].items() for i, s in enumerate(r["selected"])]
        with Pool(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 6) as pool:
            for name, i, kt, Et, yg in pool.imap_unordered(peak_refine, jobs):
                s = J["shapes"][name]["selected"][i]
                s.update(ka_peak=kt, E_peak=Et, half_width=yg, Q_estimate=kt / (2 * yg))
                print(f"{name} ka = {s['ka']:.3f} ({s['target']}): peak {kt:.6f}, E_peak = {Et:.2f}, E(ka) = {s['E_check']:.2f}, half width {yg:.1e}, Q ≈ {kt / (2 * yg):.0f}", flush=True)
        J["ka_peak"] = {name: [s["ka_peak"] for s in r["selected"]] for name, r in J["shapes"].items()}
        J["method"]["ka_peak"] = "± 0.002 around the selected ka, golden-section search with 0.5 times the discretization of the rule, ± 1e-7; 6 decimals (used in the production of version 1.0). `ka` = 3 decimals."
        strictjson.dump(J, open(OUTPUT, "w", encoding="utf-8"), indent=1)
        sys.exit(0)
    from cylscat.benchmark.shapes import CAVITIES
    from cylscat.benchmark import strictjson
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 6
    t0 = time.time()
    R = {}
    with Pool(workers) as pool:
        for name, r in pool.imap_unordered(scan, list(CAVITIES)):
            R[name] = r
            print(f"{name}: " + ", ".join(f"ka = {s['ka']:.3f} ({s['target']}, E = {s['E']:.2f}, other {s['E_other']:.2f}, κ₁ = {s['kappa']:.1e}, Δ = {s['E_relative_diff']:.1e})" for s in r["selected"])
                  + f"; peaks TM {len(r['peaks']['TM'])}, TE {len(r['peaks']['TE'])}; {r['time_s']:.0f} s", flush=True)
    R = {name: R[name] for name in CAVITIES}
    strictjson.dump(dict(version="cavity-resonance-v1", date=time.strftime("%Y-%m-%d"), method=dict(indicator="rms amplitude of the total field at 64 points on the cavity axis; incidence along the normal of the mouth",
                    ka=[KA_START, KA_LAST, KA_STEP], factor_scan=FACTOR_SCAN, factor_check=FACTOR_CHECK, selection="TE highest, TM highest, largest remaining ratio; spacing ≥ 0.3"),
                    ka={name: [s["ka"] for s in R[name]["selected"]] for name in R}, shapes=R), open(OUTPUT, "w", encoding="utf-8"), indent=1)
    print(f"written {OUTPUT}; {time.time() - t0:.0f} s")
