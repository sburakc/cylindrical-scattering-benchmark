"""S8 measurement: corner exponent of the surface densities of the core set v1.0 (HDF5 `current` groups), refitted in SIX fixed rho/lambda intervals.

Expected exponent (notation of Umul, Opt. Express 13, 216 (2005), Eq. (19): E_z ~ sum J_{m/n}(k rho) sin(m phi/n) sin(m phi0/n), n = psi/pi):
  TM  psi_s = du/dn ~ rho^{1/n - 1};  TE  u - u(corner) ~ rho^{min(1/n, 2)};  TE, shape + incidence symmetric about the bisector of the
  corner: rho^{min(2/n, 2)}.
Method as in `cylscat.engine.verification.corners` (log-log line per half edge x incidence angle, >= 6 nodes, all reliable), differences:
  - the data are read from HDF5 (the solver is not rerun) and 32 incidence angles are used (the check of the record uses 8 angles:
    an independent set of incidences);
  - the band does not slide: six FIXED intervals, rho/lambda in [1e-16, 1e-13), [1e-13, 1e-10), [1e-10, 1e-7), [1e-7, 1e-5), [1e-5, 1e-3),
    [1e-3, 1e-2); an interval is used at a corner only if its upper end is <= 0.1 * (shorter adjacent edge) (local wedge region).
  - in addition the solver's own function (`corner_exponent`, sliding band) is called again on the same HDF5 data with 32 angles and
    compared with the 8-angle result of the record.
The node -> corner map is rebuilt from the geometry class and checked bit by bit against `rho_corner` in the HDF5 file.

Output: FIG/S8_corner_exponents_measurement.json.gz (rows per corner + sample curves; gzip, mtime = 0).   Usage: nice -n 10 python S8_corner_exponents.py
"""
import os, sys, json, glob, time
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "2")
import numpy as np
import h5py

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.append(os.path.join(ROOT, "src"))
from cylscat.engine.bie.geometry import geo_build, corner_info
from cylscat.engine.verification.corners import node_map, corner_exponent, BASE_TM, BASE_TE, MIN_NODE

V10 = os.path.join(os.environ.get("CYLSCAT_DATA", os.path.join(ROOT, "DATA")), "v1.0")
OUTPUT = os.path.join(os.environ.get("CYLSCAT_ANALYSIS_OUT", os.path.join(ROOT, "analysis", "output")), "figures", "S8_corner_exponents_measurement.json.gz")
K = 2 * np.pi
INTERVALS = [(1e-16, 1e-13), (1e-13, 1e-10), (1e-10, 1e-7), (1e-7, 1e-5), (1e-5, 1e-3), (1e-3, 1e-2)]
EDGE_RATIO = 0.1
FEM_FIRST = 2                 # first interval where the FEM trace is fitted: [1e-10, 1e-7) and beyond (smallest element of the hp refinement about 0.3 lambda * 0.125^8 = 2e-8 lambda)
SAMPLES = [("triangle_20", 10.0, "TM"), ("square", 10.0, "TM"), ("hexagon", 10.0, "TM"), ("L", 10.0, "TM"), ("arrow_300", 20.0, "TM"), ("arrow_240", 10.0, "TM"),
           ("triangle_20", 10.0, "TE"), ("square", 10.0, "TE"), ("hexagon", 10.0, "TE")]


def slopes(lr, lv):
    """Least-squares slope column by column. lr (m,), lv (m, s)."""
    x = lr - lr.mean()
    return (x[:, None] * (lv - lv.mean(0)[None])).sum(0) / (x * x).sum()


def process_case(r, g):
    pol = r["polarization"]; ka = r["ka"]; a = ka / K
    V1 = g["geometry/vertices"][...]
    N = int(r["solvers"]["nystrom"]["N"])
    geo = geo_build(dict(kind="polygon", vertices=V1.tolist()), a, r["solvers"]["nystrom"]["p"])
    geo.n_edge = np.asarray(r["solvers"]["nystrom"]["n_edge"], int)
    assert int(geo.n_edge.sum()) == N, (geo.n_edge.sum(), N)
    d = geo.node(N)
    rho = np.hypot(d["ox"], d["oy"])
    rho_h5 = g["current/rho_corner"][...]
    match_diff = float(np.max(np.abs(rho - rho_h5) / rho_h5))
    speed = g["current/speed"][...]
    dens = g["current/solved"][...] if pol == "TM" else g["current/density"][...]          # SOLVED form (TM: psi|x'|, TE: u)
    phi0 = g["current/phi0_32"][...]
    anchor, edge, side = node_map(geo, N)
    fem = g["current/fem_trace_8"][...] if "fem_trace_8" in g["current"] else None           # boundary trace of the FEM total field, in the solved form (TM: du/dn*|x'|, TE: u)
    nys8 = g["current/nystrom_solved_8"][...] if fem is not None else None
    V = geo.V; M = geo.M
    ci = corner_info(V)
    edge_fr = np.hypot(*(np.roll(V, -1, axis=0) - V).T)
    short = np.minimum(np.roll(edge_fr, 1), edge_fr)                                  # shorter edge adjacent to corner c (lambda)
    large = np.max(np.abs(dens), axis=0)
    # the solver's own function, with 32 angles (sliding band)
    try:
        ku32 = corner_exponent(geo, N, dens, speed, rho, pol, phi0)
    except Exception as e:
        ku32 = dict(error=repr(e)[:200], corners=[{} for _ in range(M)])
    record8 = {c["vertices"]: c for c in r["corner_exponent"]["corners"]}
    lines = []
    for c in range(M):
        n = float(ci["n"][c])
        expv = (1.0 / n - 1.0) if pol == "TM" else min(1.0 / n, 2.0)
        info = bool(pol == "TE" and n < 1.0 - 1e-9)
        e1 = V[(c - 1) % M] - V[c]; e2 = V[(c + 1) % M] - V[c]
        b = e1 / np.hypot(*e1) + e2 / np.hypot(*e2); b = b / np.hypot(*b)
        W = V - V[c]; Wy = 2 * np.outer(W @ b, b) - W
        symmetric = bool(all(np.min(np.hypot(*(W - w).T)) < 1e-9 * np.max(np.hypot(*W.T)) for w in Wy))
        angle = np.degrees(np.arccos(np.minimum(1.0, np.abs(b[0] * np.cos(phi0) + b[1] * np.sin(phi0)))))
        sym_col = (angle < 0.01) if (pol == "TE" and symmetric) else np.zeros(len(phi0), bool)
        iv = []
        for (ra, rb) in INTERVALS:
            E, Es, nd = [], [], []
            if rb <= EDGE_RATIO * short[c] * (1 + 1e-12):
                for y_ in (0, 1):
                    idx = np.nonzero((anchor == c) & (side == y_))[0]
                    idx = idx[np.argsort(rho[idx])]
                    rr = rho[idx]
                    m = (rr >= ra) & (rr < rb)
                    if m.sum() < MIN_NODE:
                        continue
                    Y = dens[idx]
                    if pol == "TM":
                        mag = np.abs(Y[m]) / speed[idx][m, None]
                        rel = np.abs(Y[m]) >= BASE_TM * large[None, :]
                    else:
                        u0 = Y[0]
                        mag = np.abs(Y[m] - u0[None, :])
                        rel = mag >= BASE_TE * np.maximum(np.abs(u0), 1e-300)[None, :]
                    good = np.all(rel & (mag > 0), axis=0)
                    if not good.any():
                        continue
                    e = slopes(np.log(rr[m]), np.log(mag[:, good]))
                    ss = sym_col[good]
                    E += list(e[~ss]); Es += list(e[ss]); nd.append(int(m.sum()))
            o = dict(curve=len(E))
            if E:
                E = np.array(E)
                o.update(slope_median=float(np.median(E)), deviation_median=float(np.median(np.abs(E - expv))), deviation_max=float(np.max(np.abs(E - expv))),
                         node=int(np.median(nd)))
            if Es:
                Es = np.array(Es); bs = min(2.0 / n, 2.0)
                o.update(sim_curve=len(Es), sim_slope_median=float(np.median(Es)), sim_deviation_median=float(np.median(np.abs(Es - bs))))
            iv.append(o)
        # ---- second solver: exponent of the FEM boundary trace, at the SAME nodes and in the SAME interval as Nystrom's (8 incidence angles; only the outer intervals resolved by FEM)
        fem_iv = None
        if fem is not None:
            fem_iv = []
            for (ra, rb) in INTERVALS[FEM_FIRST:]:
                o = dict(curve=0)
                if rb <= EDGE_RATIO * short[c] * (1 + 1e-12):
                    Ef, En = [], []
                    for y_ in (0, 1):
                        idx = np.nonzero((anchor == c) & (side == y_))[0]
                        idx = idx[np.argsort(rho[idx])]
                        rr = rho[idx]
                        m = (rr >= ra) & (rr < rb)
                        if m.sum() < MIN_NODE:
                            continue
                        Yf, Yn = fem[idx], nys8[idx]
                        if pol == "TM":
                            bf = np.abs(Yf[m]) / speed[idx][m, None]; bn = np.abs(Yn[m]) / speed[idx][m, None]
                            good = np.all(np.isfinite(bf) & (bf > 0) & (np.abs(Yn[m]) >= BASE_TM * np.max(np.abs(nys8), axis=0)[None, :]), axis=0)
                        else:
                            finite = np.nonzero(np.all(np.isfinite(Yf), axis=1))[0]
                            if len(finite) == 0:
                                continue
                            f0 = Yf[finite[0]]                                   # the OWN corner value of FEM (node nearest to the corner found in the mesh)
                            bf = np.abs(Yf[m] - f0[None, :]); bn = np.abs(Yn[m] - Yn[0][None, :])
                            good = np.all(np.isfinite(bf) & (bf > 0) & (bn >= BASE_TE * np.abs(Yn[0])[None, :]), axis=0) & (rr[finite[0]] < 0.01 * ra)
                        if not good.any():
                            continue
                        lr = np.log(rr[m])
                        Ef += list(slopes(lr, np.log(bf[:, good]))); En += list(slopes(lr, np.log(bn[:, good])))
                    if Ef:
                        Ef = np.array(Ef); En = np.array(En)
                        o = dict(curve=len(Ef), fem_slope_median=float(np.median(Ef)), nys_slope_median=float(np.median(En)),
                                 diff_median=float(np.median(np.abs(Ef - En))), diff_max=float(np.max(np.abs(Ef - En))),
                                 fem_deviation_median=float(np.median(np.abs(Ef - expv))))
                fem_iv.append(o)
        k32 = ku32["corners"][c] if c < len(ku32["corners"]) else {}
        k8 = record8.get(c, {})
        lines.append(dict(shape=r["shape"], family=r["family"], ka=ka, pol=pol, vertices=c, interior_angle=float(ci["interior_angle_deg"][c]), psi=float(360.0 - ci["interior_angle_deg"][c]),
                          n=n, expected=expv, info=info, symmetric=symmetric, short_edge=float(short[c]), interval=iv, fem=fem_iv,
                          sliding32=({k: k32.get(k) for k in ("slope_median", "deviation_median", "band_start", "curve", "symmetric_deviation", "symmetric_slope_median")} if k32 else None),
                          record8={k: k8.get(k) for k in ("slope_median", "deviation_median", "band_start", "curve", "symmetric_deviation")}))
    return lines, match_diff, (geo, d, rho, speed, dens, phi0, anchor, side, ci)


def sample_curve(r, package, corners=None):
    """For panel (a) of the figure: at selected corners, on the half edge LEAVING the corner, in the incidence column of largest amplitude, |magnitude| vs rho."""
    geo, d, rho, speed, dens, phi0, anchor, side, ci = package
    pol = r["polarization"]
    out = []
    inner = np.round(ci["interior_angle_deg"], 6)
    seen = set()
    large = np.max(np.abs(dens), axis=0)
    for c in range(geo.M):
        if inner[c] in seen:
            continue
        seen.add(inner[c])
        idx = np.nonzero((anchor == c) & (side == 0))[0]
        idx = idx[np.argsort(rho[idx])]
        n = float(ci["n"][c])
        Y = dens[idx]
        j = 1                                                       # fixed column (phi0_32[1]): not chosen from the result
        if pol == "TM":
            mag = np.abs(Y[:, j]) / speed[idx]
            rel = np.abs(Y[:, j]) >= BASE_TM * large[j]
        else:
            mag = np.abs(Y[:, j] - Y[0, j])
            rel = mag >= BASE_TE * abs(Y[0, j])
        out.append(dict(shape=r["shape"], ka=r["ka"], pol=pol, vertices=c, interior_angle=float(inner[c]), n=n, phi0=float(phi0[j]),
                        rho=rho[idx].tolist(), magnitude=mag.tolist(), reliable=rel.astype(int).tolist()))
    return out


if __name__ == "__main__":
    t0 = time.time()
    sid = {}
    for f in sorted(glob.glob(os.path.join(V10, "*.h5"))):
        with h5py.File(f, "r") as h:
            for k in h.keys():
                sid[k] = f
    L = [json.loads(s) for s in open(os.path.join(V10, "cases.jsonl"))]
    L = [r for r in L if r.get("corner_exponent")]
    L.sort(key=lambda r: sid[r["case_id"]])
    lines, samples_, match = [], [], 0.0
    open_files = {}
    for i, r in enumerate(L):
        f = sid[r["case_id"]]
        if f not in open_files:
            for h in open_files.values():
                h.close()
            open_files = {f: h5py.File(f, "r")}
        g = open_files[f][r["case_id"]]
        s, ef, package = process_case(r, g)
        lines += s
        match = max(match, ef)
        if (r["shape"], r["ka"], r["polarization"]) in SAMPLES:
            samples_ += sample_curve(r, package)
        if i % 100 == 0:
            print(f"{i:5d}/{len(L)}  {r['shape']:12s} ka={r['ka']:<8g} {r['polarization']}  ({time.time() - t0:.0f} s)", flush=True)
    for h in open_files.values():
        h.close()
    out = dict(description="S8 measurement: corner exponent from the v1.0 current groups, six fixed intervals + sliding band of the solver (32 angles) + value of the record (8 angles)",
               data="DATA/v1.0", case=len(L), corner_line=len(lines), interval=INTERVALS, edge_ratio=EDGE_RATIO, fem_first_range=FEM_FIRST,
               match_diff_max=match, base_TM=BASE_TM, base_TE=BASE_TE, min_node=MIN_NODE,
               date=time.strftime("%F %T"), time_s=time.time() - t0, lines=lines, samples=samples_)
    def rnd(o):
        if isinstance(o, float):
            return float(f"{o:.9g}")
        if isinstance(o, dict):
            return {k: rnd(v) for k, v in o.items() if v is not None}
        if isinstance(o, (list, tuple)):
            return [rnd(v) for v in o]
        return o
    import gzip
    with gzip.GzipFile(OUTPUT, "wb", mtime=0) as f:                      # mtime = 0: same data -> same bytes
        f.write(json.dumps(rnd(out), separators=(",", ":")).encode())
    print("written", OUTPUT, len(lines), "rows; node map difference (relative, largest):", match, f"; {time.time() - t0:.0f} s")
