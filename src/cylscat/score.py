"""Score a solution of your own solver against a stored case of the benchmark.

    from cylscat.score import case_points, score_case
    P = case_points("1fa3d83a18e6", data="DATA/v1.0")                  # where the fields are expected
    r = score_case("1fa3d83a18e6", far=my_far(P["far"]["phi"], P["far"]["phi0"]), data="DATA/v1.0")
    r["far"]["error"], r["far"]["bar"], r["far"]["pass"]

    python -m cylscat.score CASE_ID --data DATA/v1.0 --points points.npz              # write the expected inputs
    python -m cylscat.score CASE_ID --data DATA/v1.0 --far far.npz [--near near.npz] [--current current.npy]

Problem and units (the same as in the stored data)
  Plane wave on a perfectly conducting cylinder, wavelength λ = 1 (k = 2π), unit incident amplitude, time convention e^{jωt}.
  Incident wave u_i = exp[jkρ cos(φ − φ0)]: φ0 is the direction the wave comes from. TM: u = E_z (Dirichlet), TE: u = H_z (Neumann).
  The geometry of a case (vertices or Fourier coefficients in units of a, the radius of the smallest enclosing circle; ka) is in the
  HDF5 group (`case_json`, `geometry/`) and in `cylscat.benchmark.shapes`.
  Far field f(φ; φ0):  u_s(ρ, φ) ≈ sqrt(2/(πkρ)) e^{−j(kρ−π/4)} f(φ).
  Surface current: TM ∂u/∂n of the total field (n the outward normal), TE the total field u, on the boundary nodes.
  A solver that uses e^{−iωt} produces the complex conjugates of these quantities; pass time_convention="-iwt" and the inputs are
  conjugated before the comparison. A far field normalised as u_s ≈ (e^{ikρ}/√ρ) F(φ) (e^{−iωt}) converts as
  f = sqrt(πk/2) e^{−jπ/4} conj(F) = π e^{−jπ/4} conj(F) for k = 2π; pass that f with the default time convention.

Expected inputs (`case_points` returns all positions and angles; arrays of the same shape as the stored ones)
  far      array (M0, M0): f(φ_i; φ0_j) on the stored grids `far/phi` (observation) and `far/phi0` (incidence), φ_i = 2π i / M0;
           or a dict {"F": (M0, M0), "F_8": (1440, 8)}, where "F_8" is f on φ = 2π i / 1440 at the 8 comparison angles `far_8/phi0_8`
           (core set only); or a function f(phi, phi0) -> array (len(phi), len(phi0)), evaluated on both grids.
  near     dict {collection: array (P, 8)}: u_s at `near/<collection>/point_xy` for the 8 angles `near/phi0_8`; collections
           "ring" (720 points on the circle of radius a + 0.5λ) and, for a cavity, "cavity" (64 points on its axis);
           or a function us(x, y, phi0) -> array (len(x), len(phi0)). Core set only: the ML set stores no near-field measurement set
           (its grids are scored with `cylscat.benchmark.mlset.metric`).
  current  array (N, 32): the surface density at the Nystrom nodes `current/node_xy` for the 32 angles `current/phi0_32`;
           or a function density(x, y, phi0) -> array (len(x), len(phi0)).

Error measure (the measure of the article): relative L2 difference of complex fields, ε(g, g_r) = ‖g − g_r‖₂ / ‖g_r‖₂, with the
stored field as the reference g_r, on the same points and angles as the error bar:
  far      the larger of ε over the whole matrix and the largest ε of a column of the 1440 × 8 patterns (when both are given or
           a function is given; with one array, ε of that array only, as stated in `measure`);
  near     the largest ε of a column (angle of incidence) over the given collections;
  current  the largest ε of a column in the norm L2(ds) (quadrature weights `current/weight`) over the nodes of the measure of the
           stored bar (`verification/current_measure`): "full" all nodes, "outside_corners" the nodes outside the corner mask
           (`current/mask` = 1). In cornered TM cases the whole-boundary current has a separate bar (`current_full`, measure
           "weighted": L2 norm of ψ|x'| over the parameter, i.e. weight |x'|² on ψ); it is scored too.
  Rows (nodes or points) that are not finite in the STORED array are left out (as in the verification pipeline). A value of the
  solution that is not finite (NaN, Inf) where the stored array is finite gives the error inf, so the field does not pass.

Rule: pass = error ≤ threshold, threshold = max(tolerance, effective bar), effective bar = max(bar, storage rounding).
  The bars were measured on the double-precision solution. An array stored in single precision (the ML current) carries a relative
  rounding of at most 2^-24 ≈ 6.0e-8 (measured on the circle: 2.3e-8 to 2.6e-8), and a bar below that level cannot be resolved
  against the stored array; for double precision the rounding is 2^-53 ≈ 1.1e-16.
  The error of your solution against the stored one contains the errors of both. A Tier 0 bar is of the order of 1e-15, so a
  double-precision solver needs a tolerance at its own round-off level there (example: the exact series of the circle in double
  precision scores 4e-16 to 9e-16 at ka = 1, about the size of the bar); `tolerance` is that allowance.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

TIME_CONVENTIONS = ("+jwt", "-iwt")
FIELDS = ("far", "near", "current")


# ------------------------------------------------------------------ data access
def locate(case_id, data="DATA/v1.0"):
    """Path of the HDF5 file that holds the case group. `data`: a data folder or one HDF5 file."""
    import h5py
    files = [data] if os.path.isfile(data) else sorted(glob.glob(os.path.join(data, "*.h5")))
    if not files:
        raise FileNotFoundError(f"no HDF5 file in {data!r} (set data to the folder of the data record, e.g. DATA/v1.0)")
    for p in files:
        with h5py.File(p, "r") as f:
            if case_id in f:
                return p
    raise KeyError(f"case {case_id!r} not found in {data!r} ({len(files)} HDF5 files)")


def _attr(g, k, default=None):
    v = g.attrs.get(k, default)
    if isinstance(v, bytes):
        v = v.decode()
    if isinstance(v, np.generic):
        v = v.item()
    return v


def _read(case_id, data):
    """Stored reference arrays, positions, angles, bars and tiers of one case."""
    import h5py
    path = locate(case_id, data)
    with h5py.File(path, "r") as f:
        g = f[case_id]
        s = g["verification"]
        out = dict(case_id=case_id, file=path, shape=_attr(g, "shape"), family=_attr(g, "family"), ka=float(_attr(g, "ka")),
                   polarization=_attr(g, "polarization"), time_convention=_attr(g, "time_convention"), tier=_attr(s, "tier"),
                   case_json=_attr(g, "case_json"))
        out["far"] = dict(F=g["far/F"][...], phi=g["far/phi"][...], phi0=g["far/phi0"][...],
                          bar=_attr(s, "error_bar_far"), tier=_attr(s, "tier_far"))
        if "far_8" in g:
            out["far"].update(F_8=g["far_8/F"][...], phi_8=g["far_8/phi"][...], phi0_8=g["far_8/phi0_8"][...])
        if "near" in g:
            y = g["near"]
            out["near"] = dict(phi0=y["phi0_8"][...], bar=_attr(s, "error_bar_near"), tier=_attr(s, "tier_near"),
                               sets={k: dict(point_xy=y[k]["point_xy"][...], us=y[k]["us"][...]) for k in y if isinstance(y[k], h5py.Group)})
        if "current" in g:
            a = g["current"]
            n = a["density"].shape[0]
            out["current"] = dict(density=a["density"][...], node_xy=a["node_xy"][...], weight=a["weight"][...], phi0=a["phi0_32"][...],
                                  speed=a["speed"][...] if "speed" in a else None,
                                  mask=(a["mask"][...].astype(bool) if "mask" in a else np.ones(n, bool)),
                                  measure=_attr(s, "current_measure"), bar=_attr(s, "error_bar_current"), tier=_attr(s, "tier_current"),
                                  full_measure=_attr(s, "current_full_measure"), full_bar=_attr(s, "error_bar_current_full"),
                                  full_tier=_attr(s, "tier_current_full"))
    return out


def case_points(case_id, data="DATA/v1.0"):
    """Positions and angles at which `score_case` expects the fields of a case (λ = 1; angles in radians).
    Returns: dict(case_id, file, shape, family, ka, a, polarization,
                  far=dict(phi, phi0[, phi_8, phi0_8]), near=dict(phi0, <collection>=point_xy (P, 2)) | None,
                  current=dict(node_xy (N, 2), phi0 (32,), weight (N,), mask (N,)) | None)."""
    R = _read(case_id, data)
    out = dict(case_id=case_id, file=R["file"], shape=R["shape"], family=R["family"], ka=R["ka"], a=R["ka"] / (2 * np.pi),
               polarization=R["polarization"])
    fr = R["far"]
    out["far"] = dict(phi=fr["phi"], phi0=fr["phi0"], **({"phi_8": fr["phi_8"], "phi0_8": fr["phi0_8"]} if "F_8" in fr else {}))
    out["near"] = (dict(phi0=R["near"]["phi0"], **{k: v["point_xy"] for k, v in R["near"]["sets"].items()}) if "near" in R else None)
    out["current"] = (dict(node_xy=R["current"]["node_xy"], phi0=R["current"]["phi0"], weight=R["current"]["weight"],
                           mask=R["current"]["mask"]) if "current" in R else None)
    return out


# ------------------------------------------------------------------ measures
def rel_l2(a, b):
    """ε(a, b) = ‖a − b‖₂ / ‖b‖₂ over all elements (b is the reference). A value of a that is not finite gives inf."""
    a = np.asarray(a); b = np.asarray(b)
    if not np.all(np.isfinite(a)):
        return float("inf")
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def rel_l2_columns(A, B, w=None):
    """Largest ε of a column (axis 1 = angle of incidence), with optional row weights w.
    Rows not finite in the reference B are left out (third return value: their number). A value of the solution A that is not
    finite on a kept row gives the error inf (a solver cannot pass by returning NaN or Inf)."""
    A = np.asarray(A); B = np.asarray(B)
    good = np.all(np.isfinite(B), axis=1)
    if not np.all(np.isfinite(A[good])):
        return float("inf"), int(np.argmax(~np.all(np.isfinite(A[good]), axis=0))), int(np.sum(~good))
    w = np.ones(A.shape[0]) if w is None else np.asarray(w, float)
    d2 = np.sum(w[good, None] * np.abs(A[good] - B[good]) ** 2, axis=0)
    b2 = np.sum(w[good, None] * np.abs(B[good]) ** 2, axis=0)
    e = np.sqrt(d2 / b2)
    return float(np.max(e)), int(np.argmax(e)), int(np.sum(~good))


def _worst(values):
    """Largest error of several parts; inf when one of them is not finite (Python's max would skip a NaN)."""
    values = [float(v) for v in values]
    return float("inf") if not all(np.isfinite(values)) else max(values)


def storage_rounding(arr):
    """Unit round-off of the stored array type (complex64: 2^-24, complex128: 2^-53)."""
    return float(np.finfo(np.asarray(arr).real.dtype).eps / 2)


def _conv(x, time_convention):
    if time_convention not in TIME_CONVENTIONS:
        raise ValueError(f"time_convention must be one of {TIME_CONVENTIONS}, not {time_convention!r}")
    x = np.asarray(x, complex)
    return np.conj(x) if time_convention == "-iwt" else x


def _check_shape(name, x, shape):
    if np.shape(x) != tuple(shape):
        raise ValueError(f"{name}: expected an array of shape {tuple(shape)}, got {np.shape(x)}")


def _verdict(error, bar, tier, rounding, tolerance, measure, **extra):
    eff = None if bar is None else max(float(bar), rounding)
    thr = float(tolerance) if eff is None else max(float(tolerance), eff)
    d = dict(error=error, bar=bar, bar_effective=eff, tier=tier, storage_rounding=rounding, threshold=thr,
             pass_=bool(error <= thr), measure=measure)
    d["pass"] = d.pop("pass_")
    if bar is None:
        d["note"] = "no bar is stated for this field; the threshold is the tolerance alone"
    d.update(extra)
    return d


def _score_far(R, far, tc, tolerance):
    fr = R["far"]
    parts = {}
    if callable(far):
        parts["F"] = far(fr["phi"], fr["phi0"])
        if "F_8" in fr:
            parts["F_8"] = far(fr["phi_8"], fr["phi0_8"])
    elif isinstance(far, dict):
        parts = {k: far[k] for k in ("F", "F_8") if k in far}
        if not parts or set(far) - {"F", "F_8"}:
            raise ValueError("far: a dict must have the keys 'F' and/or 'F_8'")
    else:
        parts["F"] = far
    detail, rnd = {}, 0.0
    if "F" in parts:
        _check_shape("far['F']", parts["F"], fr["F"].shape)
        detail["matrix"] = rel_l2(_conv(parts["F"], tc), fr["F"]); rnd = max(rnd, storage_rounding(fr["F"]))
    if "F_8" in parts:
        if "F_8" not in fr:
            raise ValueError("far['F_8']: this case stores no 1440 x 8 patterns (ML set)")
        _check_shape("far['F_8']", parts["F_8"], fr["F_8"].shape)
        detail["patterns_8"], j, _ = rel_l2_columns(_conv(parts["F_8"], tc), fr["F_8"])
        detail["patterns_8_worst_column"] = j; rnd = max(rnd, storage_rounding(fr["F_8"]))
    used = [k for k in ("matrix", "patterns_8") if k in detail]
    full = ("matrix" in detail) and ("patterns_8" in detail or "F_8" not in fr)
    measure = ("max(matrix, columns of the 1440 x 8 patterns)" if len(used) == 2 else used[0]) + ("" if full else " (partial: the bar also covers the 1440 x 8 patterns)")
    return _verdict(_worst(detail[k] for k in used), fr["bar"], fr["tier"], rnd, tolerance, measure, detail=detail)


def _score_near(R, near, tc, tolerance):
    if "near" not in R:
        raise ValueError("near: this case stores no near-field measurement set (ML set); score its grid with cylscat.benchmark.mlset.metric")
    nr = R["near"]
    if callable(near):
        near = {k: near(v["point_xy"][:, 0], v["point_xy"][:, 1], nr["phi0"]) for k, v in nr["sets"].items()}
    if not isinstance(near, dict):
        if len(nr["sets"]) == 1:
            near = {next(iter(nr["sets"])): near}
        else:
            raise ValueError(f"near: give a dict with the collections {sorted(nr['sets'])}")
    unknown = set(near) - set(nr["sets"])
    if unknown:
        raise ValueError(f"near: unknown collections {sorted(unknown)}; stored: {sorted(nr['sets'])}")
    detail, rnd = {}, 0.0
    for k, x in near.items():
        ref = nr["sets"][k]["us"]
        _check_shape(f"near[{k!r}]", x, ref.shape)
        detail[k], _, _ = rel_l2_columns(_conv(x, tc), ref)
        rnd = max(rnd, storage_rounding(ref))
    missing = sorted(set(nr["sets"]) - set(near))
    measure = "largest column error over " + ", ".join(sorted(near)) + (f" (partial: the bar also covers {', '.join(missing)})" if missing else "")
    return _verdict(_worst(detail.values()), nr["bar"], nr["tier"], rnd, tolerance, measure, detail=detail)


def _current_error(x, cr, measure):
    w = np.asarray(cr["weight"], float)
    if measure == "full":
        rows = np.ones(len(w), bool)
    elif measure == "outside_corners":
        rows = cr["mask"]
    elif measure == "weighted":
        if cr["speed"] is None:
            raise ValueError("current: the measure 'weighted' needs current/speed")
        rows = np.ones(len(w), bool); w = w * cr["speed"]          # weight h|x'|^2 on psi = L2(dt) of psi|x'| (h constant)
    else:
        raise ValueError(f"current: unknown measure {measure!r}")
    return rel_l2_columns(x[rows], cr["density"][rows], w[rows])


def _score_current(R, current, tc, tolerance):
    if "current" not in R:
        raise ValueError("current: this case stores no surface current")
    cr = R["current"]
    x = current(cr["node_xy"][:, 0], cr["node_xy"][:, 1], cr["phi0"]) if callable(current) else current
    _check_shape("current", x, cr["density"].shape)
    x = _conv(x, tc)
    rnd = storage_rounding(cr["density"])
    if cr["measure"] in (None, "none"):
        return _verdict(np.nan, None, cr["tier"], rnd, tolerance, "none", note="no current measure is stored for this case")
    e, j, dropped = _current_error(x, cr, cr["measure"])
    out = _verdict(e, cr["bar"], cr["tier"], rnd, tolerance, f"L2(ds), {cr['measure']}", worst_column=j, rows_not_finite=dropped)
    if cr["full_measure"] not in (None, "none", cr["measure"]):
        ef, jf, df = _current_error(x, cr, cr["full_measure"])
        out["current_full"] = _verdict(ef, cr["full_bar"], cr["full_tier"], rnd, tolerance, f"whole boundary, {cr['full_measure']}",
                                       worst_column=jf, rows_not_finite=df)
    return out


def score_case(case_id, far=None, near=None, current=None, data="DATA/v1.0", tolerance=0.0, time_convention="+jwt"):
    """Relative L2 error of your far field, near field and surface current against the stored case `case_id`, and the comparison
    with the stored error bar and tier (module docstring: inputs, measure, rule).

    Returns: dict(case=dict(case_id, file, shape, family, ka, polarization, tier), and for every field that is given
    far | near | current = dict(error, bar, bar_effective, tier, storage_rounding, threshold, pass, measure, ...))."""
    if far is None and near is None and current is None:
        raise ValueError("give at least one of far, near, current")
    R = _read(case_id, data)
    if R.get("time_convention") != "exp(+jwt)":
        raise ValueError(f"unexpected stored time convention {R.get('time_convention')!r} (expected 'exp(+jwt)')")
    out = dict(case=dict(case_id=case_id, file=R["file"], shape=R["shape"], family=R["family"], ka=R["ka"], polarization=R["polarization"],
                         tier=R["tier"], time_convention_input=time_convention, tolerance=float(tolerance)))
    if far is not None:
        out["far"] = _score_far(R, far, time_convention, tolerance)
    if near is not None:
        out["near"] = _score_near(R, near, time_convention, tolerance)
    if current is not None:
        out["current"] = _score_current(R, current, time_convention, tolerance)
    return out


# ------------------------------------------------------------------ command line
def _load_far(p):
    if p.endswith(".npz"):
        z = np.load(p)
        return {k: z[k] for k in z.files}
    return np.load(p)


def _json_ready(o):
    if isinstance(o, dict):
        return {k: _json_ready(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_ready(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m cylscat.score", description="Score your solution against a stored case (see the module docstring).")
    ap.add_argument("case_id")
    ap.add_argument("--data", default="DATA/v1.0", help="data folder (or one HDF5 file); default DATA/v1.0")
    ap.add_argument("--far", help=".npy (M0 x M0) or .npz with keys F and/or F_8")
    ap.add_argument("--near", help=".npz with one array per collection (ring, cavity), each P x 8")
    ap.add_argument("--current", help=".npy (N x 32)")
    ap.add_argument("--tolerance", type=float, default=0.0)
    ap.add_argument("--time-convention", dest="time_convention", default="+jwt", choices=TIME_CONVENTIONS)
    ap.add_argument("--points", help="write the expected positions and angles of the case to this .npz and stop")
    ap.add_argument("--json", help="also write the result to this JSON file")
    a = ap.parse_args(argv)
    if a.points:
        P = case_points(a.case_id, a.data)
        arr = {}
        for grp in ("far", "near", "current"):
            for k, v in (P[grp] or {}).items():
                arr[f"{grp}_{k}"] = v
        np.savez(a.points, **arr)
        print(f"{a.case_id}: {P['shape']} ka = {P['ka']:g} {P['polarization']}; arrays {sorted(arr)} -> {a.points}")
        return 0
    near = None
    if a.near:
        z = np.load(a.near); near = {k: z[k] for k in z.files}
    r = score_case(a.case_id, far=_load_far(a.far) if a.far else None, near=near, current=np.load(a.current) if a.current else None,
                   data=a.data, tolerance=a.tolerance, time_convention=a.time_convention)
    c = r["case"]
    print(f"{c['case_id']}: {c['shape']} ka = {c['ka']:g} {c['polarization']}, case tier {c['tier']}")
    ok = True
    for k in FIELDS:
        for name, v in ([(k, r[k])] + ([(k + "_full", r[k]["current_full"])] if k in r and "current_full" in r[k] else [])) if k in r else []:
            ok &= bool(v["pass"])
            print(f"  {name:13s} error {v['error']:.3e}  bar {v['bar'] if v['bar'] is None else format(v['bar'], '.3e')}  ({v['tier']})  "
                  f"threshold {v['threshold']:.3e}  {'PASS' if v['pass'] else 'FAIL'}   [{v['measure']}]")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(_json_ready(r), f, indent=1)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
