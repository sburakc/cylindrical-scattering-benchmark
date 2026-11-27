"""HDF5 writer and summary line of the ML case record. A lean ML version of the core format (`benchmark/h5io.py`); attribute names are the same.

/<case_id>/
  attrs: schema_version, collection='ml', family='M', subfamily, shape, shape_id, material, ka, polarization, time_convention, unit, case_json
  geometry/   same as the core set (vertices | ac, bs, center, scale; corners; perimeter, area; cavity_axis)
  far/        F (M0×M0, complex128), phi (M0), phi0 (M0); attrs: band_tail                                             task U
  current/    density (N×32, complex64; TM: ∂u/∂n, TE: u), node_xy (N×2), weight (N; ds), speed (N; |x'|), phi0_32,     task J
              mask (N, uint8), reliable (N×32, uint8) [, rho_corner]; attrs: mask_rule, reliable_definition, single_precision_overflow
              In TM the solved density = density × speed. In cornered TM, `density` at the nodes next to the corner is rounding noise (`reliable` = 0).
  grid/       us (8×128×128, complex64; 0 outside the mask), mask (128×128, uint8), phi0 (8); attrs: NG, LK, d_mask, summary (JSON)   task Y-geo (ka ≤ 20)
              x/a = y/a = ((i + 0.5) / NG · 2 − 1) · LK; us[j, iy, ix]: φ0_j, point (x_ix, y_iy). The input channels are built from φ0 and the grid.
  grid_phi0/  us (n×128×128, complex64), mask, phi0 (n); attrs: summary (JSON)                                          task Y-φ0 (only in its own slice)
  validation/ phi0_fem (angles of the FEM comparison), phi0_extra (all extra angles given to Nystrom)
  verification/  same attributes as the core set (delta_F_*: MEASURED; delta_F_p / _pml / _geo: per reduced-setting category) + delta_F_table_* (margin of the
              cross-check table; not in the stamp), delta_F_tabulated_* (old rule: max(measured p − 1, table)), simplification (JSON), time_detail (JSON)
Storage: far-field matrix in double precision (the quantity on which the verification is measured); current and grid in SINGLE precision.
The relative rounding of single precision is 2^−24 ≈ 6e-8; the error bars are measured on the double-precision solution.
"""
import numpy as np
import h5py

from ...benchmark.schema import SCHEMA
from ...benchmark import strictjson
from ...benchmark import h5io


def _c64(A):
    """complex128 → complex64; overflowing / non-finite elements are set to 0. Returns: (array, number of overflowing elements)."""
    A = np.asarray(A)
    with np.errstate(over="ignore", invalid="ignore"):
        B = A.astype(np.complex64)
    poor = ~np.isfinite(B)
    n = int(poor.sum())
    if n:
        B[poor] = 0
    return B, n


def write(path, record, mode="a"):
    """Writes the `ml.pipeline.ml_case_run` record to the file (an existing identifier is overwritten). Returns: case identifier."""
    v = record["case"]; n = record["nystrom"]; s = record["verification"]; d = record["delta"]
    with h5py.File(path, mode) as f:
        if v["case_id"] in f:
            del f[v["case_id"]]
        g = f.create_group(v["case_id"])
        g.attrs.update(schema_version=SCHEMA, collection="ml", family=v["family"], subfamily=v.get("subfamily", "core"), shape=v["shape"], shape_id=v["shape_id"],
                       material=v["material"], ka=v["ka"], polarization=v["polarization"], time_convention=v["time_convention"], unit=v["unit"], case_json=strictjson.dumps(v, sort_keys=True))
        gg = g.create_group("geometry")
        geo = v["geometry"]
        gg.attrs["kind"] = geo["kind"]; gg.attrs["perimeter"] = n["perimeter"]; gg.attrs["area"] = n["area"]
        if geo["kind"] == "polygon":
            gg.create_dataset("vertices", data=np.asarray(geo["vertices"], float))
            kg = gg.create_group("corners")
            for a in ("psi_deg", "n", "edge_lambda"):
                kg.create_dataset(a, data=np.asarray(v["corners"][a], float))
        elif geo["kind"] == "fourier":
            gg.create_dataset("ac", data=np.asarray(geo["ac"], float)); gg.create_dataset("bs", data=np.asarray(geo.get("bs", np.zeros(len(geo["ac"]))), float))
            gg.create_dataset("center", data=np.asarray(geo.get("center", (0.0, 0.0)), float)); gg.attrs["scale"] = float(geo.get("scale", 1.0))
        elif geo["kind"] == "ellipse":
            gg.attrs["b_a"] = float(geo["b_a"])
        if "cavity_axis" in v:
            gg.create_dataset("cavity_axis", data=np.asarray(v["cavity_axis"], float))
        u = g.create_group("far")
        u.create_dataset("F", data=n["F"]); u.create_dataset("phi", data=n["phi"]); u.create_dataset("phi0", data=n["phi"])
        u.attrs["band_tail"] = n["indicators"]["band_tail"]
        if "current" in n:
            cur = n["current"]
            a = g.create_group("current")
            dens, overflow = _c64(cur["density"])
            a.create_dataset("density", data=dens); a.create_dataset("node_xy", data=cur["node_xy"]); a.create_dataset("weight", data=cur["weight"])
            a.create_dataset("phi0_32", data=cur["phi0"]); a.create_dataset("speed", data=cur["speed"])
            mk = np.asarray(cur["mask"], bool)
            a.create_dataset("mask", data=mk.astype(np.uint8))
            if cur.get("rho_corner") is not None:
                a.create_dataset("rho_corner", data=cur["rho_corner"])
            gv = np.asarray(cur["reliable"], bool)
            a.create_dataset("reliable", data=gv.astype(np.uint8))
            from ..verification.corners import RHO_CORNER, RHO_EDGE
            a.attrs["mask_rho_lambda"] = RHO_CORNER; a.attrs["mask_edge_ratio"] = RHO_EDGE
            a.attrs["mask_rule"] = "rho_m = min(mask_rho_lambda * lambda, mask_edge_ratio * min(two adjacent edges)); mask = 1: rho_corner >= rho_m"
            a.attrs["nodes_inside_mask"] = int(np.sum(~mk))
            a.attrs["solved_definition"] = "TM: solved = density * speed; TE: solved = density"
            a.attrs["reliable_definition"] = "(node x 32 angles) 1: mask = 1 AND |solved| >= reliable_floor * (largest |solved| at that angle)"
            a.attrs["reliable_floor"] = float(cur.get("base", 1e-13)); a.attrs["unreliable"] = int(np.sum(~gv))
            a.attrs["storage"] = "complex64 (solution in complex128; the error bars are measured in double precision)"
            a.attrs["single_precision_overflow"] = overflow                     # elements that do not fit complex64 (written as 0); all should have reliable = 0
            a.attrs["overflow_reliable"] = int(np.sum(~np.isfinite(np.asarray(cur["density"]).astype(np.complex64)) & gv)) if overflow else 0
        if record.get("grid") is not None:
            trace = record["grid"]
            y = g.create_group("grid")
            us, overflow = _c64(trace["us"])
            y.create_dataset("us", data=us); y.create_dataset("mask", data=np.asarray(trace["mask"], bool).astype(np.uint8)); y.create_dataset("phi0", data=trace["phi0"])
            y.attrs.update(NG=int(trace["NG"]), LK=float(trace["LK"]), d_mask=float(trace["d_mask"]), storage="complex64", single_precision_overflow=overflow,
                           definition="us[j, iy, ix]: scattered field for the angle of incidence phi0[j] at the point x/a = ((ix + 0.5) / NG * 2 - 1) * LK, y/a likewise; mask = 0: inside the scatterer or closer than d_mask * a to the boundary (us = 0)",
                           summary=strictjson.dumps(trace["summary"], sort_keys=True))
        if record.get("grid_phi0") is not None:
            trace = record["grid_phi0"]
            y = g.create_group("grid_phi0")
            us, overflow = _c64(trace["us"])
            y.create_dataset("us", data=us); y.create_dataset("mask", data=np.asarray(trace["mask"], bool).astype(np.uint8)); y.create_dataset("phi0", data=trace["phi0"])
            y.attrs.update(NG=int(trace["NG"]), LK=float(trace["LK"]), d_mask=float(trace["d_mask"]), storage="complex64", single_precision_overflow=overflow, summary=strictjson.dumps(trace["summary"], sort_keys=True))
        dw = g.create_group("validation")
        dw.create_dataset("phi0_fem", data=np.asarray(record.get("phi0_fem", record["phi0_extra"]), float)); dw.create_dataset("phi0_extra", data=np.asarray(record["phi0_extra"], float))
        se = g.create_group("verification")
        for a in ("tier", "tier_far", "tier_near", "tier_current", "date", "machine"):
            se.attrs[a] = s[a]
        for a in ("error_bar", "error_bar_far", "error_bar_near", "time_s", "peak_GB"):
            h5io._attr(se, a, s[a])
        h5io._attr(se, "error_bar_current", s.get("error_bar_current"))
        se.attrs["current_measure"] = s.get("current_measure") or "none"
        se.attrs["tier_current_full"] = s.get("tier_current_full") or "unassigned"
        h5io._attr(se, "error_bar_current_full", s.get("error_bar_current_full"))
        se.attrs["current_full_measure"] = s.get("current_full_measure") or "none"
        h5io._attr(se, "error_bar_current_fem", s.get("error_bar_current_fem"))
        if s.get("corner_mask"):
            se.attrs["corner_mask"] = strictjson.dumps(s["corner_mask"], sort_keys=True)
        if record.get("corner_exponent") is not None:
            se.attrs["corner_exponent"] = strictjson.dumps(record["corner_exponent"], sort_keys=True)
            h5io._attr(se, "corner_exponent_deviation", record["corner_exponent"].get("deviation"))
            if s.get("corner_exponent_consistent") is not None:
                se.attrs["corner_exponent_consistent"] = bool(s["corner_exponent_consistent"])
            se.attrs["corner_exponent_status"] = s.get("corner_exponent_status") or "not_applied"
        se.attrs["gates_passed"] = bool(s["gates_passed"])
        se.attrs["tau"] = float(d.get("tau", 0.0))
        for name, key in (("delta_self", "self"), ("delta_self_coarse", "self_coarse"), ("delta_eta", "eta"), ("delta_exact", "exact"), ("delta_cross", "cross"), ("delta_F", "F"),
                            ("delta_F_tabulated", "F_tabulated")):
            dd = d.get(key)
            for area in ("far", "near"):
                h5io._attr(se, f"{name}_{area}", None if not dd else dd.get(area))
        # measured difference per reduced-setting category (same attributes as the core format) and margin of the cross-check table (not in the stamp)
        det = d.get("F_detail") or {}
        for category in ("p", "pml", "geo"):
            vals = [max(x["far"], x["near"]) for e, x in det.items() if x["category"] == category]
            h5io._attr(se, f"delta_F_{category}", max(vals) if vals else None)
        tg = (d.get("F_margin") or {}).get("general") or {}
        for area in ("far", "near"):
            h5io._attr(se, f"delta_F_table_{area}", tg.get(area))
        se.attrs["indicators"] = strictjson.dumps(n["indicators"], sort_keys=True)
        se.attrs["solvers"] = strictjson.dumps(record["solvers"], sort_keys=True)
        se.attrs["delta"] = strictjson.dumps(d, sort_keys=True)
        se.attrs["flags"] = strictjson.dumps(s["flags"], sort_keys=True); se.attrs["failed_gates"] = strictjson.dumps(s["failed_gates"], sort_keys=True)
        se.attrs["thresholds"] = strictjson.dumps(s["thresholds"], sort_keys=True)
        if record.get("simplification") is not None:
            se.attrs["simplification"] = strictjson.dumps(record["simplification"], sort_keys=True)
        if record.get("time_detail") is not None:
            se.attrs["time_detail"] = strictjson.dumps(record["time_detail"], sort_keys=True)
        if "geometry_diagnostics" in record:
            se.attrs["geometry_diagnostics"] = strictjson.dumps(record["geometry_diagnostics"], sort_keys=True)
        if "fem_first" in record:
            se.attrs["fem_first"] = strictjson.dumps(record["fem_first"], sort_keys=True)
        found = []
        for name_, o_ in (("indicators", n["indicators"]), ("solvers", record["solvers"]), ("delta", d)):
            found += [f"{name_}.{y_}" for y_ in strictjson.sanitize(o_)[1]]
        if found:
            se.attrs["non_finite"] = strictjson.dumps(found)
    return v["case_id"]


def summary_line(record):
    """`cases.jsonl` line: the core summary (`h5io.summary_line`) + ML fields (subfamily, simplification, grid summary, time detail)."""
    o = h5io.summary_line(record)
    v = record["case"]
    extra = dict(collection="ml", subfamily=v.get("subfamily", "core"), simplification=record.get("simplification"), time_detail=record.get("time_detail"),
              grid=(record["grid"]["summary"] if record.get("grid") is not None else None),
              grid_phi0=(record["grid_phi0"]["summary"] if record.get("grid_phi0") is not None else None),
              N=record["nystrom"]["N"], M0=record["nystrom"]["M0"])
    clean, found = strictjson.sanitize(extra)
    o.update(clean)
    if found:
        o["non_finite"] = list(o.get("non_finite") or []) + found
    return o
