"""HDF5 writer and reader. One file = family × ka slice; one group per case inside.

/<case_id>/
  attrs: schema_version, family, shape, shape_id, material, ka, polarization, time_convention, unit, case_json
  geometry/   vertices (M×2) | ac, bs, center, scale | b_a;  corners: psi_deg, n, edge_lambda;  attrs: kind, perimeter, area
  far/        F (M0×M0, complex128), phi (M0), phi0 (M0);  attrs: band_tail
  current/    density (N×32, complex128; TM: ∂u/∂n, TE: u; ALL nodes), node_xy (N×2), weight (N; ds quadrature weight), phi0_32,
              speed (N; |x'|: solved density = density × speed (TM)), mask (N, uint8; 1: OUTSIDE the corner mask, enters the `outside_corners` measure),
              rho_corner (N; distance to the anchor corner, λ; cornered shapes only), solved (N×32; TM only: ψ|x'|, the quantity Nystrom solves for),
              reliable (N×32, uint8; 1: outside the mask AND |solved| ≥ 1e-13 · largest value at that angle);
              attrs: mask_rho_lambda, mask_edge_ratio, mask_rule, nodes_inside_mask, solved_definition, reliable_definition, reliable_floor, unreliable
              In cornered TM, `density` at the nodes nearest the corner is rounding noise (the solved density there is below the floor); the tier measure is masked.
  near/       phi0_8;  <collection>/point_xy (point×2), <collection>/us (point×8, complex128)      collection ∈ {ring, cavity}
  far_8/      F (1440×8) (Nystrom far field at the incidence angles of the FEM comparison), phi (1440), phi0_8
  verification/  attrs: tier, tier_far, tier_near, tier_current, error_bar(+_far, _near, _current), current_measure, delta_* (per far/near field), tau,
              tier_current_full, error_bar_current_full, current_full_measure (whole boundary current; in cornered TM a label SEPARATE from the masked current),
              [corner_exponent (JSON), corner_exponent_deviation, corner_exponent_consistent, corner_mask (JSON)] (cornered shapes),
              indicators (JSON), solvers (JSON), delta (JSON, full detail), [fem_first (JSON)], date, machine, time_s, peak_GB
Units λ = 1; fields for unit incident amplitude; far-field definition u_s ≈ sqrt(2/(πkρ)) e^{−j(kρ−π/4)} f(φ).

"Not applicable / not measured" rule (`strictjson.py`): in JSON text (attributes, `cases.jsonl`) the value is `null`; NaN and Infinity
are not written (they are not standard JSON). For numeric HDF5 attributes such a quantity is NOT WRITTEN AT ALL (example: `delta_exact_*`
for a case that is not Tier 0; `delta_cross_*`, `delta_F_*` for a case without a FEM run; `delta_F_geo` for a non-Fourier shape). Example `null`
fields for a shape without corners: `indicators.endpoints`, `endpoints_rms`, `tip_d_min`. An unexpected NaN (failed computation) becomes `null`
and its path is written to the `non_finite` list (case record and `verification` attribute); the field is absent when the list is empty.
"""
import json
import math
import numpy as np
import h5py

from .schema import SCHEMA
from . import strictjson


def _json(o):
    """Strict JSON text: numpy types are converted, NaN / Inf → null, `allow_nan=False`."""
    return strictjson.dumps(o, sort_keys=True)


def _attr(g, name, v):
    """Numeric attribute: when the value is missing (None) or not finite the attribute is NOT WRITTEN ("not applicable / not measured")."""
    if v is None or (isinstance(v, (float, np.floating)) and not math.isfinite(float(v))):
        return
    g.attrs[name] = v


def write(path, record, mode="a"):
    """Writes the `pipeline.case_run` record to the file (an existing identifier is overwritten). Returns: case identifier."""
    v = record["case"]; n = record["nystrom"]; s = record["verification"]; d = record["delta"]
    with h5py.File(path, mode) as f:
        if v["case_id"] in f:
            del f[v["case_id"]]
        g = f.create_group(v["case_id"])
        g.attrs.update(schema_version=SCHEMA, family=v["family"], shape=v["shape"], shape_id=v["shape_id"], material=v["material"], ka=v["ka"],
                       polarization=v["polarization"], time_convention=v["time_convention"], unit=v["unit"], case_json=_json(v))
        gg = g.create_group("geometry")
        geo = v["geometry"]
        gg.attrs["kind"] = geo["kind"]
        gg.attrs["perimeter"] = n["perimeter"]; gg.attrs["area"] = n["area"]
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
        u8 = g.create_group("far_8")
        u8.create_dataset("F", data=n["F_extra"]); u8.create_dataset("phi", data=2 * np.pi * np.arange(n["F_extra"].shape[0]) / n["F_extra"].shape[0])
        u8.create_dataset("phi0_8", data=record["phi0_extra"])
        if "current" in n:
            a = g.create_group("current")
            a.create_dataset("density", data=n["current"]["density"]); a.create_dataset("node_xy", data=n["current"]["node_xy"])
            a.create_dataset("weight", data=n["current"]["weight"]); a.create_dataset("phi0_32", data=n["current"]["phi0"])
            if n["current"].get("speed") is not None:                       # corner mask: density at all nodes, mask stored separately
                from ..engine.verification.corners import RHO_CORNER, RHO_EDGE
                mk = np.asarray(n["current"]["mask"], bool)
                a.create_dataset("speed", data=n["current"]["speed"]); a.create_dataset("mask", data=mk.astype(np.uint8))
                if n["current"].get("rho_corner") is not None:
                    a.create_dataset("rho_corner", data=n["current"]["rho_corner"])
                a.attrs["mask_rho_lambda"] = RHO_CORNER; a.attrs["mask_edge_ratio"] = RHO_EDGE
                a.attrs["mask_rule"] = "rho_m = min(mask_rho_lambda * lambda, mask_edge_ratio * min(two adjacent edges)); mask = 1: rho_corner >= rho_m"
                a.attrs["nodes_inside_mask"] = int(np.sum(~mk))
                if n["current"].get("solved") is not None:               # TM: solved density ψ|x'| (in TE solved = density; not written separately)
                    a.create_dataset("solved", data=n["current"]["solved"])
                a.attrs["solved_definition"] = "TM: solved = density * speed (dataset 'solved'); TE: solved = density"
                if n["current"].get("reliable") is not None:
                    gv = np.asarray(n["current"]["reliable"], bool)
                    a.create_dataset("reliable", data=gv.astype(np.uint8))
                    a.attrs["reliable_definition"] = "(node x 32 angles) 1: mask = 1 AND |solved| >= reliable_floor * (largest |solved| at that angle)"
                    a.attrs["reliable_floor"] = float(n["current"].get("base", 1e-13))
                    a.attrs["unreliable"] = int(np.sum(~gv))
            # FEM boundary trace and Nystrom density at the same 8 incidence angles (SOLVED form; TM: ψ|x'|, TE: u) on the same nodes: the mask radius can be changed later
            fm = record.get("fem") or {}
            extra = n.get("current_extra") or {}
            if fm.get("current") is not None and extra.get("dens") is not None:
                a.create_dataset("fem_trace_8", data=np.asarray(fm["current"])); a.create_dataset("nystrom_solved_8", data=np.asarray(extra["dens"]))
                a.create_dataset("phi0_8", data=record["phi0_extra"])
                a.attrs["fem_trace_definition"] = ("fem_trace_8 (node x 8): boundary trace of the total FEM field in the SOLVED form (TM: du/dn * speed; TE: u) at the Nystrom nodes; NaN: point not found in the FEM mesh. nystrom_solved_8: Nystrom solution at the same nodes and angles. Measure: pipeline.current_meas")
        y = g.create_group("near")
        y.create_dataset("phi0_8", data=record["phi0_extra"])
        for collection, xy in record["point_xy"].items():
            yk = y.create_group(collection)
            yk.create_dataset("point_xy", data=xy); yk.create_dataset("us", data=n["us"][collection])
        se = g.create_group("verification")
        for a in ("tier", "tier_far", "tier_near", "tier_current", "date", "machine"):
            se.attrs[a] = s[a]
        for a in ("error_bar", "error_bar_far", "error_bar_near", "time_s", "peak_GB"):
            _attr(se, a, s[a])
        _attr(se, "error_bar_current", s.get("error_bar_current"))              # current error bar and measure (detail under 'current' in the `delta` JSON)
        se.attrs["current_measure"] = s.get("current_measure") or "none"
        se.attrs["tier_current_full"] = s.get("tier_current_full") or "unassigned"       # whole boundary current (in cornered TM a label separate from the masked current)
        _attr(se, "error_bar_current_full", s.get("error_bar_current_full"))
        se.attrs["current_full_measure"] = s.get("current_full_measure") or "none"
        _attr(se, "error_bar_current_fem", s.get("error_bar_current_fem"))
        if s.get("corner_mask"):
            se.attrs["corner_mask"] = _json(s["corner_mask"])
        if record.get("corner_exponent") is not None:                        # corner exponent check: a flag, not a gate
            se.attrs["corner_exponent"] = _json(record["corner_exponent"])
            _attr(se, "corner_exponent_deviation", record["corner_exponent"].get("deviation"))
            if s.get("corner_exponent_consistent") is not None:
                se.attrs["corner_exponent_consistent"] = bool(s["corner_exponent_consistent"])
            se.attrs["corner_exponent_status"] = s.get("corner_exponent_status") or "not_applied"      # 'consistent' | 'deviation' | 'no data'
        se.attrs["gates_passed"] = bool(s["gates_passed"])
        se.attrs["tau"] = float(d.get("tau", 0.0))
        for name, key in (("delta_self", "self"), ("delta_self_coarse", "self_coarse"), ("delta_eta", "eta"), ("delta_exact", "exact"), ("delta_cross", "cross"), ("delta_F", "F")):
            dd = d.get(key)
            for area in ("far", "near"):
                _attr(se, f"{name}_{area}", None if not dd else dd.get(area))
        det = d.get("F_detail") or {}
        for category in ("p", "pml", "geo"):
            vals = [max(x["far"], x["near"]) for e, x in det.items() if x["category"] == category]
            _attr(se, f"delta_F_{category}", max(vals) if vals else None)
        se.attrs["indicators"] = _json(n["indicators"])
        se.attrs["solvers"] = _json(record["solvers"])
        se.attrs["delta"] = _json(d)
        se.attrs["flags"] = _json(s["flags"]); se.attrs["failed_gates"] = _json(s["failed_gates"]); se.attrs["thresholds"] = _json(s["thresholds"])
        if "geometry_diagnostics" in record:
            se.attrs["geometry_diagnostics"] = _json(record["geometry_diagnostics"])
        if "fem_first" in record:                                        # summary of the first pass after one tightening of the FEM setting
            se.attrs["fem_first"] = _json(record["fem_first"])
        found = []
        for name_, o_ in (("indicators", n["indicators"]), ("solvers", record["solvers"]), ("delta", d)):
            found += [f"{name_}.{y}" for y in strictjson.sanitize(o_)[1]]
        if found:                                                   # unexpected NaN / Inf: never silent
            se.attrs["non_finite"] = _json(found)
    return v["case_id"]


def ids(path):
    with h5py.File(path, "r") as f:
        return list(f.keys())


def read(path, case_id, arrays=True):
    """Reads a case as a dict. arrays=False: attributes only (fast summary)."""
    def walk(g):
        o = {}
        for k, a in g.attrs.items():
            if isinstance(a, bytes):
                a = a.decode()
            if isinstance(a, str) and a[:1] in "[{":
                try:
                    a = json.loads(a)
                except ValueError:
                    pass
            elif isinstance(a, np.generic):
                a = a.item()
            o[k] = a
        for k, c in g.items():
            if isinstance(c, h5py.Group):
                o[k] = walk(c)
            elif arrays:
                o[k] = c[...]
        return o
    with h5py.File(path, "r") as f:
        return walk(f[case_id])


def summary_line(record):
    """`cases.jsonl` line: summary without arrays (identifier, case, tier, error bar, deltas, indicators, solver settings)."""
    v = record["case"]; s = record["verification"]; d = record["delta"]
    o = dict(case_id=v["case_id"], shape_id=v["shape_id"], family=v["family"], shape=v["shape"], ka=v["ka"], polarization=v["polarization"],
             tier=s["tier"], tier_far=s["tier_far"], tier_near=s["tier_near"], tier_current=s.get("tier_current"),
             error_bar_current=s.get("error_bar_current"), current_measure=s.get("current_measure"), error_bar_current_fem=s.get("error_bar_current_fem"), error_bar=s["error_bar"],
             tier_current_full=s.get("tier_current_full"), error_bar_current_full=s.get("error_bar_current_full"), current_full_measure=s.get("current_full_measure"),
             corner_mask=s.get("corner_mask"), corner_exponent=record.get("corner_exponent"), corner_exponent_deviation=s.get("corner_exponent_deviation"), corner_exponent_consistent=s.get("corner_exponent_consistent"),
             corner_exponent_status=s.get("corner_exponent_status"), corner_exponent_no_data=s.get("corner_exponent_no_data"), corner_exponent_info_deviation=s.get("corner_exponent_info_deviation"),
             thresholds=s.get("thresholds"),
             error_bar_far=s["error_bar_far"], error_bar_near=s["error_bar_near"], gates_passed=s["gates_passed"], failed_gates=s["failed_gates"],
             flags=s["flags"], delta={k: x for k, x in d.items()}, indicators=record["nystrom"]["indicators"], solvers=record["solvers"],
             geometry_diagnostics=record.get("geometry_diagnostics"), fem_first=record.get("fem_first"), time_s=s["time_s"], peak_GB=s["peak_GB"], date=s["date"])
    clean, found = strictjson.sanitize(o)                                 # strict JSON: NaN / Inf → null; their paths stay in the record
    if found:
        clean["non_finite"] = found
    return clean
