"""Corner operations: corner mask and corner-exponent check.

Notation (Umul, Opt. Express 13, 216 (2005) §2): interior angle of the wedge 2π − ψ, n = ψ/π. If the interior angle of the polygon is α, then ψ = 2π − α, n = 2 − α/π.

1. CORNER MASK (the `outside_corners` measure of the surface current; the tier measure of the TM current on cornered shapes).
   Mask radius of corner i:   ρ_m,i = min( RHO_CORNER · λ ,  RHO_EDGE · min(L_{i−1}, L_i) )     RHO_CORNER = 0.01, RHO_EDGE = 0.1
   (L_{i−1}, L_i: lengths of the two edges at the corner). A node lies outside the mask if its distance to its ANCHOR corner (the corner of its half edge) is ρ ≥ ρ_m,
   and then it enters the measure. Reason:
     · Near a corner the field is the local wedge solution and depends only on kρ (ψ_s ∝ (kρ)^{1/n − 1}); the excluded region is therefore kept FIXED in λ
       (independent of ka): the same physical region is excluded in every case. 0.01λ: with this radius the FEM ∂u/∂n ↔ Nystrom difference was 2.2e-6 … 1.1e-5 (24 cases).
     · If an edge is shorter than λ (small ka; top of a cavity wall), a fixed radius swallows the whole edge (U 4:1 thin wall, ka = 1: wall top 0.0074λ).
       The local wedge behaviour holds for ρ ≪ min(λ, L) anyway; the radius is capped at one tenth of the edge: at most 20% of an edge is masked.
   The mask limits only the MEASURE; the density is stored at all nodes (HDF5 `current/density`, `current/speed`, `current/rho_corner`, `current/mask`).

2. CORNER-EXPONENT CHECK.
   Expected (wedge series, ϑ_m = m/n):  TM  ψ_s = ∂u/∂n ∝ ρ^{1/n − 1};   TE  u − u(corner) ∝ ρ^{min(1/n, 2)}.
     In TE the m = 0 term J_0(kρ) = 1 − (kρ)²/4 + … carries ρ² next to the constant: for 1/n > 2 (interior angle > 270°) the leading exponent is 2
     (arrow tip 300°: measured 2.000). For 1 < 1/n < 2 (interior angle 180°–270°) the terms ρ^{1/n} and ρ² have close exponents and a single-exponent fit does not separate them.
     Therefore concave corners (n < 1) in TE are DIAGNOSTIC only (`info`): the slope is written to the record but does NOT enter the flag or the `deviation` summary.
     In TM the density goes to zero at a concave corner (exponent 1/n − 1 > 0); if no reliable node is left in the band, the corner counts as 'no data' (not as failed).
   Method: on the nodes of the two half edges at the corner, a straight-line fit log|magnitude| ↔ log ρ (least squares) for each of the 8 incidence angles.
     Band: [ρ_a, 1000 ρ_a), ρ_a = 1e-13 λ (trial runs: TM deviation ≤ 1.4e-6). If the band holds unreliable nodes, it shifts outward by factors of ten
     (ρ_a = 1e-12, 1e-11, …, at most 1e-4; the upper end is cut at min(1e-2 λ, 0.01 · shorter adjacent edge): the local wedge behaviour holds for ρ ≪ min(λ, edge);
     the next term enters at the ratio (ρ / L)^{1/n}, (ρ / L)² at a 270° corner. Resonance trial, thin U ka = 0.71 TM: an unlimited band gave 8.2e-3, a band cut at 0.1 · edge 2.8e-3
     false deviation; necked cavity ka = 0.561 TM: 2.0e-2). If the band is narrower than one decade the corner is 'no data'. Reliability: in TM the solved density |ψ_s |x'|| ≥ 1e-10 · (largest of the column);
     in TE |u − u_0| ≥ 1e-7 |u_0| (u_0: node nearest to the corner). At a concave corner (n < 1) the density goes to zero at the corner (ψ_s ∝ ρ^{1/n − 1}, exponent > 0) and
     the band shifts outward by itself (L, 270°: ≈ 1e-6 λ). ≥ 6 nodes in every fit.
   Symmetry: in TE the ρ^{1/n} mode (cos ϑ_1 φ) is odd with respect to the bisector of the corner. If the shape AND the incidence are both symmetric about that bisector, its coefficient
     is zero and the leading exponent becomes min(2/n, 2) (measured). These curves (mirror-symmetric shape + incidence direction within 0.01° of the bisector) are kept out of the main statistic
     and compared with 2/n. The main statistic is the MEDIAN over the curves: occasional deviations at incidence near (but not on) the bisector do not spoil the result.
   Result: median |slope − expected| per corner; case summary = largest over the corners that enter the flag (`deviation`). Threshold `THRESHOLDS["corner_exponent"]` (1e-3; largest in trial runs 5.8e-5).
   This is a FLAG, not a gate: a case above the threshold is NOT rejected; it is written to the `flags` list. States (`tiers.corner_exponent_flag`): 'consistent', 'deviation'
   (only this one enters `flags`), 'no data' (no reliable band at any corner that enters the flag), 'not_applied' (corner-free shape).
   Not covered: the COEFFICIENT of the exponent (comparison with the exact wedge solution in v1.1); no exponent is fitted on the FEM side.
"""
import numpy as np

RHO_CORNER = 0.01        # λ
RHO_EDGE = 0.1        # fraction of the edge length
BAND_START = 1e-13       # λ
BAND_WIDTH = 1e3
BAND_START_UPPER = 1e-4    # largest ρ_a
BAND_UPPER = 1e-2        # largest upper end of the band (λ)
BAND_EDGE = 0.01      # largest upper end of the band (fraction of the shorter adjacent edge): the neighbouring corner contributes as (ρ / L)^{1/n}
BASE_TM = 1e-10       # solved density / largest of the column
BASE_TE = 1e-7        # |u − u_0| / |u_0|
MIN_NODE = 6


def mask_radii(V, wl=1.0):
    """Mask radius per corner (in units of λ = wl). V: (M, 2) vertices (vertex i → i+1 is edge i)."""
    V = np.asarray(V, float)
    edge = np.hypot(*(np.roll(V, -1, axis=0) - V).T)
    return np.minimum(RHO_CORNER * wl, RHO_EDGE * np.minimum(np.roll(edge, 1), edge))


def node_map(geo, N):
    """For GeneralPolygon nodes: anchor corner (N,), edge (N,), side (N,; 0: first half of the edge = LEAVING the corner, 1: second half = ENTERING the corner)."""
    nk = geo._nk(N)
    M = geo.M
    anchor = np.zeros(N, int); edge = np.zeros(N, int); side = np.zeros(N, int)
    i0 = 0
    for i in range(M):
        ns = int(nk[i])
        first = ((np.arange(ns) + 0.5) * 2 * np.pi / ns) <= np.pi
        anchor[i0:i0 + ns] = np.where(first, i, (i + 1) % M)
        edge[i0:i0 + ns] = i
        side[i0:i0 + ns] = np.where(first, 0, 1)
        i0 += ns
    return anchor, edge, side


def mask_node(geo, N, wl=1.0):
    """Mask radius ρ_m per node (N,). Zero on a corner-free curve (no mask)."""
    if getattr(geo, "vertices", None) is None:
        return np.zeros(N)
    anchor, _, _ = node_map(geo, N)
    return mask_radii(geo.V, wl)[anchor]


def _slope(lr, lv):
    A = np.c_[lr, np.ones_like(lr)]
    c, *_ = np.linalg.lstsq(A, lv, rcond=None)
    return float(c[0])


def _band_select(rho, reliable, upper=BAND_UPPER):
    """Sliding band for the nodes of a half edge (ρ, reliability). `upper`: limit of the upper end of the band (λ). Returns: (ρ_a, ρ_b, mask) or None.
    The band must be at least one decade wide (ρ_b ≥ 10 ρ_a)."""
    ra = BAND_START
    while ra <= BAND_START_UPPER * (1 + 1e-9):
        rb = min(ra * BAND_WIDTH, upper)
        if rb < 10.0 * ra:
            return None
        m = (rho >= ra) & (rho < rb)
        if m.sum() >= MIN_NODE and np.all(reliable[m]):
            return ra, rb, m
        ra *= 10.0
    return None


def corner_exponent(geo, N, dens, speed, rho, pol, phi0, wl=1.0):
    """Corner-exponent check. dens (N × m): SOLVED density (TM: ψ_s|x'|; TE: u), m incidence angles; speed = |x'|; rho: distance to the anchor corner (in units of λ = wl).
    Returns: dict(deviation, corners=[…], unmeasurable, band, …). None on a corner-free curve."""
    if getattr(geo, "vertices", None) is None:
        return None
    from ..bie.geometry import corner_info
    V = geo.V; M = geo.M
    kb = corner_info(V)
    anchor, edge, side = node_map(geo, N)
    rl = rho / wl
    edge_fr = np.hypot(*(np.roll(V, -1, axis=0) - V).T)                                     # edge i: vertex i → i + 1
    upper_corner = np.minimum(BAND_UPPER, BAND_EDGE * np.minimum(np.roll(edge_fr, 1), edge_fr) / wl)  # local wedge region: ρ ≪ min(λ, adjacent edge)
    large = np.max(np.abs(dens), axis=0)
    phi0 = np.atleast_1d(np.asarray(phi0, float))
    corners = []
    for c in range(M):
        n = float(kb["n"][c])
        expected = (1.0 / n - 1.0) if pol == "TM" else min(1.0 / n, 2.0)
        info = bool(pol == "TE" and n < 1.0 - 1e-9)                                         # TE, concave corner: diagnostic only (close exponents)
        e1 = V[(c - 1) % M] - V[c]; e2 = V[(c + 1) % M] - V[c]
        b = e1 / np.hypot(*e1) + e2 / np.hypot(*e2); b = b / np.hypot(*b)                   # bisector of the corner
        W = V - V[c]; Wy = 2 * np.outer(W @ b, b) - W                                       # mirror image of the shape about the bisector line
        shape_symmetric = bool(all(np.min(np.hypot(*(W - w).T)) < 1e-9 * np.max(np.hypot(*W.T)) for w in Wy))
        slopes, sim_slopes, bands, nodes = [], [], [], []
        for y_ in (0, 1):
            idx = np.nonzero((anchor == c) & (side == y_))[0]
            idx = idx[np.argsort(rl[idx])]                                                    # order moving away from the corner
            r = rl[idx]
            for j in range(dens.shape[1]):
                y = dens[idx, j]
                if pol == "TM":
                    magnitude = np.abs(y) / speed[idx]
                    rel = np.abs(y) >= BASE_TM * large[j]
                else:
                    u0 = y[0]
                    magnitude = np.abs(y - u0)
                    rel = magnitude >= BASE_TE * max(abs(u0), 1e-300)
                select = _band_select(r, rel & (magnitude > 0), float(upper_corner[c]))
                if select is None:
                    continue
                ra, rb, m = select
                e = _slope(np.log(r[m]), np.log(magnitude[m]))
                angle = float(np.degrees(np.arccos(min(1.0, abs(b[0] * np.cos(phi0[j]) + b[1] * np.sin(phi0[j]))))))
                if pol == "TE" and shape_symmetric and angle < 0.01:
                    sim_slopes.append(e)
                else:
                    slopes.append(e); bands.append(ra); nodes.append(int(m.sum()))
        record = dict(vertices=int(c), interior_angle_deg=float(kb["interior_angle_deg"][c]), n=n, expected=expected, curve=len(slopes), info=info)
        if slopes:
            sp = np.abs(np.array(slopes) - expected)
            record.update(slope_median=float(np.median(slopes)), deviation_median=float(np.median(sp)), deviation_max=float(np.max(sp)),
                         band_start=float(np.median(bands)), band_start_max=float(np.max(bands)), node_median=int(np.median(nodes)))
        if sim_slopes:
            record.update(symmetric_curve=len(sim_slopes), symmetric_slope_median=float(np.median(sim_slopes)), symmetric_expected=min(2.0 / n, 2.0),
                         symmetric_deviation=float(np.median(np.abs(np.array(sim_slopes) - min(2.0 / n, 2.0)))))
        corners.append(record)
    measure = [k["deviation_median"] for k in corners if "deviation_median" in k and not k["info"]]
    no_data = int(sum(("deviation_median" not in k) and not k["info"] for k in corners))
    diag = [k["deviation_median"] for k in corners if "deviation_median" in k and k["info"]]
    return dict(deviation=(float(np.max(measure)) if measure else None), corner_count=int(M), unmeasurable=no_data, no_data=no_data, measured=len(measure),
                info_corner=int(sum(k["info"] for k in corners)), info_deviation=(float(np.max(diag)) if diag else None),
                band=dict(start=BAND_START, width=BAND_WIDTH, upper=BAND_UPPER, upper_edge_ratio=BAND_EDGE, base_TM=BASE_TM, base_TE=BASE_TE, min_node=MIN_NODE),
                measure="median |slope − expected| per corner (8 angles of incidence × 2 half edges); summary: the largest value over the corners that enter the flag (concave TE corners are diagnostic only: info_deviation)",
                corners=corners)
