"""Near-field grid (task Y).

Grid: 128 × 128, [−1.6a, 1.6a]² (scaled to the scatterer; cell centres). The input channels (Re u_i, Im u_i, mask, x/a, y/a) are built in closed form
from φ0 and the grid; stored: scattered field u_s (0 outside the mask), mask (1: outside the scatterer AND ≥ 0.004 a from the boundary) and the φ0 list.

Evaluation: the base-level solved density of Nystrom (TM: ψ|x'|, TE: u) is summed with the production function (`indicators.near_many`). The only difference:
the node refinement fold is chosen PER POINT. With the distance r_ij of point i to source node j and the local spacing h_j of that node, the smallest fold ∈ {1, 2, 4, …} with
    ρ_i(fold) = fold · min_j r_ij / h_j ≥ MARGIN (= 8)
is used (in production `fold_select` applies the same margin with the LARGEST node spacing and the SMALLEST distance of the set; on the grid this
would sum 15 000 points far from the boundary with the finest nodes for nothing). Points that miss the margin even at FOLD_MAX leave the mask (count in the record).
The checks are in `pipeline.py`: difference from the production function at the same points, fold × 2 difference, FEM comparison (measurement sets `grid`, `grid_near`).
"""
import numpy as np
from ..verification.indicators import near_many, inside, _distance, boundary_polygon

NG, LK = 128, 1.6
D_MASK = 0.004         # in units of a
MARGIN = 8.0               # same margin as `indicators.fold_select`
FOLD_MAX = 256
N_SAMPLE_NEAR, N_SAMPLE_FAR = 64, 192
BAND_NEAR = 0.05       # a; 'near band': D_MASK ≤ d < BAND_NEAR


def grid_xy(a):
    g = (np.arange(NG) + 0.5) / NG * 2 * LK * a - LK * a
    return np.meshgrid(g, g, indexing="xy")


def flagged_distance(geo, X, Y, M_coarse=512, M_fine=8192, band=None):
    """Signed distance to the boundary (outside +), from the geometry object. Exact for a polygon (distance to the edges). For a smooth curve the
    boundary is approximated by an M-point polygon: first M_coarse, then M_fine at points whose coarse distance is below `band` (chord deviation ≈ (Δs)² / 8R; ≤ 1e-5 a at M_fine)."""
    P = np.c_[np.asarray(X, float).ravel(), np.asarray(Y, float).ravel()]
    V, true = boundary_polygon(geo, M_coarse)
    d = np.empty(len(P)); inner = np.empty(len(P), bool)
    for i0 in range(0, len(P), 2048):
        d[i0:i0 + 2048] = _distance(P[i0:i0 + 2048], V); inner[i0:i0 + 2048] = inside(P[i0:i0 + 2048], V)
    if not true:
        Vi, _ = boundary_polygon(geo, M_fine)
        scale = float(np.max(np.hypot(V[:, 0], V[:, 1])))
        near = np.nonzero(d < (0.1 * scale if band is None else band))[0]
        for i0 in range(0, len(near), 256):
            s = near[i0:i0 + 256]
            d[s] = _distance(P[s], Vi); inner[s] = inside(P[s], Vi)
    return np.where(inner, -d, d).reshape(np.shape(X))


class Holder:
    """Stands in for the Nystrom object as far as `indicators.refine_many` / `near_many` need it (no matrix, no LU): geo, N, k, d, speed."""

    def __init__(self, geo, N, k):
        self.geo, self.N, self.k = geo, int(N), float(k)
        self.d = geo.node(self.N)
        self.speed = np.hypot(self.d["xp"][0], self.d["xp"][1])


def _ratio(keep, fold, X, Y, element=4e6):
    """ρ_i = min_j r_ij / h_j on fold × N nodes (h_j = |x'(t_j)| · 2π / (fold N))."""
    du = keep.geo.node(keep.N * fold)
    xs = du["ax"] + du["ox"]; ys = du["ay"] + du["oy"]
    ih = (keep.N * fold) / (2 * np.pi * np.maximum(np.hypot(du["xp"][0], du["xp"][1]), 1e-300))
    out = np.empty(len(X))
    segment = int(max(1, element // len(xs)))
    for i0 in range(0, len(X), segment):
        sl = slice(i0, i0 + segment)
        r = np.hypot(X[sl, None] - xs[None, :], Y[sl, None] - ys[None, :])
        # corner nodes with h_j → 0 (Kress grading) increase the ratio; the worst nodes are the sparse ones in between
        out[sl] = np.min(r * np.minimum(ih, 1e300)[None, :], axis=1)
    return out


def area(keep, pol, Dens, X, Y, margin=MARGIN, fold_max=FOLD_MAX, threads=1, fold_factor=1):
    """u_s (point × m), each point with its own refinement fold. Returns: (us, fold (per point; 0: margin not met, value 0), summary).
    fold_factor: factor on the selected fold (check: 2 → 'fold × 2' difference)."""
    X = np.asarray(X, float).ravel(); Y = np.asarray(Y, float).ravel()
    Dens = np.asarray(Dens)
    us = np.zeros((len(X), Dens.shape[1]), complex)
    folds = np.zeros(len(X), int)
    remaining = np.arange(len(X))
    fold = 1
    count = {}
    while len(remaining) and fold <= fold_max:
        rho = _ratio(keep, fold, X[remaining], Y[remaining])
        ok = rho >= margin
        select = remaining[ok]
        if len(select):
            folds[select] = fold
            count[fold] = int(len(select))
            kk = fold * fold_factor
            if threads > 1 and len(select) > 256:
                from concurrent.futures import ThreadPoolExecutor
                chunks = np.array_split(select, threads)
                with ThreadPoolExecutor(threads) as ex:
                    for s, u in zip(chunks, ex.map(lambda s: near_many(keep, pol, Dens, X[s], Y[s], fold=kk), chunks)):
                        us[s] = u
            else:
                us[select] = near_many(keep, pol, Dens, X[select], Y[select], fold=kk)
        remaining = remaining[~ok]
        fold *= 2
    return us, folds, dict(fold_counts={str(k): v for k, v in count.items()}, margin_failing=int(len(remaining)), margin=margin, fold_max=fold_max)


def sample_select(case, a, X, Y, d, mask, R_upper, rng):
    """Grid sample for the FEM comparison (two measurement sets), from the mask = 1 points inside the FEM air region (ρ ≤ R_upper):
    `grid_near`: D_MASK a ≤ d < BAND_NEAR a (at most 64), `grid`: d ≥ BAND_NEAR a (at most 192). Returns: ({name: (X, Y)}, {name: smallest distance}, {name: flat indices})."""
    rho = np.hypot(X, Y)
    consistent = mask & (rho <= R_upper)
    N, D, I = {}, {}, {}
    for name, select, n in (("grid_near", consistent & (d < BAND_NEAR * a), N_SAMPLE_NEAR), ("grid", consistent & (d >= BAND_NEAR * a), N_SAMPLE_FAR)):
        ix = np.flatnonzero(select.ravel())
        if len(ix) == 0:
            continue
        if len(ix) > n:
            ix = np.sort(rng.choice(ix, n, replace=False))
        N[name] = (X.ravel()[ix].copy(), Y.ravel()[ix].copy())
        D[name] = float(np.min(d.ravel()[ix]))
        I[name] = ix
    return N, D, I
