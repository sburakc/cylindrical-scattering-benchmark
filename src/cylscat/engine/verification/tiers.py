"""Error bar and tier assignment.

The tier is a level of EVIDENCE: Tier 0 measured error (exact solution), Tier 1 estimated upper bound (two solvers: δ_c + δ_F), Tier 2 convergence estimate
(single solver). None of them is a proven bound.

Thresholds: FROZEN after a trial set of 84 cases. The gate thresholds kept their initial values; the only change is `tier2_floor`
(1e-12 → 1e-10). Every record carries the thresholds in force at assignment (`verification.thresholds`);
records stamped with the initial values keep every tier when restamped with the frozen values (measured).

TIER 2 BAR — FINAL (formula E):
    bar_tier2 = max( 2 · max(δ_s, δ_η) , κ₁ · ε , 1e-11 )      (κ₁: Nystrom condition number, ε = 2.22e-16)
  Measured: covers 500 of 500 independent measurements in 156 cases, smallest margin 1.98 (old definition 479 / 500, margin 0.29). The paragraph below gives the reason
  for the first (trial) definition; it stays for the record.
  Trial correction: bar_tier2 = max( 1.2 · max(δ_s, δ_η) , 1e-12 )
  Why: the old definition max(δ_s, δ_η) understated the measured error on the round-off plateau (Tier 0 circle 16 / 16; ratio 0.35–0.92): the COMMON round-off
  component of two levels is invisible in their difference. The factor 1.2 is for the convergent region (if successive differences shrink ≥ 10 times, the error of level N is ≤ δ_s · ratio/(ratio − 1) ≈ 1.11 δ_s);
  the 1e-12 floor is for the plateau (Tier 0 circle measured error ≤ 7.7e-14, ka ≤ 400).
  TWO SEPARATE FLOORS, not to be confused:
    `tier2_floor` = 1e-10       part of the ASSIGNMENT rule (gate): if δ_s ≤ 1e-10 the condition 'successive differences shrink ≥ 10 times' is NOT required (on the plateau the ratio ≈ 1 and is meaningless).
    `tier2_bar_floor` = 1e-12  only a lower bound on the WRITTEN NUMBER; it accepts or rejects no case (six decades below the Tier 2 threshold 1e-6).
  Order (formula E): tier2_bar_floor (1e-11) < tier2_floor (1e-10) < Tier 2 threshold (1e-6). The threshold comparison uses the NEW bar (bar_tier2 ≤ 1e-6); the ratio condition uses the raw δ_s.
  Not covered: for polygons (κ₁ ≈ 1e5 … 1e6) the true error on the plateau cannot be measured (no exact solution); the 1e-12 floor is an estimate there.

Tier of the surface current: ε_current = weighted L2 difference of the surface density (TM: ψ = ∂u/∂n, TE: u).
  TE and corner-free TM: L2(ds), whole boundary (`full`). `tier_current` = `tier_current_full`.
  Cornered TM: ψ is singular at a corner as ρ^{1/n − 1}; the corner dominates the L2(ds) norm and the FEM derivative does not hold there (measured). Two separate labels:
    `tier_current`      MASKED current: L2(ds) over the nodes outside the corner mask (`outside_corners`; mask in `corners.py`: ρ ≥ min(0.01λ, 0.1 · shorter adjacent edge)).
                       Tier 1: FEM ∂u/∂n ↔ Nystrom, if δ_c + δ_F ≤ 1e-5; otherwise Tier 2 (Nystrom self-convergence + η).
    `tier_current_full` WHOLE BOUNDARY: L2(dt) norm of the solved density ψ|x'| (`weighted`; the |x'| weight suppresses the corner). Tier 2 only (comparison with the second solver
                       does not set a tier in this norm: the weight is specific to the Nystrom parametrization).
  Tier 0: circle, 30-digit series. Cornered cases also get the corner-exponent check (`corners.corner_exponent`): threshold `corner_exponent`; above it a FLAG (not a rejection).
"""
from .corners import RHO_CORNER, RHO_EDGE                          # corner mask (backward compatibility: `tiers.RHO_CORNER`)

THRESHOLDS = dict(tier0=1e-10, tier1=1e-5, tier2=1e-6,                       # bar thresholds
            optical=1e-8, S_unitarity=1e-8, reciprocity=1e-8,   # gates
            interior_curve=1e-6, endpoints=1e-6,
            tier2_ratio=10.0, tier2_floor=1e-10,                      # ratio of successive differences; if δ_s ≤ tier2_floor no ratio is required (round-off plateau:
                                                              # on the plateau δ_s ≤ 1.1e-12, κ₁ε ≤ 2.0e-10 in trial runs; the ratio ≈ 1 there and is meaningless; with 1e-12, 1 false rejection was measured)
            tier2_bar_factor=2.0, tier2_bar_floor=1e-11,         # Tier 2 bar = max(2 · max(δ_s, δ_η), κ₁ε, 1e-11) (formula E, final;
            tier2_bar_kappa=1.0,                                # basis: covers 500 / 500 measurements, smallest margin 1.98)
            tier2_bar_definition="max(2 * max(delta_self, delta_eta), kappa_1 * eps, 1e-11)",
            corner_exponent=1e-3)                                    # corner-exponent flag: median |slope − expected| per corner (largest in trial runs 5.8e-5)


EPS = 2.220446049250313e-16                                    # machine epsilon of double precision


def tier2_bar(d_self, eta, threshold=THRESHOLDS, kappa=None):
    """Tier 2 bar (formula E): max(tier2_bar_factor · max(δ_s, δ_η), tier2_bar_kappa · κ₁ · ε, tier2_bar_floor).
    κ₁ = condition number of the Nystrom system (`indicators.kappa`); if it is missing, or the threshold dict has no tier2_bar_kappa (old records), the term is dropped."""
    c = max(threshold.get("tier2_bar_factor", 1.0) * max(d_self, eta), threshold.get("tier2_bar_floor", 0.0))
    kk = threshold.get("tier2_bar_kappa", 0.0)
    if kk and kappa is not None and kappa == kappa:
        c = max(c, kk * kappa * EPS)
    return c


def gates(ind, threshold=THRESHOLDS):
    """Indicator gates. Returns: (passed, list of failed gates). NaN (no points) does not fail a gate."""
    remaining = []
    for name in ("optical", "S_unitarity", "reciprocity", "interior_curve", "endpoints"):
        v = ind.get(name)
        if v is not None and v == v and v > threshold[name]:
            remaining.append(name)
    return len(remaining) == 0, remaining


def _tier2_test(d_self, coarse, eta, threshold, kappa=None):
    """Tier 2 criterion: bar (`tier2_bar`, formula E) ≤ threshold and successive differences shrink at least tier2_ratio times (no ratio required if δ_s ≤ tier2_floor).
    Returns: (held, bar)."""
    if d_self is None or eta is None:
        return False, None
    c2 = tier2_bar(d_self, eta, threshold, kappa)
    ratio_ok = (d_self <= threshold["tier2_floor"]) or (coarse is not None and d_self > 0 and coarse / d_self >= threshold["tier2_ratio"])
    return bool(c2 <= threshold["tier2"] and ratio_ok), c2


def tier_current_assign(da, pol, cornered, tau=0.0, threshold=THRESHOLDS, kappa=None):
    """Tier of the surface current. da = delta['current']: {self, self_coarse, eta, [exact], [cross], [F]}, each {full, outside_corners, weighted}.
    Returns: dict(tier_current, error_bar_current, current_measure, tier_current_full, error_bar_current_full, current_full_measure,
                [error_bar_current_fem]: masked FEM bar δ_c + δ_F for cornered TM (in the record whether or not Tier 1 holds)).
    Cornered TM: `tier_current` is for the MASKED current (measure `outside_corners`), `tier_current_full` for the whole boundary (measure `weighted`, Tier 2 only).
    In the other cases (TE; corner-free TM) the two are the same (measure `full`)."""
    if not da:
        return dict(tier_current="unassigned", error_bar_current=None, current_measure=None, tier_current_full="unassigned", error_bar_current_full=None, current_full_measure=None)
    cornered_tm = (pol == "TM" and cornered)
    g = lambda name, o: (da.get(name) or {}).get(o)

    def assign(measure, fem_tier):
        fold, bar, fem = "rejected", None, None
        if g("exact", measure) is not None:
            bar = g("exact", measure) + tau
            return ("tier0" if bar <= threshold["tier0"] else "rejected"), bar, None
        if g("cross", measure) is not None and g("F", measure) is not None:
            fem = g("cross", measure) + g("F", measure)
            if fem_tier and fem <= threshold["tier1"]:
                return "tier1", fem, fem
        held, c2 = _tier2_test(g("self", measure), g("self_coarse", measure), g("eta", measure), threshold, kappa)
        if held:
            fold, bar = "tier2", c2
        else:
            bar = c2
        return fold, bar, fem

    if cornered_tm:
        fold, bar, fem = assign("outside_corners", True)
        fold_t, bar_t, _ = assign("weighted", False)
        out = dict(tier_current=fold, error_bar_current=bar, current_measure="outside_corners", tier_current_full=fold_t, error_bar_current_full=bar_t, current_full_measure="weighted")
        if fem is not None:
            out["error_bar_current_fem"] = fem
    else:
        fold, bar, _ = assign("full", True)
        out = dict(tier_current=fold, error_bar_current=bar, current_measure="full", tier_current_full=fold, error_bar_current_full=bar, current_full_measure="full")
    return out


def tier_assign(delta, ind, threshold=THRESHOLDS, pol=None, cornered=None):
    """delta: {"self": {"far":…, "near":…}, "self_coarse": {…}, "eta": {…}, "exact": {…} | None, "cross": {…} | None,
               "F": {"far":…, "near":…} | None, "tau": float, ["current": {…}]}
    Returns: dict(tier_far, tier_near, error_bar_far, error_bar_near, tier, error_bar, gates_passed, failed_gates, flags,
                tier_current, error_bar_current, current_measure)."""
    passed, remaining = gates(ind, threshold)
    kappa = (ind or {}).get("kappa")                           # κ₁ε term of the Tier 2 bar (formula E)
    out = dict(gates_passed=passed, failed_gates=remaining, flags=[])
    rank = {"tier0": 0, "tier1": 1, "tier2": 2, "rejected": 3}
    for area in ("far", "near"):
        d_self = delta["self"].get(area); coarse = (delta.get("self_coarse") or {}).get(area); eta = (delta.get("eta") or {}).get(area)
        fold, bar = "rejected", None
        if delta.get("exact") and delta["exact"].get(area) is not None:
            bar = delta["exact"][area] + delta.get("tau", 0.0)
            fold = "tier0" if bar <= threshold["tier0"] else "rejected"
        elif delta.get("cross") and delta["cross"].get(area) is not None and delta.get("F") and delta["F"].get(area) is not None:
            bar = delta["cross"][area] + delta["F"][area]
            if bar <= threshold["tier1"]:
                fold = "tier1"
                if d_self is not None and d_self > delta["cross"][area]:
                    out["flags"].append(f"{area}: δ_s > δ_c (manual inspection)")
            else:
                out["flags"].append(f"{area}: FEM disagrees (δ_c + δ_F = {bar:.1e} > {threshold['tier1']:.0e})")
        if fold == "rejected" and not (delta.get("exact") and delta["exact"].get(area) is not None):
            held, c2 = _tier2_test(d_self, coarse, eta, threshold, kappa)
            if held:
                fold, bar = "tier2", c2
            elif bar is None:
                bar = c2
        if not passed:
            fold = "rejected"
        out["tier_" + area] = fold
        out["error_bar_" + area] = bar
    # case level: the worse of the two fields
    out["tier"] = max((out["tier_far"], out["tier_near"]), key=lambda s: rank[s])
    bar_v = [c for c in (out["error_bar_far"], out["error_bar_near"]) if c is not None]
    out["error_bar"] = max(bar_v) if bar_v else None
    # surface current (its own tier per field; does NOT affect the case tier)
    if pol is None or delta.get("current") is None:
        out.update(tier_current="unassigned", error_bar_current=None, current_measure=None, tier_current_full="unassigned", error_bar_current_full=None, current_full_measure=None)
    else:
        cur = tier_current_assign(delta["current"], pol, bool(cornered), tau=delta.get("tau", 0.0), threshold=threshold, kappa=kappa)
        if not passed:
            cur["tier_current"] = "rejected"; cur["tier_current_full"] = "rejected"
        out.update(cur)
    return out


def corner_exponent_flag(ku, threshold=THRESHOLDS):
    """Result of the corner-exponent check (`corners.corner_exponent`) → (consistent, flag text | None, state). It is a FLAG: it does not change the tier and produces no rejection.
    state: 'consistent' | 'deviation' (only this one enters `flags`) | 'no data' (no reliable band at the corners that enter the flag; NOT counted as failed) | 'not_applied'."""
    if not ku:
        return None, None, "not_applied"
    if ku.get("deviation") is None:
        return None, None, "no data"
    if ku["deviation"] > threshold["corner_exponent"]:
        return False, f"corner exponent deviation {ku['deviation']:.1e} > {threshold['corner_exponent']:.0e}", "deviation"
    return True, None, "consistent"
