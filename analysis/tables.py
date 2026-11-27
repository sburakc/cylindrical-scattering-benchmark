"""Tables and counts of the article that follow from the case summaries alone.

    python analysis/tables.py --core DATA/v1.0 [--ml DATA/ml_v1.0] [--out analysis/output/tables.json]

Inputs: the summary file `cases.jsonl` of each data folder (one JSON line per case; no HDF5 file is opened).
Outputs (printed and written to --out as strict JSON):
  * counts: cases, tiers, range of ka, cases without a finite element solution, cases whose bar rests on two solvers or on the
    exact series (Tier 0 and Tier 1), tiers of the far field, of the near field and of the current;
  * the table "Distribution of the tiers per family" (core set by family, machine-learning set by subfamily): counts per tier and
    the median and the largest Tier 1 bar;
  * the table "Measured differences of the Tier 1 cases of the core set": median, 95th percentile and largest value over all the
    Tier 1 cases, and the median per family, of delta_s, delta_eta, kappa_1 eps, delta_c, delta_F and its classes, and of the bar;
    the class that sets delta_F; the number of cases with delta_F > delta_c.
  * the table "The ten largest error bars of each set": the cases with the largest bar (bar = max(far, near)), the field that
    sets the bar, and delta_c (largest over the measurement sets in the ML set) and delta_F of that field;
  * the table of the computational cost of the core set (and of the ML set) per value of ka: Nystrom nodes N of the base level
    and N_fine of the finest level (the largest dense system, one unknown per node), time and peak memory of the Nystrom part
    (solvers.nystrom: the three levels and the second eta), degrees of freedom of the finite element solution (all and free),
    time of its base run and peak memory (solvers.fem; cases with a finite element run only), and the wall time and peak memory of
    the whole case (time_s, peak_GB); median and largest value. Peak memory is the peak resident set of the process up to the end
    of that part (the Nystrom part runs first). The platform of each case is counted (field `machine` of the rerun cases).
The value of a case is the larger of its far-field and near-field values, as for the error bar of a case.
Percentiles use linear interpolation (as numpy.percentile). Only the standard library is needed.
"""
import argparse, collections, json, math, os, statistics, sys

FIELDS = ("far", "near")
TIERS = ("tier0", "tier1", "tier2")


def read_cases(folder):
    with open(os.path.join(folder, "cases.jsonl"), encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]


def percentile(x, q):
    x = sorted(x)
    k = (len(x) - 1) * q / 100.0
    i = int(math.floor(k)); j = min(i + 1, len(x) - 1)
    return x[i] + (x[j] - x[i]) * (k - i)


def stats(x):
    x = [v for v in x if v is not None]
    if not x:
        return None
    return dict(n=len(x), median=statistics.median(x), p95=percentile(x, 95), largest=max(x), smallest=min(x))


def both_fields(d):
    """Larger of the far-field and near-field values of a {far, near} dictionary (None if absent)."""
    if not d:
        return None
    v = [d.get(a) for a in FIELDS if d.get(a) is not None]
    return max(v) if v else None


def counts(V):
    tier = collections.Counter(v["tier"] for v in V)
    out = dict(cases=len(V), tier={t: tier.get(t, 0) for t in TIERS},
               ka_smallest=min(v["ka"] for v in V), ka_largest=max(v["ka"] for v in V),
               ka_below_1=sum(1 for v in V if v["ka"] < 1),
               without_fem=sum(1 for v in V if not v.get("fem_ran")),
               bar_two_solvers_or_exact=tier.get("tier0", 0) + tier.get("tier1", 0))
    out["bar_two_solvers_or_exact_percent"] = 100.0 * out["bar_two_solvers_or_exact"] / len(V)
    for key in ("tier_far", "tier_near", "tier_current", "tier_current_full"):
        c = collections.Counter(v.get(key) for v in V)
        out[key] = {t: c.get(t, 0) for t in TIERS}
    t1 = [v["error_bar"] for v in V if v["tier"] == "tier1"]
    out["tier1_bar"] = stats(t1)
    out["tier1_bar_above_1e-6"] = sum(1 for b in t1 if b > 1e-6)
    return out


def tier_table(V, key):
    rows = collections.OrderedDict()
    for g in sorted(set(v[key] for v in V)):
        W = [v for v in V if v[key] == g]
        c = collections.Counter(v["tier"] for v in W)
        b = stats([v["error_bar"] for v in W if v["tier"] == "tier1"])
        rows[g] = dict(cases=len(W), **{t: c.get(t, 0) for t in TIERS},
                       tier1_bar_median=b["median"] if b else None, tier1_bar_largest=b["largest"] if b else None)
    return rows


def budget_table(V):
    K1 = [v for v in V if v["tier"] == "tier1"]

    def quantities(v):
        D = v["delta"]; Fd = D.get("F_detail") or {}
        return collections.OrderedDict(
            delta_s=both_fields(D.get("self")), delta_eta=both_fields(D.get("eta")),
            kappa_eps=v["indicators"].get("kappa_eps"), delta_c=both_fields(D.get("cross")),
            delta_F=both_fields(D.get("F")), delta_p=both_fields(Fd.get("p-1")), delta_PML=both_fields(Fd.get("pml")),
            delta_g=both_fields(Fd.get("spl/2")), eps_1=v["error_bar"])

    Q = [(v, quantities(v)) for v in K1]
    if not Q:
        return dict(tier1_cases=0)
    names = list(Q[0][1].keys())
    out = dict(tier1_cases=len(K1),
               all={n: stats([q[n] for _, q in Q]) for n in names},
               family={f: {n: stats([q[n] for v, q in Q if v["family"] == f]) for n in names}
                       for f in sorted(set(v["family"] for v in K1))},
               family_cases=dict(collections.Counter(v["family"] for v in K1)))
    # consistency of the record: bar = delta_c + delta_F per field, case bar = larger field bar
    dev = dict(bar_equals_sum=0.0, case_bar_equals_field_bar=0.0)
    dominant = collections.Counter(); F_above_c = 0
    for v, q in Q:
        D = v["delta"]; Fd = D["F_detail"]
        for a in FIELDS:
            s = D["cross"][a] + D["F"][a]
            dev["bar_equals_sum"] = max(dev["bar_equals_sum"], abs(v["error_bar_" + a] - s) / s)
        hb = max(v["error_bar_far"], v["error_bar_near"])
        dev["case_bar_equals_field_bar"] = max(dev["case_bar_equals_field_bar"], abs(v["error_bar"] - hb) / hb)
        a = "far" if v["error_bar_far"] >= v["error_bar_near"] else "near"
        k = max((k for k in Fd if Fd[k].get(a) is not None), key=lambda k: Fd[k][a])
        dominant[Fd[k]["category"]] += 1
        F_above_c += D["F"][a] > D["cross"][a]
    out.update(record_checks=dev, delta_F_dominant_class=dict(dominant), delta_F_above_delta_c=F_above_c)
    return out


def largest_bars(V, n=10):
    """The n cases with the largest bar; field that sets the bar and its delta_c and delta_F (same rule as the figure of all bars)."""
    rows = []
    for v in sorted(V, key=lambda v: -v["error_bar"])[:n]:
        a = "far" if (v.get("error_bar_far") or 0) >= (v.get("error_bar_near") or 0) else "near"
        D = v["delta"]
        dc = (D.get("cross_detail") or {}).get(a)
        if isinstance(dc, dict):
            dc = max(dc.values())
        rows.append(dict(case_id=v["case_id"], family=v["family"], subfamily=v.get("subfamily"), shape=v["shape"], ka=v["ka"],
                         polarization=v["polarization"], tier=v["tier"], bar=v["error_bar"], bar_far=v.get("error_bar_far"),
                         bar_near=v.get("error_bar_near"), field=a, delta_c=dc, delta_F=(D.get("F") or {}).get(a),
                         slice=v.get("slice"), fem_ran=v.get("fem_ran")))
    return rows


def _med_max(x):
    x = [float(v) for v in x if v is not None]
    return None if not x else dict(n=len(x), median=statistics.median(x), largest=max(x))


def cost_table(V):
    """Computational cost per value of ka (rows: the grid values of ka, then ka = 400 and the resonance slice when present).
    Cases that were rerun on another machine (field `machine` of the record) form separate rows "<ka> (rerun)", so the rows
    without this suffix hold only the production machine, as in the table of the article (the 40 cases at ka = 200 of version 1.0)."""
    groups = collections.OrderedDict()
    for v in sorted(V, key=lambda v: (v.get("slice") == "resonance", v["ka"], bool(v.get("machine")))):
        key = "resonance" if v.get("slice") == "resonance" else f"{v['ka']:g}"
        if v.get("machine"):
            key += " (rerun)"
        groups.setdefault(key, []).append(v)
    out = collections.OrderedDict()
    for key, W in groups.items():
        ny = [(v.get("solvers") or {}).get("nystrom") or {} for v in W]
        fe = [(v.get("solvers") or {}).get("fem") or {} for v, ran in ((v, v.get("fem_ran")) for v in W) if ran]
        out[key] = dict(cases=len(W), ka_smallest=min(v["ka"] for v in W), ka_largest=max(v["ka"] for v in W),
                        nystrom_N=_med_max([x.get("N") for x in ny]), nystrom_N_fine=_med_max([x.get("N_fine") for x in ny]),
                        nystrom_time_s=_med_max([x.get("time_s") for x in ny]), nystrom_peak_GB=_med_max([x.get("peak_GB") for x in ny]),
                        fem_cases=len(fe), fem_ndof=_med_max([x.get("ndof") for x in fe]), fem_free_dofs=_med_max([x.get("n_free_dofs") for x in fe]),
                        fem_time_s=_med_max([x.get("t_total") for x in fe]), fem_peak_GB=_med_max([x.get("peak_GB") for x in fe]),
                        case_time_s=_med_max([v.get("time_s") for v in W]), case_peak_GB=_med_max([v.get("peak_GB") for v in W]),
                        rerun_cases_with_machine_field=sum(1 for v in W if v.get("machine")))
    return out


def print_cost_table(title, rows):
    def mm(d, f="{:.0f}"):
        return "--" if not d else (f.format(d["median"]) + "/" + f.format(d["largest"]))
    print(f"\n{title} (median/largest)\n{'ka':>9s} {'cases':>5s} {'N':>11s} {'N_fine':>11s} {'Nys s':>13s} {'Nys GB':>11s} "
          f"{'FEM':>4s} {'FEM dof':>17s} {'FEM s':>13s} {'FEM GB':>11s} {'case s':>13s} {'case GB':>11s}")
    for k, r in rows.items():
        print(f"{k:>9s} {r['cases']:5d} {mm(r['nystrom_N']):>11s} {mm(r['nystrom_N_fine']):>11s} {mm(r['nystrom_time_s'], '{:.1f}'):>13s} "
              f"{mm(r['nystrom_peak_GB'], '{:.2f}'):>11s} {r['fem_cases']:4d} {mm(r['fem_ndof']):>17s} {mm(r['fem_time_s'], '{:.1f}'):>13s} "
              f"{mm(r['fem_peak_GB'], '{:.2f}'):>11s} {mm(r['case_time_s'], '{:.1f}'):>13s} {mm(r['case_peak_GB'], '{:.2f}'):>11s}")


def print_tier_table(title, rows):
    print(f"\n{title}\n{'group':10s} {'cases':>6s} {'tier0':>6s} {'tier1':>6s} {'tier2':>6s} {'T1 median':>10s} {'T1 largest':>10s}")
    for g, r in rows.items():
        med = f"{r['tier1_bar_median']:.2e}" if r["tier1_bar_median"] is not None else "--"
        big = f"{r['tier1_bar_largest']:.2e}" if r["tier1_bar_largest"] is not None else "--"
        print(f"{g:10s} {r['cases']:6d} {r['tier0']:6d} {r['tier1']:6d} {r['tier2']:6d} {med:>10s} {big:>10s}")


def print_largest(title, rows):
    print(f"\n{title}\n{'shape':16s} {'ka':>9s} pol {'tier':5s} {'bar':>9s} field {'delta_c':>9s} {'delta_F':>9s}")
    for r in rows:
        e = lambda x: "--" if x is None else f"{x:.2e}"
        print(f"{r['shape']:16s} {r['ka']:9g} {r['polarization']:3s} {r['tier']:5s} {e(r['bar']):>9s} {r['field']:5s} {e(r['delta_c']):>9s} {e(r['delta_F']):>9s}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--core", required=True, help="data folder of the core set (holds cases.jsonl)")
    ap.add_argument("--ml", default=None, help="data folder of the machine-learning set (holds cases.jsonl)")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "tables.json"))
    a = ap.parse_args()
    C = read_cases(a.core)
    res = dict(core=dict(counts=counts(C), tiers_per_family=tier_table(C, "family"), measured_differences=budget_table(C),
                         largest_bars=largest_bars(C), cost=cost_table(C)))
    print("core set:", json.dumps(res["core"]["counts"], indent=1))
    print_tier_table("Distribution of the tiers per family, core set", res["core"]["tiers_per_family"])
    b = res["core"]["measured_differences"]
    print(f"\nMeasured differences of the {b['tier1_cases']} Tier 1 cases (value of a case = max(far, near))")
    for n, s in b.get("all", {}).items():
        fam = " ".join(f"{f}:{b['family'][f][n]['median']:.1e}" if b["family"][f][n] else f"{f}:--" for f in sorted(b["family"]))
        print(f"{n:10s} median {s['median']:.1e}  p95 {s['p95']:.1e}  largest {s['largest']:.1e} | {fam}")
    if b["tier1_cases"]:
        print("dominant class of delta_F:", b["delta_F_dominant_class"], " delta_F > delta_c:", b["delta_F_above_delta_c"],
              " record checks:", b["record_checks"])
    print_largest("The ten largest error bars, core set", res["core"]["largest_bars"])
    print_cost_table("Computational cost per ka, core set", res["core"]["cost"])
    if a.ml:
        M = read_cases(a.ml)
        res["ml"] = dict(counts=counts(M), tiers_per_subfamily=tier_table(M, "subfamily"), largest_bars=largest_bars(M), cost=cost_table(M))
        print("\nmachine-learning set:", json.dumps(res["ml"]["counts"], indent=1))
        print_tier_table("Distribution of the tiers per subfamily, machine-learning set", res["ml"]["tiers_per_subfamily"])
        print_largest("The ten largest error bars, machine-learning set", res["ml"]["largest_bars"])
        print_cost_table("Computational cost per ka, machine-learning set", res["ml"]["cost"])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, allow_nan=False)
    print(f"\nwritten: {a.out}")


if __name__ == "__main__":
    sys.exit(main())
