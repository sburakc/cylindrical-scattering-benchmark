"""FEM margin table of the ML set: the PML and geometry reduced settings are NOT RUN in the ML cases; the worst value measured in the core set
at the SAME ka takes their place. This script builds the table from the final record of the core set (`data/v1.0/cases.jsonl`) and freezes it:
`benchmark/ml_fem_margin_v1.json`. Read only; it writes nothing into v1.0.

Source quantities (in every core case, `delta.F_detail`): category 'pml' (weakened PML, α0 → 0.8 α0) and 'geo' (half the spline nodes on a
Fourier curve), relative L2 difference of the reduced-setting runs from the base FEM solution: far field, near field, surface current (`full`, `outside_corners`, `weighted`).

Two tables:
  general  per ka, worst value over all shapes and both polarizations. This one is USED IN THE STAMP.
           For the current, each measure is taken from the cases where that measure SETS THE TIER (`tiers.tier_current_assign`): `full` ← TE (all shapes) + TM without corners;
           `outside_corners`, `weighted` ← cornered TM. (In cornered TM the `full` norm is set by the corner singularity, is of order 1e-2 and enters no tier.)
  family   ka × polarization × shape category (smooth ← B, polygon ← C + D, cavity ← E). For the RECORD only (the error bar under this narrower rule
           is written to the case record; it does not set the tier).
ka = 40 is not on the core grid (30 and 50 are): the ka = 40 margin is the larger of the ka = 30 and ka = 50 margins.

Usage:  python -m cylscat.engine.ml.margin_table [--write]      (always compares the frozen file with a fresh build)
"""
import hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SOURCE = os.path.join(PKG_ROOT, "data", "v1.0", "cases.jsonl")
FILE = os.path.join(PKG_ROOT, "benchmark", "ml_fem_margin_v1.json")
KA_SOURCE = {5.0: (5.0,), 10.0: (10.0,), 20.0: (20.0,), 40.0: (30.0, 50.0)}
MEASURES = ("full", "outside_corners", "weighted")
KIND = dict(A="smooth", B="smooth", C="polygon", D="polygon", E="cavity")       # the circle (A) is a smooth curve
_TABLE = None


def _large(L):
    L = [x for x in L if x is not None]
    return max(L) if L else None


def _collect(V):
    """Case list → dict(pml=dict(far, near, current{full, outside_corners, weighted}), geo=…, n=…). Current measures: category rule above."""
    out = {}
    for category in ("pml", "geo"):
        fr, ya = [], []
        cur = {o: [] for o in MEASURES}
        n = 0
        for s in V:
            cornered_tm = (s["polarization"] == "TM" and s["family"] in "CDE")
            for e, x in ((s.get("delta") or {}).get("F_detail") or {}).items():
                if x.get("category") != category:
                    continue
                n += 1
                fr.append(x.get("far")); ya.append(x.get("near"))
                a = x.get("current") or {}
                if cornered_tm:
                    cur["outside_corners"].append(a.get("outside_corners")); cur["weighted"].append(a.get("weighted"))
                else:
                    cur["full"].append(a.get("full"))
        out[category] = dict(far=_large(fr), near=_large(ya), current={o: _large(cur[o]) for o in MEASURES}, n=n)
    return out


def _merge(L):
    """Element-wise larger value of aggregates with the same structure (ka = 30 and 50)."""
    out = {}
    for category in ("pml", "geo"):
        out[category] = dict(far=_large([x[category]["far"] for x in L]), near=_large([x[category]["near"] for x in L]),
                          current={o: _large([x[category]["current"][o] for x in L]) for o in MEASURES}, n=sum(x[category]["n"] for x in L))
    return out


def build(source=SOURCE):
    S = [json.loads(z) for z in open(source, encoding="utf-8") if z.strip()]
    S = [s for s in S if s.get("fem_ran") and s.get("slice") != "resonance"]
    general, family = {}, {}
    for ka, source_ka in KA_SOURCE.items():
        general[f"{ka:g}"] = _merge([_collect([s for s in S if s["ka"] == k]) for k in source_ka])
        general[f"{ka:g}"]["source_ka"] = list(source_ka)
        family[f"{ka:g}"] = {}
        for pol in ("TM", "TE"):
            for sn in ("smooth", "polygon", "cavity"):
                family[f"{ka:g}"][f"{pol}|{sn}"] = _merge([_collect([s for s in S if s["ka"] == k and s["polarization"] == pol and KIND[s["family"]] == sn])
                                                             for k in source_ka])
    return dict(version="ml-fem-margin-v1", date="2026-11-26", source="data/v1.0/cases.jsonl",
                source_sha256=hashlib.sha256(open(source, "rb").read()).hexdigest(), source_case=len(S),
                description=("margin of the FEM reduced settings that are not run in the ML cases (weak PML; half spline nodes on a Fourier curve): the worst value measured in the core set at the same ka. ka = 40: the larger of ka = 30 and 50. 'general' is used for the tier assignment; 'family' is only recorded."),
                combination="delta_F = max(measured p-1, pml margin, [Fourier: geo margin])  (same as the definition of delta_F in the core set: the largest difference to the reduced settings)",
                general=general, family=family)


def table():
    global _TABLE
    if _TABLE is None:
        _TABLE = json.load(open(FILE, encoding="utf-8"))
    return _TABLE


def margin(ka, pol, category, fourier, T=None):
    """Margin of one ML case. category: 'smooth' | 'polygon' | 'cavity' (for the family table; sharp → 'polygon'). fourier: whether the geometry margin is added.
    Returns: dict(general=dict(far, near, current{…}, detail), family=dict(…)); each is the larger of the pml and (for Fourier) geo margins."""
    T = table() if T is None else T

    def select(x):
        sn = ("pml", "geo") if fourier else ("pml",)
        return dict(far=_large([x[s]["far"] for s in sn]), near=_large([x[s]["near"] for s in sn]),
                    current={o: _large([x[s]["current"][o] for s in sn]) for o in MEASURES},
                    detail={s: dict(far=x[s]["far"], near=x[s]["near"], current=x[s]["current"], n=x[s]["n"]) for s in sn})

    a = f"{float(ka):g}"
    if a not in T["general"]:
        raise KeyError(f"ka = {a} is not in the ML FEM margin table (ka values in the table: {sorted(T['general'])})")
    return dict(general=select(T["general"][a]), family=select(T["family"][a][f"{pol}|{category}"]), source_ka=T["general"][a]["source_ka"], version=T["version"])


if __name__ == "__main__":
    sys.path.insert(0, os.path.abspath(os.path.join(PKG_ROOT, "..")))
    from cylscat.benchmark import strictjson
    from cylscat.benchmark.schema import canonical
    if "--write" in sys.argv:
        with open(FILE, "w", encoding="utf-8") as fh:
            strictjson.dump(build(), fh, indent=1)
        print("written:", FILE)
    D = json.load(open(FILE, encoding="utf-8"))
    same = canonical(D) == canonical(json.loads(strictjson.dumps(build())))
    print(f"ML FEM margin table: source {D['source_case']} cases; same as rebuilt: {'yes' if same else 'NO'}")
    for ka, x in D["general"].items():
        print(f"  ka = {ka:>3s} (source ka {x['source_ka']}): PML far {x['pml']['far']:.2e} near {x['pml']['near']:.2e} current full {x['pml']['current']['full']:.2e} "
              f"outside corners {x['pml']['current']['outside_corners']:.2e} weighted {x['pml']['current']['weighted']:.2e} (n = {x['pml']['n']});  "
              f"geo far {x['geo']['far']:.2e} near {x['geo']['near']:.2e} current full {x['geo']['current']['full']:.2e} (n = {x['geo']['n']})")
    sys.exit(0 if same else 1)
