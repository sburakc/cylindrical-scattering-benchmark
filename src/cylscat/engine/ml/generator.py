"""Random shape generator of the ML set: 1 000 seeded shapes, four subfamilies.

    smooth   400   smooth (corner-free) curve: random Fourier star                            generator of core family B (`shapes.random_fourier`)
    polygon  400   polygon, all interior angles ≥ 60°: 200 convex + 200 concave               core C and D generators (`random_convex`, `random_concave`)
    sharp    100   polygon with sharp corners: smallest interior angle in [20°, 60°): 50 convex + 50 concave   same generators (angle lower bound 20°) + 12 random arrowheads (`arrowhead_angles`)
    cavity   100   cavity: 50 U + 50 necked, random ratio, wall, neck and rotation             core E builders (`U_cavity`, `necked_cavity`)

The DEFINITION of a shape is the numbers in the frozen catalogue (`benchmark/ml_catalog_v1.json`); this file documents the origin and regenerates the catalogue.
The case identifier is a digest of the 17-digit text of the vertex coordinates (`benchmark/schema.py`); if the last digit changes under another numpy version the
identifier changes, so production reads only the frozen file (`shape(name)`).

Seed scheme: for a shape (subfamily a, index i) the attempts d = 0, 1, … are tried in order; the seed of attempt d
    T(a, i, d) = SeedSequence([SEED, a_no, i, d]).generate_state(1)[0]     (a_no = SUBFAMILY_NO[a])
goes to the core generator (which searches its own internal sub-seed). The FIRST d that passes all validity checks is taken. In the catalogue:
    seed = [SEED, a_no, i],  sub_seed = [d, sub-seed of the core generator | None],  constructor = name and all arguments of the call.

Validity checks (`check_shape`):
  polygon  simple (no self-intersection; no pair of non-adjacent edges intersects), counter-clockwise, unit enclosing circle;
           interior angle range (per subfamily), distance to a straight angle ≥ 20° (`straight_margin` of the core generators), shortest edge ≥ lower bound,
           smallest distance between non-adjacent edges ≥ 0.04 a, node budget N(ka = 40) ≤ N_MAX;
  cavity   also mouth width and depth range (in units of a and of the inner width);
  Fourier  r(θ) > 0 and r_min / r_max ≥ 0.25, radius of curvature R_min ≥ 0.02 a, node budget.

Usage:
    python -m cylscat.engine.ml.generator --write    writes the catalogue and the splits (first time only / on purpose), then runs the check
    python -m cylscat.engine.ml.generator            check: builders ↔ frozen file, unique identifiers, clashes with the core set, counts, bounds, splits
"""
import copy, hashlib, json, os
import numpy as np

from ...benchmark import shapes as S
from ...benchmark.schema import shape_id, case_id as case_id_of, canonical, _corner_info, K
from ..bie.geometry import geo_build, node_rule, smallest_circle, polygon_area

SEED = 20261126
SUBFAMILIES = ("smooth", "polygon", "sharp", "cavity")
SUBFAMILY_NO = dict(smooth=1, polygon=2, sharp=3, cavity=4)
COUNTS = dict(smooth=400, polygon=400, sharp=100, cavity=100)          # shapes per subfamily
KAS = (5.0, 10.0, 20.0, 40.0)                                       # ka values of the ML set
KA_GRID = (5.0, 10.0, 20.0)                                         # ka values of the near-field grid (task Y-geo)
POLS = ("TM", "TE")
N_MAX = 7680            # node budget: N(ka = 40) ≤ 7 680 → 1.5N ≤ 11 520 → Nystrom peak estimate of the driver ≤ 6.0 GB ('light' class; `core.nys_peak_GB`)
SEPARATION_MIN = 0.04        # smallest distance between non-adjacent edges (a); smallest in the core set 0.047 a (wall of U_4_thin)
STRAIGHT_MARGIN = 20.0          # |interior angle − 180°| ≥ 20° (same as the core `random_concave`)
# subfamily parameter ranges
P_SMOOTH = dict(mmax=(2, 3, 4, 5, 6, 7, 8), amplitude=(0.03, 0.10), R_min=0.02, r_ratio=0.25)
P_POLYGON = dict(convex=dict(M=(4, 5, 6, 7, 8), interior_min=60.0, interior_max=150.0, edge_min=0.25),
                concave=dict(M=(5, 6, 7, 8, 9), interior_min=60.0, interior_max=300.0, concave_min=200.0, edge_min=0.2))
P_SHARP = dict(bands=((20.0, 30.0), (30.0, 40.0), (40.0, 50.0), (50.0, 60.0)),
                convex=dict(M=(3, 4, 5, 6), interior_min=20.0, interior_max=150.0, edge_min=0.25),
                concave=dict(M=(5, 6, 7), interior_min=20.0, interior_max=300.0, concave_min=200.0, edge_min=0.2))
P_CAVITY = dict(depth_width=(0.5, 4.0), wall=(0.1, 0.3), neck=(0.25, 0.75), edge_min=0.04, mouth_min=0.08)
CATALOG_FILE = os.path.join(os.path.dirname(os.path.abspath(S.__file__)), "ml_catalog_v1.json")
SPLITS_FILE = os.path.join(os.path.dirname(os.path.abspath(S.__file__)), "splits.json")
SPLIT_SALT = "seri-a/ml-bolme-v1"
_CATALOG = None


def seed_T(lower, i, d):
    return int(np.random.SeedSequence([SEED, SUBFAMILY_NO[lower], int(i), int(d)]).generate_state(1, dtype=np.uint32)[0])


def shape_name(lower, i):
    return f"ml_{lower}_{i:04d}"


# ============================================================ geometry measures and validity
def _intersects(p1, p2, q1, q2):
    """Whether two closed line segments intersect (touching included)."""
    def direction(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def on_segment(a, b, c):
        return min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])

    d1, d2, d3, d4 = direction(q1, q2, p1), direction(q1, q2, p2), direction(p1, p2, q1), direction(p1, p2, q2)
    if ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)) and d1 * d2 != 0 and d3 * d4 != 0:
        return True
    return (d1 == 0 and on_segment(q1, q2, p1)) or (d2 == 0 and on_segment(q1, q2, p2)) or (d3 == 0 and on_segment(p1, p2, q1)) or (d4 == 0 and on_segment(p1, p2, q2))


def _segment_distance(p1, p2, q1, q2):
    """Smallest distance between two line segments (0 if they intersect)."""
    if _intersects(p1, p2, q1, q2):
        return 0.0

    def point_segment(c, a, b):
        e = b - a
        t = float(np.clip(np.dot(c - a, e) / np.dot(e, e), 0.0, 1.0))
        return float(np.hypot(*(c - (a + t * e))))

    return min(point_segment(p1, q1, q2), point_segment(p2, q1, q2), point_segment(q1, p1, p2), point_segment(q2, p1, p2))


def polygon_measures(V):
    """Polygon measures (unit shape; lengths in units of a). simple: no pair of non-adjacent edges intersects."""
    V = np.asarray(V, float)
    M = len(V)
    inner, edge = _corner_info(V)
    simple, separation = True, np.inf
    for i in range(M):
        for j in range(i + 1, M):
            if j == i + 1 or (i == 0 and j == M - 1):
                continue                                           # adjacent edges (shared vertex)
            d = _segment_distance(V[i], V[(i + 1) % M], V[j], V[(j + 1) % M])
            separation = min(separation, d)
            if d == 0.0:
                simple = False
    c, r = smallest_circle(V)
    return dict(M=int(M), interior_min=float(inner.min()), interior_max=float(inner.max()), straight_distance=float(np.min(np.abs(inner - 180.0))), edge_min=float(edge.min()),
                separation_min=(None if not np.isfinite(separation) else float(separation)), simple=bool(simple), area=float(polygon_area(V)), convex=bool(inner.max() < 180.0),
                circle_center=float(np.hypot(*c)), circle_radius=float(r), turn_total=float(np.sum(180.0 - inner)))


def fourier_measures(g, n=20000):
    """Fourier curve measures (a = 1): r_min / r_max (about the Fourier origin), radius of curvature R_min, largest speed."""
    ac = np.asarray(g["ac"], float); bs = np.asarray(g["bs"], float)
    t = 2 * np.pi * np.arange(n) / n
    r = np.ones(n); r1 = np.zeros(n); r2 = np.zeros(n)
    for i, (a_, b_) in enumerate(zip(ac, bs)):
        m = i + 1
        c, s = np.cos(m * t), np.sin(m * t)
        r += a_ * c + b_ * s; r1 += m * (-a_ * s + b_ * c); r2 += -m * m * (a_ * c + b_ * s)
    s_ = float(g["scale"])
    g2 = r * r + r1 * r1
    curv = np.abs(r * r + 2 * r1 * r1 - r * r2) / (s_ * g2 ** 1.5)
    return dict(mmax=int(len(ac)), r_min=float(r.min()), r_ratio=float(r.min() / r.max()), R_min=float(1.0 / curv.max()), speed_max=float(s_ * np.sqrt(g2).max()),
                scale=s_)


def node_count(geometry, ka=40.0):
    """Base-level node count N with the production node rule (for a polygon independent of ka at ka ≤ 40: 512 · max(1, 90°/α) per edge dominates)."""
    return int(node_rule(geo_build(geometry, ka / K, 16), K, 1.0))


def check_shape(lower, geometry, extra=None, kind=None):
    """Validity check. Returns: (valid, dict of measures, list of unmet conditions). `kind`: 'convex' | 'concave' | 'U' | 'neck' (polygon subtype)."""
    remaining = []
    if geometry["kind"] == "fourier":
        o = fourier_measures(geometry)
        o["N"] = node_count(geometry)
        if not o["r_min"] > 0:
            remaining.append("r > 0")
        if o["r_ratio"] < P_SMOOTH["r_ratio"]:
            remaining.append("r_min / r_max")
        if o["R_min"] < P_SMOOTH["R_min"]:
            remaining.append("radius of curvature")
        if o["N"] > N_MAX:
            remaining.append("node budget")
        return not remaining, o, remaining
    V = np.asarray(geometry["vertices"], float)
    o = polygon_measures(V)
    try:
        o["N"] = node_count(geometry)
    except AssertionError:                                         # the geometry builder rejects a broken polygon (e.g. clockwise, zero area)
        o["N"] = None
        remaining.append("geometry could not be built")
    if not o["simple"]:
        remaining.append("simple polygon")
    if not o["area"] > 0:
        remaining.append("counter-clockwise")
    if abs(o["circle_radius"] - 1.0) > 1e-9 or o["circle_center"] > 1e-9:
        remaining.append("unit circumcircle")
    if abs(o["turn_total"] - 360.0) > 1e-6:
        remaining.append("turning number 1")
    if o["separation_min"] is not None and o["separation_min"] < SEPARATION_MIN:
        remaining.append("distance of non-adjacent edges")
    if o["N"] is not None and o["N"] > N_MAX:
        remaining.append("node budget")
    if lower == "cavity":
        if o["edge_min"] < P_CAVITY["edge_min"]:
            remaining.append("shortest edge")
        if abs(o["interior_min"] - 90.0) > 1e-6 or abs(o["interior_max"] - 270.0) > 1e-6:
            remaining.append("cavity angles 90° / 270°")
        if extra is not None:
            if extra["mouth_a"] < P_CAVITY["mouth_min"]:
                remaining.append("cavity mouth")
            if not (P_CAVITY["depth_width"][0] <= extra["depth_width"] <= P_CAVITY["depth_width"][1]):
                remaining.append("cavity depth")
        return not remaining, o, remaining
    P = (P_POLYGON if lower == "polygon" else P_SHARP)[kind]
    if o["interior_min"] < P["interior_min"] - 1e-9 or o["interior_max"] > P["interior_max"] + 1e-9:
        remaining.append("interior angle range")
    if o["straight_distance"] < STRAIGHT_MARGIN - 1e-9:
        remaining.append("distance to a straight angle")
    if o["edge_min"] < P["edge_min"] - 1e-12:
        remaining.append("shortest edge")
    if kind == "convex" and not o["convex"]:
        remaining.append("convexity")
    if kind == "concave" and o["interior_max"] < P["concave_min"] - 1e-9:
        remaining.append("concave corner")
    if lower == "sharp" and not (20.0 - 1e-9 <= o["interior_min"] < 60.0):
        remaining.append("sharp corner band")
    return not remaining, o, remaining


# ============================================================ subfamily generators
def _freeze(g, extra, angle):
    """Rotates the unit polygon (and the cavity axis, if any) about the origin and maps it back to the unit shape."""
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, s], [-s, c]])                                # for row vectors: v @ R = (x c − y s, x s + y c)
    V = np.asarray(g["vertices"], float) @ R
    n_missing = (np.asarray(extra["cavity_axis"], float) @ R) if "cavity_axis" in extra else None
    return S._polygon(V, axis=n_missing)


def generate_smooth(i, attempt_upper=5000):
    for d in range(attempt_upper):
        T = seed_T("smooth", i, d)
        rng = np.random.default_rng([SEED, SUBFAMILY_NO["smooth"], int(i), int(d), 7])
        mmax = int(P_SMOOTH["mmax"][(i - 1) % len(P_SMOOTH["mmax"])])          # harmonic count in turn (balanced); amplitude drawn anew at every attempt
        amplitude = float(rng.uniform(*P_SMOOTH["amplitude"]))
        try:
            g, extra = S.random_fourier(T, mmax=mmax, amplitude=amplitude)
        except AssertionError:                                     # r(t) ≤ 0
            continue
        valid, o, _ = check_shape("smooth", g)
        if valid:
            return g, dict(subfamily="smooth", kind="fourier", seed=[SEED, SUBFAMILY_NO["smooth"], int(i)], sub_seed=[d, None],
                           constructor=dict(name="shapes.random_fourier", seed=T, mmax=mmax, amplitude=amplitude), measures=o)
    raise RuntimeError(f"smooth {i}: no valid shape found")


def _generate_polygon(lower, i, kind, M, P, band=None, attempt_upper=20000):
    for d in range(attempt_upper):
        T = seed_T(lower, i, d)
        try:
            if kind == "convex":
                kw = dict(interior_min=P["interior_min"], interior_max=P["interior_max"], edge_min=P["edge_min"])
                g, extra = S.random_convex(T, M, **kw)
                build = dict(name="shapes.random_convex", seed=T, M=int(M), **kw)
            else:
                kw = dict(interior_min=P["interior_min"], interior_max=P["interior_max"], straight_margin=STRAIGHT_MARGIN, concave_min=P["concave_min"], edge_min=P["edge_min"])
                g, extra = S.random_concave(T, M, **kw)
                build = dict(name="shapes.random_concave", seed=T, M=int(M), **kw)
        except RuntimeError:                                       # the core generator found nothing in 10 000 sub-seeds
            continue
        valid, o, _ = check_shape(lower, g, kind=kind)
        if valid and (band is None or band[0] <= o["interior_min"] < band[1]):
            out = dict(subfamily=lower, kind=kind, seed=[SEED, SUBFAMILY_NO[lower], int(i)], sub_seed=[d, int(extra["sub_seed"])], constructor=build, measures=o)
            if band is not None:
                out["sharp_band"] = list(band)
            return g, out
    raise RuntimeError(f"{lower} {i} ({kind}, M = {M}, band {band}): no valid shape found")


def generate_polygon(i):
    """1–200 convex (M = 4–8 in turn), 201–400 concave (M = 5–9 in turn). No triangles: the only triangle with all interior angles ≥ 60° is equilateral."""
    if i <= 200:
        P = P_POLYGON["convex"]
        return _generate_polygon("polygon", i, "convex", P["M"][(i - 1) % len(P["M"])], P)
    P = P_POLYGON["concave"]
    return _generate_polygon("polygon", i, "concave", P["M"][(i - 201) % len(P["M"])], P)


def _sharp_plan():
    """Plan (kind, M, band) of the 100 sharp shapes; only combinations the generator CAN produce (measured, 400 attempts / combination):
    convex M = 6 gives no 20–40° band and the concave star generator gives no 20–30° band (0 / 400). The concave 20–30° band comes from the arrowhead family."""
    b = P_SHARP["bands"]
    L = []
    L += [("convex", 3, b[j % 4]) for j in range(12)]            # 1–12
    L += [("convex", 4, b[j % 4]) for j in range(16)]            # 13–28
    L += [("convex", 5, b[j % 4]) for j in range(14)]            # 29–42
    L += [("convex", 6, b[2 + j % 2]) for j in range(8)]         # 43–50
    L += [("arrow", 4, b[0]) for j in range(12)]                   # 51–62
    L += [("concave", 5, b[1 + j % 3]) for j in range(15)]         # 63–77
    L += [("concave", 6, b[1 + j % 3]) for j in range(12)]         # 78–89
    L += [("concave", 7, b[2 + j % 2]) for j in range(11)]         # 90–100
    assert len(L) == COUNTS["sharp"]
    return L


def generate_arrow(i, band, attempt_upper=20000):
    """Random arrowhead (`shapes.arrowhead_angles`): notch interior angle uniform in [200°, 290°], arm vertices uniform in [20°, h − 10°] (h = (360° − notch) / 2;
    tip angle 2 (h − arm) ≥ 20°), random rotation. The smallest interior angle must lie in `band`."""
    P = P_SHARP["concave"]
    for d in range(attempt_upper):
        rng = np.random.default_rng([SEED, SUBFAMILY_NO["sharp"], int(i), int(d)])
        R_ = float(rng.uniform(200.0, 290.0))
        h = (360.0 - R_) / 2.0
        if h - 10.0 <= 20.0:
            continue
        arm = float(rng.uniform(20.0, h - 10.0))
        angle = float(rng.uniform(0.0, 2 * np.pi))
        g, extra = _freeze(*S.arrowhead_angles(R_, arm), angle)
        valid, o, _ = check_shape("sharp", g, kind="concave")
        if valid and band[0] <= o["interior_min"] < band[1]:
            return g, dict(subfamily="sharp", kind="concave", seed=[SEED, SUBFAMILY_NO["sharp"], int(i)], sub_seed=[d, None],
                           constructor=dict(name="shapes.arrowhead_angles", concave_deg=R_, arm_deg=arm, rotation=angle), measures=o, sharp_band=list(band))
    raise RuntimeError(f"sharp {i} (arrowhead, band {band}): no valid shape found")


def generate_sharp(i):
    """1–50 convex (M = 3–6), 51–62 arrowhead (concave, smallest angle 20–30°), 63–100 concave star (M = 5–7); plan in `_sharp_plan`."""
    kind, M, band = _sharp_plan()[i - 1]
    if kind == "arrow":
        return generate_arrow(i, band)
    return _generate_polygon("sharp", i, kind, M, P_SHARP[kind], band=band)


def generate_cavity(i, attempt_upper=5000):
    """1–50 U cavity, 51–100 necked cavity. depth / width log-uniform in [0.5, 4]; wall / width uniform in [0.1, 0.3]; neck / width uniform in [0.25, 0.75];
    rotation uniform in [0, 2π). Mouth width and depth are written to the record in units of a (mouth / λ = ka · mouth_a / 2π)."""
    for d in range(attempt_upper):
        rng = np.random.default_rng([SEED, SUBFAMILY_NO["cavity"], int(i), int(d)])
        dw = float(np.exp(rng.uniform(np.log(P_CAVITY["depth_width"][0]), np.log(P_CAVITY["depth_width"][1]))))
        wall = float(rng.uniform(*P_CAVITY["wall"]))
        neck = float(rng.uniform(*P_CAVITY["neck"]))
        angle = float(rng.uniform(0.0, 2 * np.pi))
        if i <= 50:
            g0, ek0 = S.U_cavity(dw, wall=wall)
            build = dict(name="shapes.U_cavity", depth_width=dw, wall=wall, rotation=angle)
            mouth_w = 1.0
        else:
            g0, ek0 = S.necked_cavity(dw, neck, wall=wall)
            build = dict(name="shapes.necked_cavity", depth_width=dw, neck=neck, wall=wall, rotation=angle)
            mouth_w = neck
        g, extra = _freeze(g0, ek0, angle)
        e0, e1 = np.asarray(extra["cavity_axis"], float)
        axis_length = float(np.hypot(*(e1 - e0)))                   # floor → outer plane of the mouth (in units of a)
        length_w = dw if i <= 50 else dw + wall                      # same length in units of the inner width (U: depth; necked: depth + ceiling thickness)
        w_a = axis_length / length_w                                   # inner width in units of a
        extra_b = dict(depth_width=dw, wall_width=wall, mouth_width=mouth_w, width_a=w_a, mouth_a=mouth_w * w_a, depth_a=dw * w_a, rotation=angle)
        valid, o, _ = check_shape("cavity", g, extra=extra_b)
        if valid:
            o.update(extra_b)
            return g, dict(subfamily="cavity", kind=("U" if i <= 50 else "neck"), seed=[SEED, SUBFAMILY_NO["cavity"], int(i)], sub_seed=[d, None], constructor=build, measures=o,
                           cavity_axis=extra["cavity_axis"])
    raise RuntimeError(f"cavity {i}: no valid shape found")


GENERATOR = dict(smooth=generate_smooth, polygon=generate_polygon, sharp=generate_sharp, cavity=generate_cavity)


def _generate(lower, i):
    g, extra = GENERATOR[lower](i)
    name = shape_name(lower, i)
    out = dict(family="M", subfamily=lower, shape=name, geometry=g)
    out.update({k: v for k, v in extra.items() if k != "subfamily"})
    return out


def all_generate(write=None):
    out = {}
    for lower in SUBFAMILIES:
        for i in range(1, COUNTS[lower] + 1):
            out[shape_name(lower, i)] = _generate(lower, i)
        if write:
            write(f"  {lower}: {COUNTS[lower]} shapes")
    return out


# ============================================================ frozen catalogue
def catalog():
    """Frozen ML catalogue (name → dict(family='M', subfamily, shape, geometry, [cavity_axis], seed, sub_seed, constructor, measures))."""
    global _CATALOG
    if _CATALOG is None:
        _CATALOG = json.load(open(CATALOG_FILE, encoding="utf-8"))["shapes"]
    return _CATALOG


def shape(name):
    """Same format as `shapes.shape(name)` (family, shape, geometry, [cavity_axis]) + subfamily. Source: frozen catalogue."""
    s = catalog()[name]
    out = dict(family=s["family"], shape=s["shape"], geometry=copy.deepcopy(s["geometry"]), subfamily=s["subfamily"], seed=list(s["seed"]))
    if "cavity_axis" in s:
        out["cavity_axis"] = copy.deepcopy(s["cavity_axis"])
    return out


def case(name, ka, pol):
    """ML case: the SAME case schema as the core set (`schema.make_case`) + `subfamily` (not part of the identifier: identifier = geometry + material + ka + polarization)."""
    from ...benchmark.schema import make_case
    s = shape(name)
    v = make_case(s, ka, pol)
    v["subfamily"] = s["subfamily"]
    return v


def case_list(kas=KAS, pols=POLS, names=None):
    """(name, ka, pol) triples: 1 000 shapes × 4 ka × 2 polarizations = 8 000."""
    names = list(catalog()) if names is None else names
    return [(name, float(ka), pol) for ka in kas for name in names for pol in pols]


# ============================================================ splits
def _rank(sid):
    return hashlib.sha256((SPLIT_SALT + ":" + sid).encode("utf-8")).hexdigest()


def splits_build(fold):
    """B0–B4, from the digest of the SHAPE IDENTIFIER: in each training subfamily (smooth, polygon) the shapes are sorted by sha256(salt : shape identifier), the first 80 % are B0 (training),
    the remaining 20 % B2 (unseen shape). B3 = cavity + sharp (never in training). B1 = held-out φ0 on B0 shapes. B4 = ML ka = 40 + core ka = 50–200."""
    sid = {name: shape_id(fold[name]["geometry"]) for name in fold}
    b0, b2 = [], []
    for lower in ("smooth", "polygon"):
        names = sorted((name for name in fold if fold[name]["subfamily"] == lower), key=lambda a: _rank(sid[a]))
        n0 = (len(names) * 4) // 5
        b0 += names[:n0]; b2 += names[n0:]
    b3 = [name for name in fold if fold[name]["subfamily"] in ("cavity", "sharp")]
    shape_split = {name: ("B0" if name in set(b0) else "B2" if name in set(b2) else "B3") for name in fold}
    return dict(
        version="ml-splits-v1", date="2026-11-26", salt=SPLIT_SALT,
        rule=("B0 / B2: in each training subfamily (smooth, polygon) the shapes are sorted by the hexadecimal sha256(salt + ':' + shape_id); the first 80% are B0, the remaining 20% are B2. B3: cavity + sharp. B1: B0 shapes, held-out phi0. B4: ka extrapolation."),
        B0=dict(description="training: 80% of the smooth curves and of the polygons with interior angles >= 60 degrees", shape_count=len(b0), ka=list(KA_GRID), shapes=sorted(b0)),
        B1=dict(description="in distribution: B0 shapes, held-out phi0", ka=list(KA_GRID), shapes="B0",
                held_phi0=dict(Y_geo="the last two of the 8 random phi0 (indices 6, 7)", J="the 8 of the 32 phi0 with index % 4 == 3",
                                 U="the phi0 columns of the far-field matrix with index % 4 == 3 (the matrix is band limited: every phi0 can be reconstructed; the rule only defines a common test set)")),
        B2=dict(description="unseen shape: the remaining 20% of the same 800 shapes", shape_count=len(b2), ka=list(KA_GRID), shapes=sorted(b2)),
        B3=dict(description="out of family: cavities (100) + polygons with sharp corners (100); absent from training", shape_count=len(b3), ka=list(KA_GRID), shapes=sorted(b3)),
        B4=dict(description="ka extrapolation: ML set ka = 40 (all shapes); core set ka = 50-200 (U and J)", ml_ka=[40.0], ml_shapes="all",
                core_ka=[50.0, 70.0, 100.0, 150.0, 200.0], tasks=["U", "J"]),
        shape_split=shape_split, shape_ids=sid)


# ============================================================ writing and checking
def catalog_write(write=print):
    from ...benchmark import strictjson
    fold = all_generate(write)
    sid = {name: shape_id(fold[name]["geometry"]) for name in fold}
    with open(CATALOG_FILE, "w", encoding="utf-8") as fh:
        strictjson.dump(dict(version="ml-catalog-v1", date="2026-11-26", seed=SEED, family="M",
                        description="The 1 000 random shapes of the ML set (unit shape: smallest enclosing circle = unit circle). The numbers in this file define the shapes.",
                        counts=dict(COUNTS), ka=list(KAS), ka_grid=list(KA_GRID),
                        bounds=dict(N_upper=N_MAX, separation_min=SEPARATION_MIN, straight_margin=STRAIGHT_MARGIN, smooth=P_SMOOTH, polygon=P_POLYGON, sharp=P_SHARP, cavity=P_CAVITY),
                        shape_ids=sid, shapes=fold), fh, indent=1)
    with open(SPLITS_FILE, "w", encoding="utf-8") as fh:
        strictjson.dump(splits_build(fold), fh, indent=1)
    return fold


def _interior_pair_single(P, V):
    x, y = P[:, 0][:, None], P[:, 1][:, None]
    x1, y1 = V[:, 0][None], V[:, 1][None]
    x2, y2 = np.roll(V[:, 0], -1)[None], np.roll(V[:, 1], -1)[None]
    est = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / np.where(y2 == y1, 1.0, (y2 - y1)) + x1)
    return np.sum(est, axis=1) % 2 == 1


def _winding(P, V):
    """Winding number (from the angle sum; independent method). For a simple counter-clockwise polygon 1 inside, 0 outside."""
    d = V[None, :, :] - P[:, None, :]
    a = np.arctan2(d[..., 1], d[..., 0])
    da = np.diff(np.concatenate([a, a[:, :1]], axis=1), axis=1)
    da = (da + np.pi) % (2 * np.pi) - np.pi
    return np.rint(np.sum(da, axis=1) / (2 * np.pi)).astype(int)


def catalog_check(write=print, regenerate=True):
    """Returns: error count. (1) builders ↔ frozen file (canonical form; bit-identical on the same machine); (2) counts; (3) unique shape identifiers,
    no clash with the core catalogue; (4) the 8 000 case identifiers are unique and do not clash with the 2 268 core identifiers (when the v1.0 `cases.jsonl` exists);
    (5) validity checks from the frozen numbers (re-measurement independent of the generator); (6) INDEPENDENT test of simplicity for polygons
    (even-odd rule ↔ winding number, 4 000 random points); (7) splits: counts, disjointness, agreement with the rule."""
    from ...benchmark.schema import make_case
    error = 0
    D = json.load(open(CATALOG_FILE, encoding="utf-8"))
    fold = D["shapes"]
    count = {}
    for name in fold:
        count[fold[name]["subfamily"]] = count.get(fold[name]["subfamily"], 0) + 1
    error += (count != COUNTS) + (len(fold) != 1000)
    write(f"1. counts: {len(fold)} shapes, subfamilies {count} (expected {COUNTS})")
    if regenerate:
        diff = 0
        for lower in SUBFAMILIES:
            for i in range(1, COUNTS[lower] + 1):
                name = shape_name(lower, i)
                if canonical(_generate(lower, i)) != canonical(fold[name]):
                    diff += 1
                    if diff <= 5:
                        write(f"  DIFFERENT: {name} (builder ↔ frozen)")
        error += diff
        write(f"2. builders ↔ frozen file: different {diff} / {len(fold)}")
    sid = {name: shape_id(fold[name]["geometry"]) for name in fold}
    error += (sid != D["shape_ids"])
    inverse = {}
    for name, k_ in sid.items():
        inverse.setdefault(k_, []).append(name)
    pair = {k_: v for k_, v in inverse.items() if len(v) > 1}
    core_cat = json.load(open(S.CATALOG_FILE, encoding="utf-8"))
    clashing = sorted(set(sid.values()) & set(core_cat["shape_ids"].values()))
    name_clashing = sorted(set(fold) & set(core_cat["shapes"]))
    error += len(pair) + len(clashing) + len(name_clashing)
    write(f"3. shape identifiers: unique {len(inverse)} / {len(fold)}, duplicates {pair or 'none'}; identifier clashes with the core catalogue (77 shapes) {len(clashing)}, name clashes {len(name_clashing)}")
    vk = {}
    for name in fold:
        s = dict(family="M", shape=name, geometry=fold[name]["geometry"])
        for ka in KAS:
            for pol in POLS:
                vk.setdefault(case_id_of(dict(geometry=s["geometry"], material="PEC", ka=float(ka), polarization=pol)), []).append((name, ka, pol))
    pair_v = sum(len(v) > 1 for v in vk.values())
    p10 = os.path.join(os.path.dirname(os.path.abspath(S.__file__)), "..", "data", "v1.0", "cases.jsonl")
    core_cat_v = {json.loads(z)["case_id"] for z in open(p10, encoding="utf-8") if z.strip()} if os.path.exists(p10) else None
    clash_v = len(set(vk) & core_cat_v) if core_cat_v is not None else None
    error += pair_v + (clash_v or 0) + (len(vk) != 8000)
    write(f"4. case identifiers: {len(vk)} unique (expected 8 000), duplicates {pair_v}; clashing with core v1.0 ({'none' if core_cat_v is None else len(core_cat_v)} identifiers) {clash_v}")
    # 5. validity, from the frozen numbers
    invalid = 0
    tips = dict(interior_min=360.0, edge_min=9.0, separation_min=9.0, N_max=0, R_min=9.0, r_ratio=9.0, mouth_min=9.0)
    for name, s in fold.items():
        extra = s["measures"] if s["subfamily"] == "cavity" else None
        passes, o, remaining = check_shape(s["subfamily"], s["geometry"], extra=extra, kind=s["kind"])
        if not passes:
            invalid += 1
            write(f"  INVALID: {name}: {remaining}")
        for a in o:                                                # do the recorded measures equal the re-measurement
            if a in s["measures"] and isinstance(o[a], float) and abs(o[a] - s["measures"][a]) > 1e-12 * max(1.0, abs(o[a])):
                invalid += 1; write(f"  MEASURE DIFFERENCE: {name}.{a}: {o[a]} ↔ {s['measures'][a]}")
        tips["N_max"] = max(tips["N_max"], o["N"])
        if s["geometry"]["kind"] == "polygon":
            tips["interior_min"] = min(tips["interior_min"], o["interior_min"]); tips["edge_min"] = min(tips["edge_min"], o["edge_min"])
            if o["separation_min"] is not None:
                tips["separation_min"] = min(tips["separation_min"], o["separation_min"])
            if s["subfamily"] == "cavity":
                tips["mouth_min"] = min(tips["mouth_min"], s["measures"]["mouth_a"])
        else:
            tips["R_min"] = min(tips["R_min"], o["R_min"]); tips["r_ratio"] = min(tips["r_ratio"], o["r_ratio"])
    error += invalid
    write(f"5. validity (re-measured from the frozen numbers): invalid {invalid}; extreme values: smallest interior angle {tips['interior_min']:.2f}°, shortest edge {tips['edge_min']:.4f} a, "
        f"non-adjacent edge distance ≥ {tips['separation_min']:.4f} a, smallest cavity mouth {tips['mouth_min']:.4f} a, N ≤ {tips['N_max']}, Fourier R_min ≥ {tips['R_min']:.4f} a, r_min / r_max ≥ {tips['r_ratio']:.3f}")
    # 6. independent test of simplicity
    rng = np.random.default_rng(1)
    P = rng.uniform(-1.05, 1.05, (4000, 2))
    mismatching = 0
    for name, s in fold.items():
        if s["geometry"]["kind"] == "polygon":
            V = np.asarray(s["geometry"]["vertices"], float)
            w = _winding(P, V)
            if np.any((w == 1) != _interior_pair_single(P, V)) or np.any((w != 0) & (w != 1)):
                mismatching += 1; write(f"  NOT SIMPLE (winding ↔ even-odd): {name}")
    error += mismatching
    write(f"6. simple polygon, independent test (winding number ↔ even-odd rule, 4 000 points): mismatching {mismatching} / {sum(s['geometry']['kind'] == 'polygon' for s in fold.values())}")
    # 7. splits
    B = json.load(open(SPLITS_FILE, encoding="utf-8"))
    new = json.loads(json.dumps(splits_build(fold)))
    excluded = set((B.get("excluded") or {}).get("shapes", []))
    if excluded:                        # flagged shapes are removed from the released splits; the split rule itself is unchanged
        for spec in new.values():
            if isinstance(spec, dict) and isinstance(spec.get("shapes"), list) and excluded & set(spec["shapes"]):
                spec["shapes"] = [x for x in spec["shapes"] if x not in excluded]; spec["shape_count"] = len(spec["shapes"])
        new["excluded"] = B["excluded"]
    b0, b2, b3 = set(B["B0"]["shapes"]), set(B["B2"]["shapes"]), set(B["B3"]["shapes"])
    full = {k: set(v["shapes"]) | {x for x in excluded if x in (B["excluded"].get("removed_from") or {}).get(k, [])} for k, v in B.items() if isinstance(v, dict) and isinstance(v.get("shapes"), list)}
    bh = (canonical(B) != canonical(new)) + (len(full["B0"]) != 640) + (len(full["B2"]) != 160) + (len(full["B3"]) != 200) + bool(b0 & b2 or b0 & b3 or b2 & b3) + ((b0 | b2 | b3 | excluded) != set(fold))
    bh += any(fold[a]["subfamily"] not in ("smooth", "polygon") for a in b0 | b2) + any(fold[a]["subfamily"] not in ("cavity", "sharp") for a in b3)
    error += bh
    d0 = {lower: sum(fold[a]["subfamily"] == lower for a in b0) for lower in ("smooth", "polygon")}
    write(f"7. splits: B0 {len(b0)} (smooth {d0['smooth']}, polygon {d0['polygon']}), B2 {len(b2)}, B3 {len(b3)}; disjoint and complete; same as rebuilt from the rule: {'yes' if bh == 0 else 'NO'}")
    write(f"ML CATALOGUE CHECK: {'PASSED' if error == 0 else 'FAILED'} ({error} errors)")
    return error


if __name__ == "__main__":
    import sys
    if "--write" in sys.argv:
        catalog_write(); print("written:", CATALOG_FILE, SPLITS_FILE)
    sys.exit(1 if catalog_check() else 0)
