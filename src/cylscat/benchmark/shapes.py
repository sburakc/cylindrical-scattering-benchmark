"""Named shapes of the core set (unit shape: smallest enclosing circle = unit circle, centre at the origin; polygons counter-clockwise).

Each function returns the `geometry` dict of the case JSON and the metadata.
Families (77 core shapes): A circle (1) · B smooth curves (24) · C convex polygon (24) · D concave polygon (16) · E cavity (12).
The random ML set (1 000 shapes) is not in this file.

FROZEN CATALOGUE: `catalog_v1.json`. The DEFINITION of a shape is the numbers in that file; `shape(name)` reads them. The builders in this file
document the origin and regenerate the file (`python -m cylscat.benchmark.shapes --write`). Reason: the case identifier is a digest of the 17-digit
text of the vertex coordinates; if a `tan` / `cos` call or the random number generator of a builder changes the last digit under another numpy version, the identifier changes.
`python -m cylscat.benchmark.shapes`: builders ↔ frozen file (bit-identical on the same machine), unique identifiers, family counts, angle and edge limits.

Choices not fixed by the family definition (which gives only counts or names):
  · random Fourier (21): generator `random_fourier`, seeds 1–21 (6 harmonics, amplitude 0.08);
  · random convex polygon (12): random vertices on a circle + random affine stretch; interior angle 40°–150°, shortest edge ≥ 0.25 a;
  · random concave polygon (10): star-shaped with respect to the origin; interior angle 45°–300°, distance from a straight angle ≥ 20°, at least one interior angle ≥ 200°, shortest edge ≥ 0.2 a;
  · arrowhead 300°: unique solution under the rule smallest interior angle 20° (tip and two arms 20°, notch 300°);
  · five-pointed star: inner / outer radius 0.5 (tip 52.6°, notch 235.4°); the 36° tip of the regular pentagram needs N = 12 800 under the node rule;
  · necked cavity (4): depth / width ∈ {1, 2} × neck / width ∈ {0.5, 0.25}, wall 0.2;
  · ka = 400 slice (20 shapes): `KA400_SHAPES`.
"""
import copy, json, os
import numpy as np
from ..engine.bie.geometry import polygon_normalize, fourier_normalize


def _polygon(V, axis=None):
    """Maps the vertices to the unit shape; maps the cavity axis (2 points), if given, with the same transform."""
    from ..engine.bie.geometry import smallest_circle, polygon_area
    V = np.asarray(V, float)
    if polygon_area(V) < 0:
        V = V[::-1]
    c, r = smallest_circle(V)
    g = dict(kind="polygon", vertices=((V - c) / r).tolist())
    extra = {}
    if axis is not None:
        extra["cavity_axis"] = ((np.asarray(axis, float) - c) / r).tolist()
    return g, extra


def regular_polygon(M):
    th = np.pi / M + 2 * np.pi * np.arange(M) / M
    return dict(kind="polygon", vertices=np.c_[np.cos(th), np.sin(th)].tolist()), {}


def rectangle(ratio):
    return _polygon([[-ratio, -1], [ratio, -1], [ratio, 1], [-ratio, 1]])


def rhombus(acute_angle_deg):
    t = np.tan(np.radians(acute_angle_deg / 2))
    return _polygon([[1, 0], [0, t], [-1, 0], [0, -t]])


def isosceles_triangle(peak_deg):
    t = np.tan(np.radians(peak_deg / 2))
    return _polygon([[1, 0], [-1, 2 * t], [-1, -2 * t]])


def L_shape():
    return _polygon([[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]])


def arrowhead(concave_deg):
    """Tip (1, 0), rear vertices (−1, ±1), notch (−c, 0); interior angle at the notch `concave_deg` (> 180)."""
    half_angle = np.radians((360.0 - concave_deg) / 2)
    c = 1.0 - 1.0 / np.tan(half_angle)
    return _polygon([[1, 0], [-1, 1], [-c, 0], [-1, -1]])


def arrowhead_angles(concave_deg, arm_deg):
    """Arrowhead from its angles: notch at the origin (interior angle `concave_deg`), interior angle of the two arm vertices `arm_deg`, tip on the +x axis.
    Exterior half-angle of the notch h = (360 − concave)/2; tip half-angle β = h − arm (triangle notch–arm–tip). 300° with arm 20° → tip 20° (rule smallest interior angle 20°:
    in a quadrilateral 300 + 3 × 20 = 360, no other solution). `arrowhead(300)` makes the arms 3.4°; therefore it is not used."""
    h = np.radians((360.0 - concave_deg) / 2); arm = np.radians(arm_deg); beta = h - arm
    assert beta > 0
    d = np.sin(arm) / np.sin(beta)                                # notch–tip length (notch–arm = 1)
    return _polygon([[d, 0], [-np.cos(h), np.sin(h)], [0, 0], [-np.cos(h), -np.sin(h)]])


def T_shape():
    """Stem [−0.5, 0.5] × [0, 2], bar [−1.5, 1.5] × [2, 3]."""
    return _polygon([[-0.5, 0], [0.5, 0], [0.5, 2], [1.5, 2], [1.5, 3], [-1.5, 3], [-1.5, 2], [-0.5, 2]])


def star_polygon(tips=5, inner_outer=0.5):
    """Star polygon with `tips` points: outer vertices at radius 1, inner vertices at radius `inner_outer` (at the mid-angle)."""
    th = np.pi / 2 + np.pi * np.arange(2 * tips) / tips
    r = np.where(np.arange(2 * tips) % 2 == 0, 1.0, float(inner_outer))
    return _polygon(np.c_[r * np.cos(th), r * np.sin(th)])


def _angle_edge(V):
    from .schema import _corner_info
    return _corner_info(V)


def random_convex(seed, M, interior_min=40.0, interior_max=150.0, edge_min=0.25):
    """Random convex polygon: M random vertices on a circle, random affine stretch (1–2.5) and rotation. The sub-seed increases until the conditions hold:
    interior angles [interior_min, interior_max], shortest edge ≥ edge_min (unit: enclosing radius)."""
    for attempt in range(10000):
        rng = np.random.default_rng([int(seed), int(M), attempt])
        th = np.sort(rng.uniform(0, 2 * np.pi, M))
        P = np.c_[np.cos(th) * rng.uniform(1.0, 2.5), np.sin(th)]
        f = rng.uniform(0, np.pi)
        P = P @ np.array([[np.cos(f), np.sin(f)], [-np.sin(f), np.cos(f)]])
        V = polygon_normalize(P)
        inner, edge = _angle_edge(V)
        if inner.min() >= interior_min and inner.max() <= interior_max and edge.min() >= edge_min:
            return dict(kind="polygon", vertices=V.tolist()), dict(seed=int(seed), sub_seed=attempt)
    raise RuntimeError("no polygon satisfying the conditions was found")


def random_concave(seed, M, interior_min=45.0, interior_max=300.0, straight_margin=20.0, concave_min=200.0, edge_min=0.2):
    """Random concave polygon, star-shaped with respect to the origin (not self-intersecting): angles at equal spacing ± 30 %, radii in [0.35, 1].
    Conditions: interior angles [interior_min, interior_max], |interior angle − 180°| ≥ straight_margin, at least one interior angle ≥ concave_min, shortest edge ≥ edge_min."""
    for attempt in range(10000):
        rng = np.random.default_rng([int(seed), int(M), attempt])
        th = rng.uniform(0, 2 * np.pi) + 2 * np.pi * (np.arange(M) + rng.uniform(-0.3, 0.3, M)) / M
        r = rng.uniform(0.35, 1.0, M)
        V = polygon_normalize(np.c_[r * np.cos(th), r * np.sin(th)])
        inner, edge = _angle_edge(V)
        if inner.min() >= interior_min and inner.max() <= interior_max and np.min(np.abs(inner - 180.0)) >= straight_margin and inner.max() >= concave_min and edge.min() >= edge_min:
            return dict(kind="polygon", vertices=V.tolist()), dict(seed=int(seed), sub_seed=attempt)
    raise RuntimeError("no polygon satisfying the conditions was found")


def necked_cavity(depth_width, neck, wall=0.2):
    """Necked cavity with the mouth facing up: inner width 1, inner depth `depth_width`, mouth (neck) width `neck` (< 1), wall, floor and
    ceiling thickness `wall`. Cavity axis from the floor to the outer plane of the mouth."""
    w, d, t, g = 1.0, float(depth_width), float(wall), float(neck)
    assert 0 < g < w
    W, H = w + 2 * t, d + 2 * t
    V = [[-W / 2, 0], [W / 2, 0], [W / 2, H], [g / 2, H], [g / 2, H - t], [w / 2, H - t], [w / 2, t], [-w / 2, t], [-w / 2, H - t], [-g / 2, H - t],
         [-g / 2, H], [-W / 2, H]]
    return _polygon(V, axis=[[0, t], [0, H]])


def plus(arm=1.0, arm_width=0.5):
    e, L = arm_width / 2, arm
    return _polygon([[e, e], [L, e], [L, -e], [e, -e], [e, -L], [-e, -L], [-e, -e], [-L, -e], [-L, e], [-e, e], [-e, L], [e, L]][::-1])


def U_cavity(depth_width, wall=0.2):
    """U cavity with the mouth facing up: cavity width 1, depth `depth_width`, wall and floor thickness `wall` (in width units)."""
    w, d, t = 1.0, float(depth_width), float(wall)
    W, H = w + 2 * t, d + t
    V = [[-W / 2, 0], [W / 2, 0], [W / 2, H], [w / 2, H], [w / 2, t], [-w / 2, t], [-w / 2, H], [-W / 2, H]]
    return _polygon(V, axis=[[0, t], [0, H]])


def ellipse(b_a):
    return dict(kind="ellipse", b_a=float(b_a)), {}


def g1_star(eps=0.3, m=5):
    """G1 star r = (1 + ε cos mθ)/(1 + ε): the enclosing circle is centred at the origin by symmetry."""
    ac = [0.0] * m
    ac[m - 1] = float(eps)
    return dict(kind="fourier", ac=ac, bs=[0.0] * m, center=[0.0, 0.0], scale=1.0 / (1.0 + eps)), {}


def random_fourier(seed, mmax=6, amplitude=0.08):
    rng = np.random.default_rng(seed)
    ac = (rng.normal(size=mmax) * amplitude).tolist(); bs = (rng.normal(size=mmax) * amplitude).tolist()
    ctr, meas = fourier_normalize(ac, bs)
    return dict(kind="fourier", ac=ac, bs=bs, center=list(ctr), scale=meas), dict(seed=int(seed))


SHAPES = {
    # name: (family, builder)            in family order; the first 17 names have the same geometry (same identifier) as in the catalogue of the pilot run (v0.5)
    # ---- A circle (1)
    "circle": ("A", lambda: (dict(kind="circle"), {})),
    # ---- B smooth curves (24): ellipse 2:1, 4:1; G1 star; random Fourier 21
    "ellipse_2": ("B", lambda: ellipse(0.5)),
    "ellipse_4": ("B", lambda: ellipse(0.25)),
    "star_g1": ("B", g1_star),
    **{f"fourier_r{i}": ("B", (lambda i=i: random_fourier(i))) for i in range(1, 22)},
    # ---- C convex polygon (24): regular M = 3, 4, 5, 6, 8; rectangle 2:1, 4:1, 8:1; rhombus 30°, 60°; isosceles triangle 20°, 40°; random 12
    "triangle_60": ("C", lambda: regular_polygon(3)),
    "square": ("C", lambda: regular_polygon(4)),
    "pentagon": ("C", lambda: regular_polygon(5)),
    "hexagon": ("C", lambda: regular_polygon(6)),
    "octagon": ("C", lambda: regular_polygon(8)),
    "rectangle_2": ("C", lambda: rectangle(2.0)),
    "rectangle_4": ("C", lambda: rectangle(4.0)),
    "rectangle_8": ("C", lambda: rectangle(8.0)),
    "rhombus_30": ("C", lambda: rhombus(30.0)),
    "rhombus_60": ("C", lambda: rhombus(60.0)),
    "triangle_20": ("C", lambda: isosceles_triangle(20.0)),
    "triangle_40": ("C", lambda: isosceles_triangle(40.0)),
    **{f"polygon_r{i}": ("C", (lambda i=i: random_convex(i, (3, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 8)[i - 1]))) for i in range(1, 13)},
    # ---- D concave polygon (16): L; arrowhead 240°, 300°; plus; T; five-pointed star; random 10
    "L": ("D", L_shape),
    "arrow_240": ("D", lambda: arrowhead(240.0)),
    "arrow_300": ("D", lambda: arrowhead_angles(300.0, 20.0)),
    "plus": ("D", plus),
    "T": ("D", T_shape),
    "star_5": ("D", lambda: star_polygon(5, 0.5)),
    **{f"concave_r{i}": ("D", (lambda i=i: random_concave(i, (5, 5, 6, 6, 7, 7, 8, 8, 9, 10)[i - 1]))) for i in range(1, 11)},
    # ---- E cavity (12): U cavity depth / width 0.5, 1, 2, 4 × wall 0.2 and 0.1 (8); necked cavity (4)
    "U_05": ("E", lambda: U_cavity(0.5)),
    "U_1": ("E", lambda: U_cavity(1.0)),
    "U_2": ("E", lambda: U_cavity(2.0)),
    "U_4": ("E", lambda: U_cavity(4.0)),
    "U_05_thin": ("E", lambda: U_cavity(0.5, wall=0.1)),
    "U_1_thin": ("E", lambda: U_cavity(1.0, wall=0.1)),
    "U_2_thin": ("E", lambda: U_cavity(2.0, wall=0.1)),
    "U_4_thin": ("E", lambda: U_cavity(4.0, wall=0.1)),
    "neck_1_50": ("E", lambda: necked_cavity(1.0, 0.5)),
    "neck_1_25": ("E", lambda: necked_cavity(1.0, 0.25)),
    "neck_2_50": ("E", lambda: necked_cavity(2.0, 0.5)),
    "neck_2_25": ("E", lambda: necked_cavity(2.0, 0.25)),
}
FAMILY_COUNTS = dict(A=1, B=24, C=24, D=16, E=12)                 # shapes per family
# ka = 400 slice (20 shapes): the 17 named shapes of the pilot catalogue (v0.5) + one shape of each new kind
KA400_SHAPES = ("circle", "ellipse_2", "ellipse_4", "star_g1", "fourier_r1", "fourier_r2", "triangle_60", "square", "hexagon", "rectangle_4", "rhombus_30",
                   "triangle_20", "L", "arrow_240", "plus", "star_5", "U_1", "U_2", "U_4_thin", "neck_1_50")
CAVITIES = tuple(name for name, (family, _) in SHAPES.items() if family == "E")
CATALOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "catalog_v1.json")
_CATALOG = None


def _generate(name):
    family, build = SHAPES[name]
    g, extra = build()
    return dict(family=family, shape=name, geometry=g, **extra)


def catalog():
    """Frozen catalogue (name → dict(family, shape, geometry, extra metadata)); built from the builders when the file is missing."""
    global _CATALOG
    if _CATALOG is None:
        if os.path.exists(CATALOG_FILE):
            _CATALOG = json.load(open(CATALOG_FILE, encoding="utf-8"))["shapes"]
        else:
            _CATALOG = {name: _generate(name) for name in SHAPES}
    return _CATALOG


def shape(name):
    """Returns: dict(family, shape, geometry, extra metadata). Source: frozen catalogue (`catalog_v1.json`)."""
    K_ = catalog()
    return copy.deepcopy(K_[name]) if name in K_ else _generate(name)


def catalog_write():
    from . import strictjson
    from .schema import shape_id
    S = {name: _generate(name) for name in SHAPES}
    strictjson.dump(dict(version="catalog-v1", date="2026-11-25", description="The 77 shapes of the core set (unit shape: smallest enclosing circle = unit circle). The numbers in this file define the shapes.", shape_ids={name: shape_id(S[name]["geometry"]) for name in S}, ka400=list(KA400_SHAPES), shapes=S),
               open(CATALOG_FILE, "w", encoding="utf-8"), indent=1)
    return S


def catalog_check(write=print):
    """Returns: error count. Builders ↔ frozen file (canonical form), unique identifiers, family counts, angle and edge limits."""
    from .schema import canonical, shape_id, _corner_info
    error = 0
    D = json.load(open(CATALOG_FILE, encoding="utf-8"))["shapes"]
    error += (list(D) != list(SHAPES))
    sid = {}
    for name in SHAPES:
        u = _generate(name)
        if canonical(u) != canonical(D[name]):
            error += 1; write(f"  DIFFERENT: {name} (builder ↔ frozen)")
        sid.setdefault(shape_id(D[name]["geometry"]), []).append(name)
    pair = {k: v for k, v in sid.items() if len(v) > 1}
    error += len(pair)
    count = {}
    for name in D:
        count[D[name]["family"]] = count.get(D[name]["family"], 0) + 1
    error += (count != FAMILY_COUNTS)
    least_angle, least_edge = 360.0, 9.0
    for name in D:
        g = D[name]["geometry"]
        if g["kind"] == "polygon":
            inner, edge = _corner_info(g["vertices"])
            least_angle = min(least_angle, float(inner.min())); least_edge = min(least_edge, float(edge.min()))
            if inner.min() < 20.0 - 1e-9:
                error += 1; write(f"  INTERIOR ANGLE < 20°: {name} {inner.min():.2f}")
    error += any(name not in D for name in KA400_SHAPES) + (len(set(KA400_SHAPES)) != 20)
    write(f"catalogue: {len(D)} shapes, family counts {count} (expected {FAMILY_COUNTS}), unique shape identifiers {len(sid)}, duplicates {pair or 'none'}, "
        f"smallest interior angle {least_angle:.2f}°, shortest edge {least_edge:.4f} a, ka = 400 slice {len(KA400_SHAPES)} shapes; errors {error}")
    return error


if __name__ == "__main__":
    import sys
    if "--write" in sys.argv:
        catalog_write(); print("written:", CATALOG_FILE)
    sys.exit(1 if catalog_check() else 0)
