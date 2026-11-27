"""Case schema and identifier, incidence angles, measurement points. The COMMON definition layer of the two solvers.

Case = (shape, material, ka, polarization). Unit λ = 1 (k = 2π), a = ka/(2π) = radius of the smallest enclosing circle (centre at the origin).
Time convention e^{jωt}; incident wave u_i = exp[jkρ cos(φ − φ0)] (φ0 is the direction the wave COMES FROM).
Identifier: first 12 hex digits of the sha256 of the canonical form of the {geometry, material, ka, polarization} dict (schema 1.0 key names, see below).
Canonical form: sorted keys, no spaces; every number '%.16e' (17 significant digits, round trip in double precision); −0 → 0.
"""
import hashlib, json
import numpy as np

SCHEMA = "series-a/1.0"
K = 2 * np.pi
TIME_CONVENTION = "exp(+jwt)"
UNIT = "lambda=1"


def canonical(o):
    if isinstance(o, dict):
        return "{" + ",".join(json.dumps(str(k), ensure_ascii=False) + ":" + canonical(o[k]) for k in sorted(o)) + "}"
    if isinstance(o, (list, tuple, np.ndarray)):
        return "[" + ",".join(canonical(v) for v in o) + "]"
    if isinstance(o, (bool, np.bool_)):
        return "true" if o else "false"
    if isinstance(o, (int, float, np.integer, np.floating)):
        return format(float(o) + 0.0, ".16e")
    if o is None:
        return "null"
    return json.dumps(str(o), ensure_ascii=False)


# Identifier vocabulary of schema 1.0 (kept fixed; do not translate).
# The identifiers of the released data are digests of the canonical text written with the key names and geometry kinds of
# the original implementation of version 1.0. The table below restores them before the digest, so that every identifier,
# every seed derived from an identifier (angles of incidence, random samples of the machine-learning set) and every split
# of the data set stays the same. Changing this table changes all of them.
_ID_KEYS_V1 = {"geometry": "geometri", "material": "malzeme", "polarization": "kutuplanma", "kind": "tur",
               "vertices": "kose", "center": "merkez", "scale": "olcek"}
_ID_KINDS_V1 = {"polygon": "cokgen", "circle": "daire", "ellipse": "elips"}


def _id_text_v1(o):
    """The object with the key names and geometry kinds of the identifier vocabulary of schema 1.0."""
    if isinstance(o, dict):
        return {_ID_KEYS_V1.get(k, k): (_ID_KINDS_V1.get(v, v) if k == "kind" else _id_text_v1(v)) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_id_text_v1(v) for v in o]
    return o


def _digest(o):
    return hashlib.sha256(canonical(_id_text_v1(o)).encode("utf-8")).hexdigest()[:12]


def shape_id(geometry):
    return _digest(geometry)


def case_id(case):
    return _digest(dict(geometry=case["geometry"], material=case["material"], ka=case["ka"], polarization=case["polarization"]))


def _corner_info(V):
    """Corner metadata (Umul's notation: interior angle of the wedge 2π − ψ, n = ψ/π). Part of the common definition layer, independent of the solvers."""
    V = np.asarray(V, float)
    M = len(V)
    inner = np.zeros(M)
    for i in range(M):
        e1 = V[(i - 1) % M] - V[i]; e2 = V[(i + 1) % M] - V[i]
        inner[i] = np.degrees((-np.arctan2(e1[0] * e2[1] - e1[1] * e2[0], e1 @ e2)) % (2 * np.pi))
    return inner, np.hypot(*(np.roll(V, -1, axis=0) - V).T)


def make_case(shape, ka, polarization, material="PEC"):
    """shape: output of `shapes.shape(name)` (family, shape, geometry, [cavity_axis]). Returns: case dict (JSON-serializable)."""
    assert polarization in ("TM", "TE") and material == "PEC"
    g = shape["geometry"]
    v = dict(schema=SCHEMA, family=shape["family"], shape=shape["shape"], geometry=g, material=material, ka=float(ka), polarization=polarization,
             time_convention=TIME_CONVENTION, unit=UNIT)
    for key in ("cavity_axis", "seed"):
        if key in shape:
            v[key] = shape[key]
    if g["kind"] == "polygon":
        inner, edge = _corner_info(g["vertices"])
        a = float(ka) / K
        v["corners"] = dict(interior_angle_deg=inner.tolist(), psi_deg=(360.0 - inner).tolist(), n=((360.0 - inner) / 180.0).tolist(), edge_lambda=(a * edge).tolist())
    v["shape_id"] = shape_id(g)
    v["case_id"] = case_id(v)
    return v


def incidence_angles(case, n=8):
    """Incidence angles of the FEM comparison: general angle 0.3 rad; grazing along the longest edge (both directions); normal to the longest edge;
    bisector of the sharpest corner; normal of the cavity mouth (without a cavity: bisector of the most concave corner); the rest random, seeded by the shape identifier.
    Smooth curve: 0.3, 0, π/2, π, 3π/2 + seeded random. Returns: (n,) array in [0, 2π)."""
    g = case["geometry"]
    rng = np.random.default_rng(int(case["shape_id"], 16) % (2 ** 32))
    L = [0.3]
    if g["kind"] == "polygon":
        V = np.asarray(g["vertices"], float)
        M = len(V)
        inner, edge = _corner_info(V)
        i = int(np.argmax(edge))
        e = V[(i + 1) % M] - V[i]
        te = float(np.arctan2(e[1], e[0]))
        L += [te, te + np.pi, te - np.pi / 2]                      # grazing (both directions), normal incidence from the outward normal side
        j = int(np.argmin(inner))
        b = (V[(j - 1) % M] - V[j]) / edge[(j - 1) % M] + (V[(j + 1) % M] - V[j]) / edge[j]
        L.append(float(np.arctan2(-b[1], -b[0])))                  # head-on to the sharp tip
        if "cavity_axis" in case:
            p0, p1 = np.asarray(case["cavity_axis"], float)
            L.append(float(np.arctan2(p1[1] - p0[1], p1[0] - p0[0])))      # into the mouth
        elif np.max(inner) > 180.0 + 1e-9:
            j = int(np.argmax(inner))
            b = (V[(j - 1) % M] - V[j]) / edge[(j - 1) % M] + (V[(j + 1) % M] - V[j]) / edge[j]
            L.append(float(np.arctan2(b[1], b[0])))                # from the direction the concave corner faces
    else:
        L += [0.0, np.pi / 2, np.pi, 3 * np.pi / 2]
    while len(L) < n:
        L.append(float(rng.uniform(0, 2 * np.pi)))
    return np.mod(np.array(L[:n], float), 2 * np.pi)


def measurement_points(case):
    """Near-field measurement sets (unit λ = 1). Returns: {name: (X, Y)} and {name: smallest distance to the boundary (lower bound)}.
      ring:   720 points on the enclosing circle + 0.5λ (every case)
      cavity: 64 points on the cavity axis (from 5 % above the floor up to the mouth plane)"""
    a = case["ka"] / K
    th = 2 * np.pi * (np.arange(720) + 0.5) / 720
    N = {"ring": ((a + 0.5) * np.cos(th), (a + 0.5) * np.sin(th))}
    D = {"ring": 0.5}
    if "cavity_axis" in case:
        p0, p1 = a * np.asarray(case["cavity_axis"], float)
        u = 0.05 + 0.95 * (np.arange(64) + 0.5) / 64
        P = p0[None] + u[:, None] * (p1 - p0)[None]
        V = a * np.asarray(case["geometry"]["vertices"], float)
        A = V; B = np.roll(V, -1, axis=0); e = B - A
        w = P[:, None, :] - A[None]
        t = np.clip(np.sum(w * e[None], axis=2) / np.sum(e * e, axis=1)[None], 0, 1)
        q = w - t[..., None] * e[None]
        N["cavity"] = (P[:, 0], P[:, 1])
        D["cavity"] = float(np.sqrt(np.min(np.sum(q * q, axis=2))))
    return N, D
