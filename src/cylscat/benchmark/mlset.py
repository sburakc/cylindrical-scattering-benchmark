"""Loader and metric of the machine-learning set (tasks U, J, Y-geo, Y-phi0; splits B0-B4 of `splits.json`).

    from cylscat.benchmark import mlset
    S = mlset.load("DATA/ml_v1.0", "J", "B2")                 # samples of a task and split (lazy: arrays are read per case)
    for case, x in S:                                         # one stored case at a time; x["target"] has the samples on axis 0
        pred = my_model(case, x)                              # same shape as x["target"]
        r = mlset.metric("J", pred, x)                        # mask and weights are taken from x

A sample is the pair of a case and an angle of incidence. Tasks and the array of one sample (λ = 1, time convention e^{jωt}):
  U       far field f(φ; φ0) at the M0 observation angles φ_i = 2π i / M0 (one column of `far/F`)            target (n, M0)
  J       surface density at the N Nystrom nodes (TM ∂u/∂n of the total field, TE u; `current/density`)    target (n, N)
          with the quadrature weights `current/weight` (L2(ds)) and the flags `current/reliable` (1: outside the corner mask
          and above the round-off floor; in cornered TM the density next to a corner is not data)
  Y-geo   scattered field on the 128 x 128 grid of cell centres of [-1.6a, 1.6a]^2 (`grid/us`), 8 random φ0 per case,
          ka <= 20; `grid/mask` = 1 outside the obstacle and at least 0.004a from the boundary (us = 0 elsewhere)  target (n, 128, 128)
  Y-phi0  the same grid for the four core shapes circle, square, L and U_1 (`grid_phi0/us`), 16 ka random φ0 per case
The input channels of Y (incident field, mask, coordinates) follow from φ0 and the grid in closed form; `read` returns x, y and a.

Splits (`splits.json`, defined on the shapes; the split of a shape does not depend on the order of the catalogue):
  B0  training: 80 % of the smooth curves and of the polygons with interior angles >= 60 degrees, ka in {5, 10, 20},
      the angles of incidence that are not held out
  B1  the B0 cases at the held-out angles (`B1.held_phi0`): Y-geo the angles 6 and 7 of 8; J the angles with index % 4 == 3 of 32;
      U the columns with index % 4 == 3. Every column of the far-field matrix can be recovered from the full matrix, so for U the
      held-out columns only define a COMMON TEST SET (B1-U), not a test of generalization.
  B2  unseen shapes: the remaining 20 % of the same pool, ka in {5, 10, 20}, all angles
  B3  out of family: the 100 cavities and the 100 sharp polygons (absent from training), ka in {5, 10, 20}, all angles
  B4  ka extrapolation: tasks U and J at ka = 40 (all shapes of the ML set) and, with `core_data`, the core set at ka = 50-200.
      The ML set has no grid at ka = 40: for the near field use task Y-phi0 with split "B4" (its four shapes at ka = 40). That test
      rests on four fixed shapes only.
  Task Y-phi0 has no shape split: split "all" (24 cases) or "B4" (ka = 40, 8 cases).
The two shapes flagged in the catalogue (defective finite element geometry, `splits.json` -> `excluded`) are left out of every split;
`include_excluded=True` restores them (this reproduces the splits of the learned baseline of the article: B0 640, B2 160 shapes).
`splits.json` -> `shape_split` gives the split of the generation rule for all 1 000 shapes, including the two excluded ones.

Metric (`metric`): masked complex relative L2 error of each sample,
      e_i = sqrt( sum_k w_k m_ik |p_ik - r_ik|^2 / sum_k w_k m_ik |r_ik|^2 ),
  with the mask m (J: `reliable`; Y: the grid mask; U: none) and the weights w (J: quadrature weights; U, Y: 1); the mean and the
  median over the samples are reported. The relative L2 error of a prediction of zero is 1. The labels carry their own error bars
  (`tier_*`, `error_bar_*` of each case; the ML current and grids are stored in single precision, relative rounding <= 2^-24):
  differences below these levels are not resolved by the data.
"""
import glob
import json
import os
import re

import numpy as np

TASKS = ("U", "J", "Y-geo", "Y-phi0")
SPLITS = ("B0", "B1", "B2", "B3", "B4")
_ALIASES = {"Y_geo": "Y-geo", "Ygeo": "Y-geo", "Y-geo": "Y-geo", "Y_phi0": "Y-phi0", "Yphi0": "Y-phi0", "Y-phi0": "Y-phi0", "U": "U", "J": "J"}
HERE = os.path.dirname(os.path.abspath(__file__))
SPLITS_JSON = os.path.join(HERE, "splits.json")
N_GRID_HELD = (6, 7)                                   # B1, Y-geo: the last two of the 8 random angles


def task_name(task):
    if task not in _ALIASES:
        raise ValueError(f"unknown task {task!r}; tasks: {TASKS}")
    return _ALIASES[task]


def read_splits(path=SPLITS_JSON):
    """The frozen splits; the held-out rules of B1 are checked against the text of the file."""
    s = json.load(open(path, encoding="utf-8"))
    h = s["B1"]["held_phi0"]
    if not ("6, 7" in h["Y_geo"] and "% 4 == 3" in h["J"] and "% 4 == 3" in h["U"]):
        raise ValueError(f"{path}: unexpected held-out rule of B1: {h}")
    return s


def held(task, n):
    """Boolean array (n,): the angles of incidence of a case that B1 holds out (task U: columns of the matrix)."""
    i = np.arange(n)
    if task == "Y-geo":
        return np.isin(i, N_GRID_HELD)
    return i % 4 == 3


def _ka_of(path):
    m = re.search(r"_ka([0-9.]+)\.h5$", os.path.basename(path))
    return float(m.group(1)) if m else None


def _txt(v):
    return v.decode() if isinstance(v, bytes) else (v.item() if isinstance(v, np.generic) else v)


class Samples:
    """Samples of one task and split. `cases`: one dict per stored case (file, case_id, shape, subfamily, family, ka, polarization,
    tier, tier_far, tier_near, tier_current, error_bar_far, error_bar_near, error_bar_current, columns = indices of the angles
    used, n_angles); `len()` = number of samples. Arrays are read per case (`read`, iteration)."""

    GROUP = {"U": "far", "J": "current", "Y-geo": "grid", "Y-phi0": "grid_phi0"}

    def __init__(self, task, split, cases):
        self.task, self.split, self.cases = task, split, cases

    def __len__(self):
        return int(sum(len(c["columns"]) for c in self.cases))

    def __repr__(self):
        return f"Samples(task={self.task!r}, split={self.split!r}, cases={len(self.cases)}, samples={len(self)})"

    def summary(self):
        """Counts of cases and samples by ka, polarization, subfamily and tier."""
        out = dict(task=self.task, split=self.split, cases=len(self.cases), samples=len(self))
        for key in ("ka", "polarization", "subfamily", "tier"):
            d = {}
            for c in self.cases:
                k = str(c[key])
                d[k] = d.get(k, 0) + len(c["columns"])
            out["samples_by_" + key] = dict(sorted(d.items()))
        return out

    def _arrays(self, g, case):
        cols = np.asarray(case["columns"], int)
        if self.task == "U":
            F = g["far/F"][...]
            return dict(target=F[:, cols].T, phi=g["far/phi"][...], phi0=g["far/phi0"][...][cols])
        if self.task == "J":
            a = g["current"]
            return dict(target=a["density"][...][:, cols].T, mask=a["reliable"][...][:, cols].T.astype(bool), weight=a["weight"][...],
                        node_xy=a["node_xy"][...], phi0=a["phi0_32"][...][cols])
        y = g[self.GROUP[self.task]]
        from ..engine.ml.grid import grid_xy
        a_ = case["ka"] / (2 * np.pi)
        X, Y = grid_xy(a_)
        return dict(target=y["us"][...][cols], mask=y["mask"][...].astype(bool), phi0=y["phi0"][...][cols], x=X, y=Y, a=a_)

    def read(self, case):
        """Arrays of one case (dict; the samples are on axis 0 of `target` and of a per-sample `mask`)."""
        import h5py
        with h5py.File(case["file"], "r") as f:
            return self._arrays(f[case["case_id"]], case)

    def __iter__(self):
        import h5py
        f, name = None, None
        try:
            for c in self.cases:
                if c["file"] != name:
                    if f is not None:
                        f.close()
                    f, name = h5py.File(c["file"], "r"), c["file"]
                yield c, self._arrays(f[c["case_id"]], c)
        finally:
            if f is not None:
                f.close()


def _scan(files, keep, group):
    """Case dicts of the groups of `files` that satisfy keep(attrs) and hold `group`."""
    import h5py
    out = []
    for p in files:
        with h5py.File(p, "r") as f:
            for k in sorted(f.keys()):
                g = f[k]
                if group not in g:
                    continue
                a = g.attrs
                v = g["verification"].attrs
                c = dict(file=p, case_id=k, shape=_txt(a["shape"]), family=_txt(a["family"]), subfamily=_txt(a.get("subfamily", a["family"])),
                         ka=float(a["ka"]), polarization=_txt(a["polarization"]))
                for t in ("tier", "tier_far", "tier_near", "tier_current", "error_bar_far", "error_bar_near", "error_bar_current"):
                    c[t] = _txt(v[t]) if t in v else None
                if not keep(c):
                    continue
                if group == "far":
                    c["n_angles"] = int(g["far/phi0"].shape[0])
                elif group == "current":
                    c["n_angles"] = int(g["current/phi0_32"].shape[0])
                else:
                    c["n_angles"] = int(g[group]["phi0"].shape[0])
                out.append(c)
    return out


def load(data, task, split, core_data=None, include_excluded=False, polarization=None, splits=None):
    """Samples of `task` in `split` from the ML set in folder `data` (e.g. DATA/ml_v1.0).

    core_data: folder of the core set (e.g. DATA/v1.0); only used by split B4 of the tasks U and J (core set at ka = 50-200).
    include_excluded: also use the two flagged shapes (as the learned baseline of the article did).
    polarization: None, "TM" or "TE".  splits: path of a splits file (default: the frozen `splits.json` of the package)."""
    task = task_name(task)
    S = read_splits(splits or SPLITS_JSON)
    excluded = set() if include_excluded else set((S.get("excluded") or {}).get("shapes", []))
    group = Samples.GROUP[task]
    pol_ok = (lambda c: True) if polarization is None else (lambda c: c["polarization"] == polarization)
    if not os.path.isdir(data):
        raise FileNotFoundError(f"ML data folder not found: {data!r}")
    if task == "Y-phi0":
        if split not in ("all", "B4", None):
            raise ValueError("task Y-phi0 has no shape split: use split 'all' or 'B4' (ka = 40)")
        files = sorted(glob.glob(os.path.join(data, "Yphi0_ka*.h5")))
        kas = set(S["B4"]["ml_ka"]) if split == "B4" else None
        cases = _scan([p for p in files if kas is None or _ka_of(p) in kas], lambda c: pol_ok(c), group)
        for c in cases:
            c["columns"] = list(range(c["n_angles"]))
        return Samples(task, split or "all", cases)
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; splits: {SPLITS}")
    if split == "B4":
        if task not in S["B4"]["tasks"]:
            raise ValueError(f"split B4 is defined for the tasks {S['B4']['tasks']}; for the near field use task 'Y-phi0' with split 'B4'")
        kas = set(S["B4"]["ml_ka"])
        files = [p for p in sorted(glob.glob(os.path.join(data, "M_*_ka*.h5"))) if _ka_of(p) in kas]
        cases = _scan(files, lambda c: c["shape"] not in excluded and pol_ok(c), group)
        if core_data is not None:
            ck = set(S["B4"]["core_ka"])
            cf = [p for p in sorted(glob.glob(os.path.join(core_data, "*_ka*.h5"))) if _ka_of(p) in ck]
            if not cf:
                raise FileNotFoundError(f"no core-set file at ka = {sorted(ck)} in {core_data!r}")
            cases += _scan(cf, pol_ok, group)
        for c in cases:
            c["columns"] = list(range(c["n_angles"]))
        return Samples(task, split, cases)
    pool = "B0" if split == "B1" else split
    shapes = set(S[pool]["shapes"]) | ({x for x in (S.get("excluded") or {}).get("removed_from", {}).get(pool, [])} if include_excluded else set())
    shapes -= excluded
    kas = set(S[pool]["ka"])
    files = [p for p in sorted(glob.glob(os.path.join(data, "M_*_ka*.h5"))) if _ka_of(p) in kas]
    cases = _scan(files, lambda c: c["shape"] in shapes and pol_ok(c), group)
    for c in cases:
        h = held(task, c["n_angles"])
        if split == "B0":
            c["columns"] = [int(i) for i in np.nonzero(~h)[0]]
        elif split == "B1":
            c["columns"] = [int(i) for i in np.nonzero(h)[0]]
        else:
            c["columns"] = list(range(c["n_angles"]))
    return Samples(task, split, cases)


def metric(task, pred, ref, mask=None, weight=None):
    """Masked complex relative L2 error per sample, and its mean and median over the samples (module docstring).

    pred, ref: complex arrays with the samples on axis 0 (U: (n, M0); J: (n, N); Y: (n, 128, 128)); `ref` may also be the dict
    returned by `Samples.read` (its target, mask and weight are used unless mask / weight are given).
    mask: boolean, broadcastable to ref (True = counted). Required for Y-geo and Y-phi0 (the field outside the mask is not data).
    weight: per-point weights broadcastable to ref (J: the quadrature weights `current/weight`).
    Returns: dict(task, n, mean, median, errors (n,))."""
    task = task_name(task)
    if isinstance(ref, dict):
        mask = ref.get("mask") if mask is None else mask
        weight = ref.get("weight") if weight is None else weight
        ref = ref["target"]
    pred = np.asarray(pred); ref = np.asarray(ref)
    if pred.shape != ref.shape:
        raise ValueError(f"pred has shape {pred.shape}, ref has shape {ref.shape}")
    if task in ("Y-geo", "Y-phi0") and mask is None:
        raise ValueError(f"task {task}: give the grid mask (the field outside the mask is not data)")
    if task == "J" and weight is None:
        raise ValueError("task J: give the quadrature weights (current/weight; L2(ds))")
    m = np.ones(ref.shape, bool) if mask is None else np.broadcast_to(np.asarray(mask, bool), ref.shape)
    w = np.ones(ref.shape) if weight is None else np.broadcast_to(np.asarray(weight, float), ref.shape)
    axes = tuple(range(1, ref.ndim))
    num = np.sum(w * m * np.abs(pred - ref) ** 2, axis=axes)
    den = np.sum(w * m * np.abs(ref) ** 2, axis=axes)
    e = np.sqrt(num / den)
    return dict(task=task, n=int(e.size), mean=float(np.mean(e)), median=float(np.median(e)), errors=e)
