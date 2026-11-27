"""Unit test of the loader and metric of the machine-learning set (`cylscat.benchmark.mlset`).

    python tests/test_mlset.py [ML_DATA_FOLDER]        (default: DATA/ml_v1.0; a subset of the ML set is enough)

Part 1 needs no data: the sample counts of the full set follow from splits.json (Y-geo: B0 639 shapes x 3 ka x 2 polarizations x 6 angles,
B1 x 2 angles, B2 159 x 3 x 2 x 8, B3 200 x 3 x 2 x 8; with the two flagged shapes restored: 640 / 160 shapes as in the learned baseline
of the article), the held-out rules of B1 and the metric (zero prediction = 1, scaled prediction, mask, weights, T5 formula).
Part 2 runs on the data folder: every task and split that the folder covers is loaded and read; the angles of B0 and B1 of a case
partition its angles; the flagged shapes are left out unless include_excluded=True; the stored grid is zero outside its mask; the
reference scores 0. Exit code 0 when all checks pass.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "src")))
from cylscat.benchmark import mlset                    # noqa: E402

FAIL = []


def check(name, cond, info=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name} {info}")
    if not cond:
        FAIL.append(name)


def part1():
    print("part 1: splits.json and metric (no data)")
    S = mlset.read_splits()
    n0, n2, n3 = len(S["B0"]["shapes"]), len(S["B2"]["shapes"]), len(S["B3"]["shapes"])
    ex = S["excluded"]
    check("published split sizes B0 / B2 / B3", (n0, n2, n3) == (639, 159, 200), f"({n0}, {n2}, {n3})")
    check("excluded shapes removed from B0 and B2", ex["removed_from"] == {"B0": ["ml_smooth_0238"], "B2": ["ml_smooth_0293"]})
    nk = len(S["B0"]["ka"])
    counts = dict(B0=n0 * nk * 2 * 6, B1=n0 * nk * 2 * 2, B2=n2 * nk * 2 * 8, B3=n3 * nk * 2 * 8)
    article = dict(B0=(n0 + 1) * nk * 2 * 6, B1=(n0 + 1) * nk * 2 * 2, B2=(n2 + 1) * nk * 2 * 8)
    check("Y-geo sample counts with the flagged shapes restored = learned baseline of the article (23 040 / 7 680 / 7 680)",
          (article["B0"], article["B1"], article["B2"]) == (23040, 7680, 7680), str(article))
    print(f"       Y-geo sample counts of the published splits: {counts}")
    h = mlset.held("Y-geo", 8)
    check("B1 Y-geo holds the angles 6 and 7 of 8", list(np.nonzero(h)[0]) == [6, 7])
    check("B1 J holds 8 of 32 angles (index % 4 == 3)", int(mlset.held("J", 32).sum()) == 8 and bool(mlset.held("J", 32)[3]))
    rng = np.random.default_rng(1)
    ref = rng.standard_normal((5, 16, 16)) + 1j * rng.standard_normal((5, 16, 16))
    mask = rng.random((16, 16)) > 0.3
    ref = ref * mask
    r0 = mlset.metric("Y-geo", np.zeros_like(ref), ref, mask=mask)
    check("zero prediction scores exactly 1", np.allclose(r0["errors"], 1.0, rtol=0, atol=1e-15), f"(mean {r0['mean']})")
    rs = mlset.metric("Y-geo", 1.03 * ref, ref, mask=mask)
    check("prediction (1 + s) ref scores s", np.allclose(rs["errors"], 0.03, rtol=1e-12), f"(median {rs['median']:.15f})")
    junk = ref + 7.0 * (~mask)
    check("values outside the mask do not count", mlset.metric("Y-geo", junk, ref, mask=mask)["mean"] == 0.0)
    pred = ref + 0.1 * (rng.standard_normal(ref.shape) + 1j * rng.standard_normal(ref.shape))
    m4 = mask[None, None].astype(float)
    y, yh = np.stack([ref.real, ref.imag], 1), np.stack([pred.real, pred.imag], 1)
    t5 = np.sqrt((((yh - y) ** 2) * m4).sum(axis=(1, 2, 3))) / np.sqrt(((y ** 2) * m4).sum(axis=(1, 2, 3)))
    got = mlset.metric("Y-geo", pred, ref, mask=mask)["errors"]
    check("same value as the loss of the learned baseline (Re/Im channels)", np.allclose(got, t5, rtol=1e-13, atol=0), f"(largest difference {np.max(np.abs(got - t5)):.1e})")
    w = rng.random(16) + 0.5
    rj = rng.standard_normal((3, 16)) + 1j * rng.standard_normal((3, 16))
    pj = rj.copy(); pj[:, 0] += 1.0
    e_exp = np.sqrt(w[0] * 1.0 / np.sum(w[None] * np.abs(rj) ** 2, axis=1))
    check("J: quadrature weights", np.allclose(mlset.metric("J", pj, rj, weight=w)["errors"], e_exp, rtol=1e-13))
    for bad in (lambda: mlset.metric("Y-geo", ref, ref), lambda: mlset.metric("J", rj, rj), lambda: mlset.metric("U", ref[:2], ref)):
        try:
            bad(); check("bad call raises", False)
        except ValueError:
            check("bad call raises ValueError", True)


def part2(data):
    print(f"part 2: data folder {data}")
    S = mlset.read_splits()
    excluded = set(S["excluded"]["shapes"])
    n_read = 0
    for task in mlset.TASKS:
        splits = ("all", "B4") if task == "Y-phi0" else (mlset.SPLITS if task in ("U", "J") else ("B0", "B1", "B2", "B3"))
        for split in splits:
            Sm = mlset.load(data, task, split)
            if not Sm.cases:
                print(f"       {task} {split}: no case in this folder")
                continue
            ok_member = all(c["shape"] not in excluded for c in Sm.cases)
            if split in ("B0", "B1", "B2", "B3"):
                pool = S["B0" if split == "B1" else split]
                ok_member &= all(c["shape"] in pool["shapes"] and c["ka"] in pool["ka"] for c in Sm.cases)
            if split == "B4" and task != "Y-phi0":
                ok_member &= all(c["ka"] in S["B4"]["ml_ka"] for c in Sm.cases)
            check(f"{task} {split}: {len(Sm.cases)} cases, {len(Sm)} samples; membership", ok_member)
            for c, x in Sm:
                n = len(c["columns"])
                ok = x["target"].shape[0] == n and len(x["phi0"]) == n
                if task in ("Y-geo", "Y-phi0"):
                    ok &= x["target"].shape[1:] == (128, 128) and float(np.max(np.abs(x["target"][:, ~x["mask"]]), initial=0.0)) == 0.0
                r = mlset.metric(task, x["target"], x)
                ok &= r["mean"] == 0.0
                n_read += 1
            check(f"{task} {split}: arrays read, zero outside the mask, reference scores 0", ok)
    for task, n_all in (("U", None), ("J", 32), ("Y-geo", 8)):
        b0, b1 = mlset.load(data, task, "B0"), mlset.load(data, task, "B1")
        if b0.cases:
            c0 = {c["case_id"]: c for c in b0.cases}
            ok = all(sorted(c0[c["case_id"]]["columns"] + c["columns"]) == list(range(c["n_angles"])) for c in b1.cases)
            check(f"{task}: the angles of B0 and B1 partition the angles of a case", ok and len(b1.cases) == len(b0.cases))
    inc = mlset.load(data, "Y-geo", "B0", include_excluded=True)
    pub = mlset.load(data, "Y-geo", "B0")
    flagged = [c for c in inc.cases if c["shape"] in excluded]
    if flagged:
        check("include_excluded=True restores the flagged shapes", len(inc.cases) == len(pub.cases) + len(flagged),
              f"({len(pub.cases)} -> {len(inc.cases)} cases)")
    print(f"       cases read: {n_read}")


def main(data):
    part1()
    if os.path.isdir(data):
        part2(data)
    else:
        print(f"part 2 skipped: no folder {data}")
    print(f"test_mlset: {'ALL PASSED' if not FAIL else 'FAILED: ' + ', '.join(FAIL)}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.path.join("DATA", "ml_v1.0")))
