"""Data folder validation (read only): strict JSON + HDF5 attributes + MANIFEST.

    python -m cylscat.benchmark.validate DATA_DIR            exit code 0: no error (default DATA_DIR: cylscat/data/v1.0)
    python -m cylscat.benchmark.validate DATA_DIR --node     also with an independent parser (node `JSON.parse`; if installed)

Checks:
  1. Every .json and .jsonl file in the folder is parsed strictly (`json.loads(..., parse_constant=error)`): NaN / Infinity is an error.
  2. In every .h5 file the attributes that carry JSON text are parsed strictly; NaN / Inf numeric attributes are counted (rule: no attribute
     is written for a quantity that does not apply; `benchmark/strictjson.py`).
  3. The `cases.jsonl` identifiers are unique and match the HDF5 groups one to one (rejected cases are not in HDF5).
  4. If `MANIFEST.sha256` exists: size and sha256 of every listed file.
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from cylscat.benchmark import strictjson


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for segment in iter(lambda: f.read(1 << 22), b""):
            h.update(segment)
    return h.hexdigest()


def validate(data, node=False, write=print):
    error = 0
    # 1. strict JSON
    files = sorted(glob.glob(os.path.join(data, "*.json")) + glob.glob(os.path.join(data, "*.jsonl")))
    record = 0
    for p in files:
        n, h, first = strictjson.file_check(p)
        record += n
        error += h
        if h:
            write(f"  ERROR strict JSON: {os.path.basename(p)}: {h} / {n} records ({first})")
    write(f"1. strict JSON: {len(files)} files, {record} records, faulty {sum(strictjson.file_check(p)[1] for p in files)}")
    if node and shutil.which("node"):
        code = ("const fs=require('fs');let bad=0,n=0;for(const p of process.argv.slice(1)){const t=fs.readFileSync(p,'utf8');"
               "const L=p.endsWith('.jsonl')?t.split('\\n').filter(s=>s.trim()):[t];for(const s of L){n++;try{JSON.parse(s)}catch(e){bad++}}}"
               "console.log(n+' '+bad)")
        r = subprocess.run(["node", "-e", code] + files, capture_output=True, text=True)
        n, bad = (int(x) for x in r.stdout.split())
        error += bad
        write(f"   independent parser (node JSON.parse): {n} records, faulty {bad}")
    # 2. HDF5 attributes
    h5ler = sorted(glob.glob(os.path.join(data, "*.h5")))
    T = dict(json_attr=0, json_error=0, numeric_attr=0, numeric_inf_nan=0)
    for p in h5ler:
        o = strictjson.h5_check(p)
        for k in T:
            T[k] += o[k]
        if o["json_error"] or o["numeric_inf_nan"]:
            write(f"  ERROR HDF5: {os.path.basename(p)}: JSON attribute errors {o['json_error']}, NaN/Inf numeric attributes {o['numeric_inf_nan']} ({o['first_error']})")
    error += T["json_error"] + T["numeric_inf_nan"]
    write(f"2. HDF5: {len(h5ler)} files, JSON text attributes {T['json_attr']} (faulty {T['json_error']}), numeric attributes {T['numeric_attr']} (NaN/Inf {T['numeric_inf_nan']})")
    # 3. identifiers
    pv = os.path.join(data, "cases.jsonl")
    if os.path.exists(pv):
        import h5py
        S = [json.loads(s) for s in open(pv, encoding="utf-8") if s.strip()]
        ids = [s["case_id"] for s in S]
        h5id = set()
        for p in h5ler:
            with h5py.File(p, "r") as f:
                h5id |= set(f.keys())
        expected = {s["case_id"] for s in S if s["tier"] != "rejected"}
        unique = len(set(ids)) == len(ids)
        match = (expected == h5id)
        error += (not unique) + (not match)
        write(f"3. identifiers: cases.jsonl {len(ids)} lines, unique {len(set(ids))}; HDF5 groups {len(h5id)}; match {'full' if match else 'NONE'}")
    # 4. MANIFEST
    pm = os.path.join(data, "MANIFEST.sha256")
    if os.path.exists(pm):
        n = broken = missing = 0
        for s in open(pm, encoding="utf-8"):
            if not s.strip():
                continue
            summary, name, size = s.split()
            p = os.path.join(data, name)
            n += 1
            if not os.path.exists(p):
                missing += 1
            elif os.path.getsize(p) != int(size) or sha256(p) != summary:
                broken += 1
                write(f"  ERROR MANIFEST: {name} does not match")
        error += broken
        write(f"4. MANIFEST: {n} files, mismatched {broken}, not present locally {missing}")
    write(f"VALIDATION: {'PASSED' if error == 0 else 'FAILED'} ({error} errors)")
    return error


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    sys.exit(1 if validate(a[0] if a else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "v1.0"), node="--node" in sys.argv) else 0)
