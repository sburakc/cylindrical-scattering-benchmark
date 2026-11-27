"""Production driver of the ML set: 1 000 shapes × ka ∈ {5, 10, 20, 40} × 2 polarizations = 8 000 cases; plus the Y-φ0 slice.
Does NOT touch the core driver (`core.py`); calls its helpers (memory measurement, single-line append, MANIFEST, code snapshot, Nystrom estimates).

EACH CASE RUNS ON ITS OWN (locally a subprocess; in the cloud one call per container). A case process writes ONLY its own two files, never a shared file:
    <output>/_case/<id>.h5      (unless rejected; first .tmp, then rename)
    <output>/_case/<id>.json    (summary line; written LAST: its presence means 'case files complete')
  python -m cylscat.production.ml --single NAME KA POL --output DIR [--nt 2] [--slice-name ml | y_phi0] [--id-wait ID] [--stamp-wait STAMP] [--site LABEL]
  python -m cylscat.production.ml --single-id ID --output DIR [...]          (ID → (name, ka, pol): from the frozen catalogue)
The input is only (name, ka, polarization) or the ID; the shape definition is in the frozen catalogue shipped with the code (`benchmark/ml_catalog_v1.json`).

SLICES
  ml      8 000 cases (`engine/ml/generator.case_list`)
  y_phi0  4 fixed core shapes (circle, square, L, U_1) × ka ∈ {10, 20, 40} × 2 = 24 cases; grid over n = 16 · ka random φ0
  pilot   a list given with `--cases FILE`; `--pilot-select FILE` writes such a list from the fixed seed

LOCAL RUN (`--run`): one subprocess per case, `nice -n 10`, at most `--workers` concurrent. `kern.memorystatus_level` is measured BEFORE each case; below `--level-threshold`
  (40) the driver waits. A case whose peak memory estimate is above `--peak-upper` (6 GB) does NOT run and is written to `live/skipped.json`. Live output `<data>/live/`
  (outside git); the code runs from the snapshot (sha256 tree stamp, as in the core driver). Only the driver writes the shared files (single line, under a lock).
BATCH (cloud container)  `--batch --cases FILE --start I --end J --output DIR [--nt 2] [--stamp-wait STAMP] [--site LABEL]`: the [I, J) slice of the list in order, each case
  a separate process; slice-specific record `batch_<I>_<J>.jsonl`. No macOS calls.
MERGE  `--finish`: `_case/<id>.h5` → `<data>/M_<subfamily>_ka<ka>.h5` (Y-φ0: `Yphi0_ka<ka>.h5`), clean copy of the records, catalogue + splits + margin table,
  MANIFEST.sha256. The result is checked with `benchmark/validate.py`. Case files computed on another machine (cloud) are brought into `live/_case` with `--collect DIR`.
PACKAGE  `--package TARGET [--cases FILE]`: folder for the cloud: code snapshot (`code/cylscat`, STAMP.json), case list, `pip_lock.txt`, usage note.
"""
import os, sys, json, time, subprocess, argparse, hashlib, threading, shutil, collections, platform


def _threads_env():
    """Writes the BLAS thread count of a case process to the environment variables BEFORE numpy is loaded. On Linux OpenBLAS reads `OPENBLAS_NUM_THREADS` only
    when the library loads; a value written later has no effect and the container opens as many threads as the cores it sees (overload with a CPU quota of 2)."""
    if "--single" in sys.argv or "--single-id" in sys.argv:
        try:
            nt = int(sys.argv[sys.argv.index("--nt") + 1]) if "--nt" in sys.argv else 2
        except (ValueError, IndexError):
            return
        for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[_v] = str(max(1, min(4, nt)))


_threads_env()

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
from cylscat.benchmark import strictjson                                         # noqa: E402
from cylscat.production import core as ck                               # noqa: E402  (helper functions only; importing `core.py` runs nothing)

KPI = 2 * 3.141592653589793
Y_PHI0_SHAPES = ("circle", "square", "L", "U_1")                      # circle, square, L, U cavity
Y_PHI0_KAS = (10.0, 20.0, 40.0)
PACKAGES = ("ngsolve", "netgen-mesher", "netgen-occt", "numpy", "scipy", "h5py", "mpmath", "ngsolve-openblas")
PILOT_SEED = 20261126


# ============================================================ case list and estimates
def _case(name, ka, pol, slice_="ml"):
    if slice_ == "y_phi0":
        return ck._case(name, ka, pol)                                  # core shape (frozen `catalog_v1.json`)
    from cylscat.engine.ml import generator
    return generator.case(name, ka, pol)


def peak_GB(N_fine, slice_="ml"):
    """Peak memory (GB) of an ML case process, UPPER estimate. Empirical fit (48 ML cases): peak ≈ 1.16 + 3.18e-8 · N_fine²
    (measured / fit 0.86–1.11; for smooth shapes measured ≤ 0.94 GB); margin 1.12. In the Y-φ0 slice + 0.6 GB for the grid arrays.
    The fit of the core driver (`core.nys_peak_GB`) was 10–20 % low at small N and 6–9 % high at large N for ML (same cases)."""
    return 1.12 * (1.16 + 3.18e-8 * float(N_fine) ** 2) + (0.6 if slice_ == "y_phi0" else 0.0)


def estimate(v, slice_="ml"):
    """Per-case estimates: N, 1.5N, M0, process peak memory (upper estimate, `peak_GB`) and Nystrom time (fit of the core driver)."""
    from cylscat.engine.bie.geometry import geo_build, node_rule
    from cylscat.engine.verification.indicators import M0_band
    g, ka = v["geometry"], v["ka"]
    N = int(node_rule(geo_build(g, ka / KPI, 16), KPI, 1.0)); Ni = int(node_rule(geo_build(g, ka / KPI, 16), KPI, 1.5))
    return dict(N=N, N_fine=Ni, M0=int(M0_band(ka)), peak=peak_GB(Ni, slice_), time_nys=ck.nys_time_s(N, ka, 2))


def case_list(a):
    """Cases of the selected slice: dict(name, ka, pol, case_id, slice, subfamily, N, N_fine, M0, peak, time_nys)."""
    from cylscat.engine.ml import generator
    raw = []
    if a.cases:
        for z in json.load(open(a.cases, encoding="utf-8")):
            raw.append((z["name"], float(z["ka"]), z["pol"], z.get("slice", "ml"), z.get("case_id")))
    else:
        for sl_name in a.slice:
            if sl_name == "ml":
                raw += [(name, ka, pol, "ml", None) for name, ka, pol in generator.case_list()]
            elif sl_name == "y_phi0":
                raw += [(name, ka, pol, "y_phi0", None) for ka in Y_PHI0_KAS for name in Y_PHI0_SHAPES for pol in ("TM", "TE")]
    if a.ka:
        raw = [x for x in raw if any(abs(x[1] - k) < 1e-9 for k in a.ka)]
    if a.pol:
        raw = [x for x in raw if x[2] in a.pol]
    if a.subfamily:
        fold = generator.catalog()
        raw = [x for x in raw if x[3] == "ml" and fold[x[0]]["subfamily"] in a.subfamily]
    if a.shapes:
        raw = [x for x in raw if x[0] in a.shapes]
    L = []
    for name, ka, pol, sl_name, sid in raw:
        v = _case(name, ka, pol, sl_name)
        if sid is not None and sid != v["case_id"]:
            raise SystemExit(f"STOP: {name} ka={ka:g} {pol}: ID in the list {sid} ≠ ID generated by the code {v['case_id']}")
        L.append(dict(name=name, ka=ka, pol=pol, case_id=v["case_id"], slice=sl_name, subfamily=v.get("subfamily", "core"), family=v["family"], **estimate(v, sl_name)))
    return L


# ============================================================ single case (subprocess / container)
def env_info():
    import importlib.metadata as md
    o = dict(python=platform.python_version(), system=f"{platform.system()} {platform.release()}", arch=platform.machine(), core=os.cpu_count())
    for p in PACKAGES:
        try:
            o[p] = md.version(p)
        except Exception:
            o[p] = None
    return o


def from_id(sid):
    """Case ID → (name, ka, pol, slice): the ML catalogue and the Y-φ0 slice are searched (8 024 IDs; ≈ 2 s)."""
    from cylscat.engine.ml import generator
    for name, ka, pol in generator.case_list():
        if generator.case(name, ka, pol)["case_id"] == sid:
            return name, ka, pol, "ml"
    for ka in Y_PHI0_KAS:
        for name in Y_PHI0_SHAPES:
            for pol in ("TM", "TE"):
                if ck._case(name, ka, pol)["case_id"] == sid:
                    return name, ka, pol, "y_phi0"
    raise SystemExit(f"STOP: ID {sid} is in neither the ML catalogue nor the Y-φ0 slice")


def single(a):
    """Runs one case; writes ONLY the `<output>/_case/<id>.h5` and `.json` files."""
    t_start = time.time()
    if a.single_id:
        name, ka, pol, slice_ = from_id(a.single_id)
        expected = a.single_id
    else:
        name, ka, pol, slice_ = a.single[0], float(a.single[1]), a.single[2], a.slice_name
        expected = a.id_wait
    nt = int(a.nt)
    nt_nys = max(1, min(4, nt))
    for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[_v] = str(nt_nys)
    stamp, _ = ck.tree_digest(os.path.join(ROOT, "cylscat"))
    if a.stamp_wait and a.stamp_wait != stamp:
        raise SystemExit(f"STOP: code stamp {stamp} ≠ expected {a.stamp_wait}")
    os.environ.setdefault("CYLSCAT_CODE_STAMP", stamp)
    import resource
    from cylscat.engine.ml import pipeline as MH, record as MK
    v = _case(name, ka, pol, slice_)
    if expected and v["case_id"] != expected:
        raise SystemExit(f"STOP: {name} ka={ka:g} {pol}: ID {v['case_id']} ≠ expected {expected}")
    yphi0 = (slice_ == "y_phi0")
    k = MH.ml_case_run(v, nthreads=nt, threads=nt_nys, memory_limit=float(a.fem_boundary), grid=(True if yphi0 else None))
    if yphi0:
        k["grid_phi0"] = MH.y_phi0_run(v, k, threads=nt_nys)
    vk = os.path.join(a.output, "_case")
    os.makedirs(vk, exist_ok=True)
    s = k["verification"]
    h5_bytes = None
    if s["tier"] != "rejected":
        temp = os.path.join(vk, v["case_id"] + ".h5.tmp")
        MK.write(temp, k, mode="w")
        h5_bytes = os.path.getsize(temp)
        os.replace(temp, os.path.join(vk, v["case_id"] + ".h5"))
    line = MK.summary_line(k)
    f = k.get("fem", {})
    ru = resource.getrusage(resource.RUSAGE_SELF)
    line.update(slice=slice_, fem_ran=bool(f.get("ran", False)), fem_reason=f.get("reason"), fem_memory_estimate_GB=f.get("memory_estimate_GB"), fem_ndof=f.get("ndof"),
                 fem_base=(dict(ind=f.get("ind"), nys=f.get("nys"), current_nys=f.get("current_nys")) if f.get("ran") else None),
                 exact_time_s=(k.get("exact") or {}).get("time_s"), code_stamp=os.environ.get("CYLSCAT_CODE_STAMP"), fem_limit_lower_GB=float(a.fem_boundary), nt=nt,
                 process_wall_s=time.time() - t_start, cpu_s=ru.ru_utime + ru.ru_stime, process_peak_GB=ru.ru_maxrss / (2 ** 30 if sys.platform == "darwin" else 2 ** 20),
                 h5_bytes=h5_bytes, env=env_info(), site=a.site)
    temp = os.path.join(vk, v["case_id"] + ".json.tmp")
    with open(temp, "w", encoding="utf-8") as fh:
        fh.write(strictjson.dumps(line))
    os.replace(temp, os.path.join(vk, v["case_id"] + ".json"))
    d = k["delta"]
    print(f"CASE {name} ka={ka:g} {pol} {v['case_id']} [{slice_}]: tier {s['tier']} bar {s['error_bar']} current {s['tier_current']} δ_s {max(d['self'].values()):.1e} "
          f"FEM {'ran' if line['fem_ran'] else 'DID NOT RUN'} grid {'present' if k.get('grid') is not None else 'none'} flags {len(s['flags'])} "
          f"{s['time_s']:.1f} s (process {line['process_wall_s']:.1f} s, CPU {line['cpu_s']:.1f} s) peak {line['process_peak_GB']:.2f} GB h5 {(h5_bytes or 0) / 1e6:.2f} MB", flush=True)


def batch(a):
    """Runs the [start, end) slice of the case list IN ORDER in one container / machine; each case is a separate process (`--single`) that writes only its own
    `_case/<id>.{h5,json}` files. The only record of this function is one slice-specific file (`batch_<start>_<end>.jsonl`); no file is shared with other slices.
    Resumes where it stopped: a case that has its `.json` is skipped. No macOS-specific call (runs in a Linux container)."""
    L = json.load(open(a.cases, encoding="utf-8"))
    start = int(a.start or 0); end = len(L) if a.end is None else int(a.end)
    stamp, _ = ck.tree_digest(os.path.join(ROOT, "cylscat"))
    if a.stamp_wait and a.stamp_wait != stamp:
        raise SystemExit(f"STOP: code stamp {stamp} ≠ expected {a.stamp_wait}")
    os.makedirs(os.path.join(a.output, "_case"), exist_ok=True)
    record = os.path.join(a.output, f"batch_{start}_{end}.jsonl")
    nt_nys = str(max(1, min(4, int(a.nt))))
    env = dict(os.environ, CYLSCAT_CODE_STAMP=stamp, OMP_NUM_THREADS=nt_nys, VECLIB_MAXIMUM_THREADS=nt_nys, OPENBLAS_NUM_THREADS=nt_nys)
    n_ok = n_error = n_skip = 0
    t_start = time.time()
    for i in range(start, min(end, len(L))):
        z = L[i]
        sid = z["case_id"]
        if os.path.exists(os.path.join(a.output, "_case", sid + ".json")):
            n_skip += 1
            continue
        command = [sys.executable, os.path.abspath(__file__), "--single", z["name"], repr(float(z["ka"])), z["pol"], "--output", a.output, "--nt", str(a.nt), "--slice-name", z.get("slice", "ml"),
                 "--id-wait", sid, "--stamp-wait", stamp, "--site", a.site]
        t0 = time.time()
        try:
            r = subprocess.run(command, capture_output=True, text=True, env=env, timeout=a.timestamp)
            rc, output, error, kind = r.returncode, r.stdout, r.stderr, None
        except subprocess.TimeoutExpired as e:
            rc, output, error, kind = -9, (e.stdout or ""), (e.stderr or ""), "TIMEOUT"
            output = output.decode() if isinstance(output, bytes) else output; error = error.decode() if isinstance(error, bytes) else error
        last_line = [s for s in (output or "").splitlines() if s.startswith("CASE ")]
        ok = (rc == 0 and bool(last_line) and os.path.exists(os.path.join(a.output, "_case", sid + ".json")))
        n_ok += ok; n_error += (not ok)
        ck.add(record, strictjson.dumps(dict(rank=i, name=z["name"], ka=z["ka"], pol=z["pol"], case_id=sid, slice=z.get("slice", "ml"), status=("OK" if ok else (kind or "ERROR")), rc=rc,
                                         wall_s=round(time.time() - t0, 2), stderr_last=(None if ok else (error or "")[-1500:]), code=stamp, site=a.site, timestamp=time.strftime("%F %T"))))
        print((last_line[-1] if ok else f"{kind or 'ERROR'} {z['name']} ka={z['ka']:g} {z['pol']} {sid} rc={rc}: {(error or '').strip().splitlines()[-1][:200] if (error or '').strip() else ''}")
              + f" [{i + 1 - start} / {min(end, len(L)) - start}; wall {time.time() - t0:.1f} s]", flush=True)
    print(f"BATCH {start}–{end}: ok {n_ok}, error {n_error}, skipped (already finished) {n_skip}, wall {time.time() - t_start:.1f} s, code {stamp}", flush=True)
    sys.exit(0 if n_error == 0 else 1)


# ============================================================ record, merge
_lock = threading.Lock()


def save(live, case_id):
    """Copies the summary line of the case process into the shared record (called only by the driver)."""
    line = strictjson.strict_load(open(os.path.join(live, "_case", case_id + ".json"), encoding="utf-8").read())
    if line["tier"] == "rejected":
        with _lock:
            path = os.path.join(live, "rejected.json")
            R = json.load(open(path)) if os.path.exists(path) else {}
            R[case_id] = dict(shape=line["shape"], ka=line["ka"], polarization=line["polarization"], slice=line.get("slice"), failed_gates=line["failed_gates"],
                             flags=line["flags"], error_bar=line["error_bar"], delta_self=line["delta"].get("self"), delta_eta=line["delta"].get("eta"))
            with open(path + ".tmp", "w") as fh:
                strictjson.dump(R, fh, indent=1)
            os.replace(path + ".tmp", path)
    ck.add(os.path.join(live, "cases.jsonl"), strictjson.dumps(line))
    return line


def recover(live):
    """Records the cases under `_case/` whose files are complete (json + h5) but not yet recorded (driver interrupted; cases collected from another machine)."""
    import h5py
    vk = os.path.join(live, "_case")
    if not os.path.isdir(vk):
        return 0
    bit = ck.finished(live)
    n = 0
    for name in sorted(os.listdir(vk)):
        if not name.endswith(".json") or name[:-5] in bit:
            continue
        sid = name[:-5]
        try:
            s = strictjson.strict_load(open(os.path.join(vk, name), encoding="utf-8").read())
            if s["tier"] != "rejected":
                with h5py.File(os.path.join(vk, sid + ".h5"), "r") as f:
                    assert sid in f
            save(live, sid); n += 1
        except Exception as e:
            ck.log(live, f"NOT RECOVERED {sid}: {e!r}")
    return n


def h5_name(line):
    if line.get("slice") == "y_phi0":
        return f"Yphi0_ka{line['ka']:g}.h5"
    return f"M_{line.get('subfamily', 'core')}_ka{line['ka']:g}.h5"


def merge(live, data, delete=True):
    """`_case/<id>.h5` → `<data>/<h5_name>` (single process, sequential; an existing ID is replaced by the new one). Verified case files are deleted. Returns: (moved, missing)."""
    import h5py
    vk = os.path.join(live, "_case")
    S = {}
    for s in ck.lines(os.path.join(live, "cases.jsonl")):
        S[s["case_id"]] = s
    group = {}
    for sid, s in S.items():
        if s["tier"] != "rejected":
            group.setdefault(h5_name(s), []).append(sid)
    moved = missing = 0
    for path, cids in sorted(group.items()):
        target = os.path.join(data, path)
        new = [k for k in cids if os.path.exists(os.path.join(vk, k + ".h5"))]
        if new:
            with h5py.File(target, "a") as f:
                for k in new:
                    if k in f:
                        del f[k]
                    with h5py.File(os.path.join(vk, k + ".h5"), "r") as g:
                        g.copy(g[k], f, name=k)
        present = set()
        if os.path.exists(target):
            with h5py.File(target, "r") as f:
                present = set(f.keys())
        for k in cids:
            if k in present:
                if k in new:
                    moved += 1
                    if delete:
                        for fr in (".h5", ".json"):
                            try:
                                os.remove(os.path.join(vk, k + fr))
                            except FileNotFoundError:
                                pass
            else:
                missing += 1
    return moved, missing


def summary(live):
    S = {}
    for s in ck.lines(os.path.join(live, "cases.jsonl")):
        S[s["case_id"]] = s
    V = list(S.values())
    count = lambda key, collection=V: dict(collections.Counter(str(s.get(key)) for s in collection))
    return dict(timestamp=time.strftime("%F %T"), case=len(V), tier=count("tier"), tier_current=count("tier_current"), tier_far=count("tier_far"), tier_near=count("tier_near"),
                subfamily={al: dict(case=len(k), tier=count("tier", k)) for al in sorted({str(s.get("subfamily")) for s in V}) for k in [[s for s in V if str(s.get("subfamily")) == al]]},
                rejected=sum(s["tier"] == "rejected" for s in V), flagged=sum(bool(s.get("flags")) for s in V), fem_ran_count=sum(bool(s.get("fem_ran")) for s in V),
                fem_tightened=sum(bool(s.get("fem_first")) for s in V), code_stamps=count("code_stamp"),
                case_times_total_s=round(sum(s.get("time_s") or 0 for s in V), 1), cpu_total_s=round(sum(s.get("cpu_s") or 0 for s in V), 1),
                process_peak_GB_max=max((s.get("process_peak_GB") or 0 for s in V), default=0), h5_total_MB=round(sum((s.get("h5_bytes") or 0) for s in V) / 1e6, 1))


def finish(data):
    """After the run: merges the case files in the version folder, adds the clean copy of the records, the catalogue, the splits and the margin table, writes MANIFEST."""
    live = os.path.join(data, "live")
    lockf = os.path.join(live, "run.lock")
    if os.path.exists(lockf):
        try:
            os.kill(int(open(lockf).read().split()[0]), 0)
            raise SystemExit("STOP: the driver is running; call `--finish` after the run has ended")
        except (ValueError, ProcessLookupError, IndexError):
            pass
    n_build = recover(live)
    n_moved, n_missing = merge(live, data)
    copied = []
    for name in ("cases.jsonl", "runs.jsonl", "errors.jsonl"):
        p = os.path.join(live, name)
        if os.path.exists(p):
            Z = ck.lines(p)
            if name == "cases.jsonl":
                end = {}
                for z in Z:
                    end[z["case_id"]] = z                              # LAST line per ID
                Z = list(end.values())
            with open(os.path.join(data, name + ".tmp"), "w", encoding="utf-8") as fh:
                for z in Z:
                    fh.write(strictjson.dumps(z) + "\n")
            os.replace(os.path.join(data, name + ".tmp"), os.path.join(data, name)); copied.append(name)
    for name in ("rejected.json", "skipped.json", "run.log"):
        if os.path.exists(os.path.join(live, name)):
            shutil.copy2(os.path.join(live, name), os.path.join(data, name)); copied.append(name)
    o = summary(live)
    with open(os.path.join(data, "summary.json"), "w") as fh:
        strictjson.dump(o, fh, indent=1)
    d = os.path.join(live, "code_snapshot", "STAMP.json")
    if os.path.exists(d):
        shutil.copy2(d, os.path.join(data, "code_stamp.json")); copied.append("code_stamp.json")
    for name in ("ml_catalog_v1.json", "splits.json", "ml_fem_margin_v1.json"):                # definition files shipped with the data
        shutil.copy2(os.path.join(ROOT, "cylscat", "benchmark", name), os.path.join(data, name)); copied.append(name)
    print(f"finish: recovered {n_build}; merge (moved {n_moved}, missing {n_missing}); copied: {', '.join(copied)}; cases {o['case']}, tiers {o['tier']}")
    ck.manifest(data)


def collect(data, source):
    """Copies the case files computed on another machine (`<source>/**/_case/<id>.{h5,json}`) into `<data>/live/_case` (json last). `--finish` records them."""
    target = os.path.join(data, "live", "_case")
    os.makedirs(target, exist_ok=True)
    n = 0
    for root, _ds, fs in os.walk(source):
        if os.path.basename(root) != "_case":
            continue
        for f in sorted(fs):
            if f.endswith(".json"):
                sid = f[:-5]
                if os.path.exists(os.path.join(root, sid + ".h5")):
                    shutil.copy2(os.path.join(root, sid + ".h5"), os.path.join(target, sid + ".h5"))
                shutil.copy2(os.path.join(root, f), os.path.join(target, f)); n += 1
    print(f"collect: {n} cases → {target}")


# ============================================================ local run
def run(a):
    data = os.path.abspath(a.data_path)
    live = os.path.join(data, "live")
    os.makedirs(os.path.join(live, "_case"), exist_ok=True)
    if not a.from_snapshot:                                                 # frozen code: restart from the snapshot (as in the core driver)
        stamp, target, description = ck.code_snapshot(live, refresh=a.code_refresh)
        os.environ["CYLSCAT_CODE_STAMP"] = stamp
        ck.log(live, f"CODE SNAPSHOT {stamp}: {description}; the driver restarts from the copy")
        sys.stdout.flush()
        argv = [x for x in sys.argv[1:]]
        if a.cases:
            argv[argv.index(a.cases)] = os.path.abspath(a.cases)
        os.execv(sys.executable, [sys.executable, os.path.join(target, "cylscat", "production", "ml.py")] + argv + ["--from-snapshot", "--data-path", data])
    stamp = os.environ.get("CYLSCAT_CODE_STAMP", "none")
    lockf = os.path.join(live, "run.lock")
    if os.path.exists(lockf):
        try:
            pid = int(open(lockf).read().split()[0])
            os.kill(pid, 0)
            print(f"STOP: another driver is running in this folder (pid {pid})"); sys.exit(2)
        except (ValueError, ProcessLookupError, IndexError):
            pass
    open(lockf, "w").write(f"{os.getpid()} {time.strftime('%F %T')}\n")
    t_start = time.time()
    status = dict(done=0, error=0, n_rejected=0, wait_s=0.0)
    try:
        for name in ("cases.jsonl", "runs.jsonl", "errors.jsonl"):
            ck.line_end_repair(os.path.join(live, name))
        n_build = recover(live)
        L = case_list(a)
        bit = ck.finished(live)
        heavy = [x for x in L if x["peak"] > a.peak_upper]
        if heavy:
            with open(os.path.join(live, "skipped.json"), "w") as fh:
                strictjson.dump([dict(x, reason=f"peak estimate {x['peak']:.2f} GB > {a.peak_upper:g} GB") for x in heavy], fh, indent=1)
        remaining = [x for x in L if x["peak"] <= a.peak_upper and (a.rerun or x["case_id"] not in bit)]
        b0 = ck.memory()
        ck.log(live, f"STARTED code {stamp}: selected {len(L)}, finished {sum(x['case_id'] in bit for x in L)}, not run because the peak estimate is > {a.peak_upper:g} GB {len(heavy)}, "
                         f"to run {len(remaining)}; recovered {n_build}; workers {a.workers}, threads {a.nt}, nice {a.nice}; level threshold {a.level_threshold}; "
                         f"free + inactive {b0[0]:.1f} GB, swap {b0[1]:.2f} GB, level {b0[2]}")
        rank = threading.Lock()

        def one(x):
            name, ka, pol, sid = x["name"], x["ka"], x["pol"], x["case_id"]
            label = f"{name} ka={ka:g} {pol}"
            with rank:                                                # level measurement and start are sequential: two workers must not start on the same measurement
                t0 = time.time(); last_write = 0.0
                while True:
                    b, t, dz, bp = ck.memory()
                    if dz < 0 or dz >= a.level_threshold:
                        break
                    if time.time() - last_write > 60.0:
                        ck.log(live, f"   WAITING ({label}): kern.memorystatus_level {dz} < {a.level_threshold} (free + inactive {b:.1f} GB)"); last_write = time.time()
                    time.sleep(10.0)
                status["wait_s"] += time.time() - t0
                command = (["nice", "-n", str(a.nice)] if a.nice else []) + [sys.executable, os.path.abspath(__file__), "--single", name, repr(ka), pol, "--output", live,
                                                                            "--nt", str(a.nt), "--slice-name", x["slice"], "--id-wait", sid, "--stamp-wait", stamp, "--site", a.site]
                t1 = time.time()
                pr = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
                time.sleep(1.0)                                       # so that the next worker's measurement sees this process starting
            try:
                output, error = pr.communicate(timeout=a.timestamp)
                timeout = False
            except subprocess.TimeoutExpired:
                import signal
                try:
                    os.killpg(pr.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                output, error = pr.communicate()
                timeout = True
            duration = time.time() - t1
            b2, t2, d2, _ = ck.memory()
            end = [s for s in (output or "").splitlines() if s.startswith("CASE ")]
            ok = (not timeout and pr.returncode == 0 and bool(end) and os.path.exists(os.path.join(live, "_case", sid + ".json")))
            line = None
            if ok:
                line = save(live, sid)
                status["done"] += 1; status["n_rejected"] += line["tier"] == "rejected"
                ck.log(live, f"{end[-1]} [{status['done']} / {len(remaining)}; wall {duration:.1f} s; level before {dz} after {d2}]" + (f" FLAGS {line['flags']}" if line["flags"] else ""))
            else:
                status["error"] += 1
                kind = "TIMEOUT" if timeout else "ERROR"
                queue = (error or "").strip().splitlines()[-1] if (error or "").strip() else ""
                ck.log(live, f"{kind} {label} {sid} rc={pr.returncode} {duration:.0f} s: {queue[:300]}")
                ck.add(os.path.join(live, "errors.jsonl"), strictjson.dumps(dict(kind=kind, shape=name, ka=ka, pol=pol, case_id=sid, slice=x["slice"], rc=pr.returncode, time_s=round(duration, 1),
                                                                               stderr_last=(error or "")[-2000:], timestamp=time.strftime("%F %T"))))
            ck.add(os.path.join(live, "runs.jsonl"), strictjson.dumps(dict(shape=name, ka=ka, pol=pol, case_id=sid, slice=x["slice"], subfamily=x["subfamily"], N=x["N"], N_fine=x["N_fine"],
                    peak_estimate_GB=round(x["peak"], 2), time_nys_estimate_s=round(x["time_nys"], 1), status=("OK" if ok else ("TIMEOUT" if timeout else "ERROR")), rc=pr.returncode,
                    wall_s=round(duration, 2), nt=a.nt, workers=a.workers, nice=a.nice, case_time_s=(line or {}).get("time_s"), cpu_s=(line or {}).get("cpu_s"),
                    process_peak_GB=(line or {}).get("process_peak_GB"), h5_bytes=(line or {}).get("h5_bytes"), json_bytes=(os.path.getsize(os.path.join(live, "_case", sid + ".json")) if ok else None),
                    tier=(line or {}).get("tier"), level_before=dz, level_after=d2, free_before=round(b, 1), free_after=round(b2, 1), swap_before=round(t, 2), swap_after=round(t2, 2),
                    code=stamp, site=a.site, timestamp=time.strftime("%F %T"))))

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max(1, int(a.workers))) as ex:
            list(ex.map(one, remaining))
    finally:
        o = summary(live)
        o["last_run"] = dict(code=stamp, workers=a.workers, nt=a.nt, nice=a.nice, wall_time_s=round(time.time() - t_start, 1), level_wait_s=round(status["wait_s"], 1),
                             this_in_run_finished=status["done"], rejected=status["n_rejected"], ERROR=status["error"])
        with open(os.path.join(live, "summary.json"), "w") as fh:
            strictjson.dump(o, fh, indent=1)
        ck.log(live, f"FINISHED: cases {o['case']}, tiers {o['tier']}, rejected {o['rejected']}, ERROR {status['error']}, wall {(time.time() - t_start) / 60:.1f} min, level wait {status['wait_s']:.0f} s, "
                         f"max process peak {o['process_peak_GB_max']:.2f} GB, HDF5 total {o['h5_total_MB']:.1f} MB")
        try:
            os.remove(lockf)
        except FileNotFoundError:
            pass


# ============================================================ dry list, pilot selection, package
def items(a):
    L = case_list(a)
    print(f"cases: {len(L)} (unique IDs {len({x['case_id'] for x in L})})")
    for al in sorted({x["subfamily"] for x in L}):
        for ka in sorted({x["ka"] for x in L}):
            K_ = [x for x in L if x["subfamily"] == al and x["ka"] == ka]
            if K_:
                print(f"  {al:9s} ka = {ka:>3g}: {len(K_):5d} cases; N {min(x['N'] for x in K_)}–{max(x['N'] for x in K_)} (mean {sum(x['N'] for x in K_) / len(K_):.0f}); "
                      f"peak estimate ≤ {max(x['peak'] for x in K_):.2f} GB; Nystrom time estimate total {sum(x['time_nys'] for x in K_) / 3600:.2f} h (nt 2)")
    print(f"peak estimate > {a.peak_upper:g} GB: {sum(x['peak'] > a.peak_upper for x in L)} cases")
    if a.table:
        strictjson.dump(L, open(a.table, "w"), indent=0)
        print("table:", a.table)
    return L


def pilot_select(a):
    """Pilot list (seeded): from each (subfamily, ka, polarization) cell 1 DIFFERENT shape for smooth and polygon, 2 for sharp and cavity = 8 + 8 + 16 + 16 = 48 cases;
    balanced subtypes (polygon: convex / concave; sharp: convex / concave; cavity: U / necked). Plus Y-φ0: 4 shapes × ka = 10 × 2 = 8 cases."""
    import numpy as np
    from cylscat.engine.ml import generator
    fold = generator.catalog()
    rng = np.random.default_rng(PILOT_SEED)
    out = []
    for al, n_obs in (("smooth", 1), ("polygon", 1), ("sharp", 2), ("cavity", 2)):
        names = [name for name in fold if fold[name]["subfamily"] == al]
        kinds = sorted({fold[name]["kind"] for name in names})
        pool = {t: list(rng.permutation([name for name in names if fold[name]["kind"] == t])) for t in kinds}
        j = 0
        for ka in generator.KAS:
            for pol in generator.POLS:
                for _ in range(n_obs):
                    t = kinds[j % len(kinds)]; j += 1
                    name = str(pool[t].pop())
                    v = generator.case(name, ka, pol)
                    out.append(dict(name=name, ka=ka, pol=pol, case_id=v["case_id"], slice="ml", subfamily=al, kind=fold[name]["kind"], **estimate(v)))
    for name in Y_PHI0_SHAPES:
        for pol in ("TM", "TE"):
            v = ck._case(name, 10.0, pol)
            out.append(dict(name=name, ka=10.0, pol=pol, case_id=v["case_id"], slice="y_phi0", subfamily="core", kind=v["geometry"]["kind"], **estimate(v, "y_phi0")))
    with open(a.pilot_select, "w", encoding="utf-8") as fh:
        strictjson.dump(out, fh, indent=1)
    print(f"pilot: {len(out)} cases ({sum(x['slice'] == 'ml' for x in out)} ML + {sum(x['slice'] == 'y_phi0' for x in out)} Y-φ0) → {a.pilot_select}; peak estimate ≤ {max(x['peak'] for x in out):.2f} GB")


def package(a):
    """Folder for the cloud: code snapshot + stamp + case list + pinned package versions + usage note."""
    target = os.path.abspath(a.package)
    os.makedirs(target, exist_ok=True)
    stamp, _root, description = ck.code_snapshot(target, refresh=True)           # <target>/code_snapshot/{cylscat, STAMP.json}
    code = os.path.join(target, "code")
    if os.path.isdir(code):
        shutil.rmtree(code)
    os.replace(os.path.join(target, "code_snapshot"), code)
    open(os.path.join(target, "EXPECTED_STAMP"), "w").write(stamp + "\n")
    L = case_list(a)
    with open(os.path.join(target, "cases.json"), "w", encoding="utf-8") as fh:
        strictjson.dump(L, fh, indent=0)
    try:
        import importlib.metadata as md
        lock = [f"{p}=={md.version(p)}" for p in PACKAGES if p != "ngsolve-openblas"]
    except Exception:
        lock = []
    open(os.path.join(target, "pip_lock.txt"), "w").write(
        "# same versions as the local .venv (Python " + platform.python_version() + "); on Linux ngsolve also pulls ngsolve-openblas.\n" + "\n".join(lock) + "\n")
    open(os.path.join(target, "USAGE.txt"), "w", encoding="utf-8").write(
        f"ML set case package (stamp {stamp}; {len(L)} cases)\n\n"
        "Each case runs on its own and writes only its own two files (<output>/_case/<id>.h5 and .json):\n"
        "  CYLSCAT_CODE_STAMP=$(cat EXPECTED_STAMP) python code/cylscat/production/ml.py --single NAME KA POL --slice-name SLICE --output OUTPUT --nt 2 \\\n"
        "      --id-wait ID --stamp-wait $(cat EXPECTED_STAMP) --site cloud\n"
        "NAME, KA, POL, SLICE, ID: the name, ka, pol, slice, case_id fields of a cases.json row. The case is complete when the exit code is 0 and the last line is 'CASE …'.\n"
        "Several cases in one container (in order, each a separate process; the [I, J) slice of cases.json):\n"
        "  python code/cylscat/production/ml.py --batch --cases cases.json --start I --end J --output OUTPUT --nt 2 --stamp-wait $(cat EXPECTED_STAMP) --site cloud\n"
        "Threads: --nt 2 → FEM 2, BLAS 2 (the environment variables are written before numpy is loaded). The peak memory estimate per case is in cases.json (peak, GB).\n"
        "Collect (locally): python -m cylscat.production.ml --collect INCOMING --data-path cylscat/data/<version>; then --finish --data-path … and benchmark/validate.py.\n")
    size = sum(os.path.getsize(os.path.join(k_, f)) for k_, _d, fs in os.walk(target) for f in fs)
    print(f"package: {target}; stamp {stamp} ({description}); {len(L)} cases; {sum(len(fs) for _k, _d, fs in os.walk(target))} files, {size / 1e6:.2f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", nargs=3)
    ap.add_argument("--single-id", dest="single_id", default=None)
    ap.add_argument("--output", default=None)
    ap.add_argument("--slice-name", dest="slice_name", default="ml", choices=["ml", "y_phi0"])
    ap.add_argument("--id-wait", dest="id_wait", default=None)
    ap.add_argument("--stamp-wait", dest="stamp_wait", default=None)
    ap.add_argument("--site", default="mac")
    ap.add_argument("--nt", type=int, default=2)
    ap.add_argument("--fem-boundary", dest="fem_boundary", type=float, default=12.0)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--data-path", dest="data_path", default=None)
    ap.add_argument("--slice", nargs="*", default=["ml"], choices=["ml", "y_phi0"])
    ap.add_argument("--cases", default=None)
    ap.add_argument("--ka", nargs="*", type=float, default=[])
    ap.add_argument("--pol", nargs="*", default=[], choices=["TM", "TE"])
    ap.add_argument("--subfamily", dest="subfamily", nargs="*", default=[], choices=["smooth", "polygon", "sharp", "cavity"])
    ap.add_argument("--shapes", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--nice", type=int, default=10)
    ap.add_argument("--peak-upper", dest="peak_upper", type=float, default=6.0)
    ap.add_argument("--level-threshold", dest="level_threshold", type=int, default=40)
    ap.add_argument("--timestamp", type=float, default=1800.0)
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--code-refresh", dest="code_refresh", action="store_true")
    ap.add_argument("--from-snapshot", action="store_true")
    ap.add_argument("--items", action="store_true")
    ap.add_argument("--table", default=None)
    ap.add_argument("--pilot-select", dest="pilot_select", default=None)
    ap.add_argument("--finish", action="store_true")
    ap.add_argument("--collect", default=None)
    ap.add_argument("--package", default=None)
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    a = ap.parse_args()
    if a.single or a.single_id:
        assert a.output, "--output required"
        single(a)
    elif a.batch:
        assert a.output and a.cases, "--output and --cases required"
        batch(a)
    elif a.pilot_select:
        pilot_select(a)
    elif a.package:
        package(a)
    elif a.collect:
        assert a.data_path, "--data-path required"
        collect(os.path.abspath(a.data_path), a.collect)
    elif a.finish:
        assert a.data_path, "--data-path required"
        finish(os.path.abspath(a.data_path))
    elif a.items:
        items(a)
    elif a.run:
        assert a.data_path, "--data-path required"
        run(a)
    else:
        ap.print_help()
