"""Production driver of the core set. Generalizes the v0.5 driver; written for long unattended runs.
Runs with the frozen settings: δ_F = max(δ_p, δ_PML, δ_g) (p − 1, weak PML, geometry); the FEM base setting uses a 1.5λ PML at ka ≥ 100;
Tier 2 bar max(2 · max(δ_s, δ_η), κ₁ε, 1e-11); corner mask; corner exponent flag; if a gate fails, nodes × 1.5 (at most twice); if Tier 1 fails, FEM is tightened once.

SLICES (`--slice`, run IN THE ORDER given on the command line; `grid` = ka10 small ka150_200 ka100):
  ka10       77 shapes × ka = 10 × 2 = 154 cases: scaled smoke test. If the (rejected + ERROR + TIMEOUT) ratio exceeds `--stop-ratio` (0.15; after at least 30 attempts): CLEAN STOP.
  small      77 shapes × ka ∈ {1, 2, 3, 5, 7, 15, 20, 30, 50, 70} × 2 = 1 540 cases
  ka150_200  77 shapes × ka ∈ {150, 200} × 2 = 308 cases (heavy: needs `--flag`)
  ka100      77 shapes × ka = 100 × 2 = 154 cases
  ka400      20 shapes (`shapes.KA400_SHAPES`) × 2 = 40 cases; no FEM attempt → Tier 2, circle Tier 0 (series with 30 target digits, 45 working digits)
  resonance  12 cavities × 3 quasi-resonance ka values (`benchmark/cavity_resonances.json`, `--resonance-region ka_peak | ka`; default `ka_peak`, the 6-decimal peaks of version 1.0) × 2 = 72 cases
Filters: --ka …, --shapes …, --pol TM TE, --category light medium heavy. `--rerun`: reruns the selected cases even if they are finished (the last record line wins).

CATEGORIES (by the PEAK MEMORY ESTIMATE of the case): light ≤ 6 GB (concurrent, `--workers`), medium ≤ 12 GB (sequential), heavy > 12 GB (sequential, only with `--flag`).
  Order in each slice: light → medium → heavy. While a heavy case runs, NO other case runs. Before the heavy phase the PEAK flag is written and the driver waits 4 min; the flag is removed when the phase ends.
  Peak estimate = max(Nystrom, FEM need). Nystrom: 0.75 + 3.95e-8 · N_fine² GB (empirical fit). FEM need = max(upper estimate, FEM_PEAK_RATIO × lower estimate).

FEM MEMORY RULE (tied to a MEASUREMENT instead of a fixed limit):
  at ka ≥ 100, measured IMMEDIATELY before each case with FEM:   (free + inactive − 2.5 GB) ≥ max(upper estimate, 1.40 × lower estimate)   → FEM runs.
  1.40 = largest measured (case process peak / lower estimate) (36 cases, lower ≥ 2.4 GB: 1.044 … 1.399; peak / upper ≤ 1.06).
  If the condition fails: when the shortfall is ≤ 2 GB, wait at most `--heavy-wait-dk` (5 min); if it still fails, that (shape, ka) runs WITHOUT FEM (Tier 2 candidate), the reason is written to the record
  (`fem_reason`) and the other polarization of the same pair also runs without FEM. No case is added or removed; only the tier changes.
  For ka < 100 and for light / medium cases, the pipeline's own dry run checks against `--fem-boundary` (12 GB, LOWER estimate) (frozen rule).

SAFETY
  · Frozen code: at the start of a run a snapshot of the `cylscat/{benchmark, engine, production}` code is taken under `live/code_snapshot/`; the driver restarts itself from there and
    case processes import from there. The version stamp is the sha256 tree digest of the copy (16 hex digits; not HEAD). An existing copy is REUSED
    (the same code for the whole run); if the working tree differs, a WARNING is logged. Refresh with `--code-refresh`.
  · Live outputs are OUTSIDE git: everything is written under `<version>/live/` (`.gitignore`). After the run, `--finish` merges, moves / copies the HDF5 files and records to the version
    folder and writes MANIFEST. (Reason: a git operation of another session once rewrote a tracked record file.)
  · Each case runs in a separate process, in its own process group. Timeout: max(900 s, 6 × time estimate) (heavy: at least 1 800 s); when exceeded, the process group is killed, TIMEOUT record.
  · Error: ERROR record (`errors.jsonl` + `errors.log`), the run continues. A failed / timed-out case is retried on the next call.
  · No concurrent writes: a case process writes ONLY its own files (`live/_case/<id>.h5`, `.json`). Only the driver writes the shared files: under a lock,
    open-append-close per record, a single `write`. The `<family>_ka<ka>.h5` files are merged by a single process at the END of the run.
  · Resume: IDs already in `live/cases.jsonl` are skipped. A corrupt (half-written) line is skipped and logged; if the file does not end with a newline,
    a newline is added first. IDs whose case files were written but not recorded are recovered at start-up.
    If the same ID runs again, its case file is overwritten; on merge the old data in the group is replaced by the new data (the LAST record line wins).
  · A second driver does not run in the same version folder (`live/run.lock`).
MEMORY PRESSURE AND STOPPING (thresholds from the measurement below):
  · A background sampler reads free + inactive, swap, `kern.memorystatus_level` (level: free memory percentage of the system) and
    `kern.memorystatus_vm_pressure_level` (pressure: 1 normal, 2 warning, 4 critical) every 2 s; all are written to `live/memory.csv`.
    Measurement (heaviest case that fits, polygon_r8 ka = 200: process peak 17.1 GB): level 86 → at least 84, pressure 1, swap did not grow. Thresholds accordingly: level threshold 50,
    critical 25 (normal operation ≥ 84; drops of 35 and 60 points cannot be explained by our permitted load).
  · Before each case: level ≥ `--level-threshold` AND pressure < 2 AND free + inactive ≥ required (light / medium: max(6 GB, peak + 1 GB); heavy: peak + 2.5 GB). Otherwise WAIT / COOL DOWN.
      light / medium: when `--wait-dk` (30 min) expires, that SLICE is released and the next slice starts (so that a long run does not end with "nothing ran").
      heavy, with FEM: the rule above (runs without FEM). heavy, Nystrom only (ka = 400): when `--heavy-wait-dk` expires, that CASE is skipped (SKIPPED record), the slice continues.
  · If during a case the level is < `--level-critical` or the pressure = 4 (critical) in 3 consecutive samples, the case is killed (MEMORY record); with FEM, the same case reruns once without FEM.
  · CLEAN STOP (flag removed, merge and summary done, exit code 3): if swap rises more than `--swap-cap` (6 GB) above its initial value; if 3 cases are killed
    because of the level; if free disk falls below `--disk-threshold` (20 GB); if the ka10 slice exceeds `--stop-ratio`. "Swap grew" alone is NOT a stop reason
    (it would stop needlessly when pages of other applications are pushed out).
  · Sum of the peak estimates of concurrent cases ≤ `--budget` (20 GB). Notifying other users of the machine is done by the calling session, NOT by this script.

Usage:
  python -m cylscat.production.core --items --slice grid ka400 resonance [--free 21]   dry plan: case count, expected tier, time, peak memory, disk, FEM memory rule table
  python -m cylscat.production.core --slice ka10 small --workers 3                       slices without the flag
  python -m cylscat.production.core --slice ka10 small ka150_200 ka100 --flag --workers 3
  python -m cylscat.production.core --finish | --merge | --manifest | --summary
Output: `cylscat/data/<version>/live/` (during the run): cases.jsonl, runs.jsonl, errors.jsonl, errors.log, rejected.json, run.log, memory.csv, summary.json,
  _case/, code_snapshot/, <family>_ka<ka>.h5. After `--finish`, `cylscat/data/<version>/`: the same records + HDF5 (outside git) + MANIFEST.sha256.
"""
import os, sys, json, time, subprocess, re, argparse, hashlib, threading, signal, shutil, math, collections

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
from cylscat.benchmark import strictjson                                         # strict JSON writer (NaN / Inf → null, allow_nan=False)
PEAK_FLAG = os.environ.get("CYLSCAT_PEAK_FLAG", os.path.join(os.path.expanduser("~"), ".cache", "cylscat", "PEAK_FLAG"))
KAS = (1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0, 70.0, 100.0, 150.0, 200.0)     # ka grid of the core set
GRID_SLICES = collections.OrderedDict(ka10=(10.0,), small=(1.0, 2.0, 3.0, 5.0, 7.0, 15.0, 20.0, 30.0, 50.0, 70.0), ka150_200=(150.0, 200.0), ka100=(100.0,))
SLICES = tuple(GRID_SLICES) + ("ka400", "resonance")
POLS = ("TM", "TE")
C2_LEVELS = (0.2, 0.3, 0.45)
FEM_PEAK_RATIO = 1.40          # process peak / FEM lower estimate, largest measured (36 cases, lower ≥ 2.4 GB: 1.044 … 1.399)
MEMORY_MARGIN = 2.5              # GB; margin subtracted from the measured free + inactive memory
MEASUREMENT_SETTLE_S = 40.0                                                    # max wait before a heavy FEM decision, so that the window is clear of the previous case
LIGHT_GB, HEAVY_GB = 6.0, 12.0
KPI = 2 * math.pi
CODE_SUBDIRS = ("benchmark", "engine", "production")


# ============================================================ machine
def memory_linux(meminfo_text):
    """The tuple of `memory()` from the text of /proc/meminfo: (MemAvailable GB, SwapTotal − SwapFree GB, 100 · MemAvailable / MemTotal, 1).
    MemAvailable plays the role of free + inactive on macOS; the pressure level is not available and is reported as 1 (normal)."""
    kb = {m.group(1): int(m.group(2)) for m in re.finditer(r"^(\w+):\s+(\d+)\s*kB", meminfo_text, re.M)}
    avail = kb.get("MemAvailable", kb.get("MemFree", 0) + kb.get("Cached", 0))
    total = kb.get("MemTotal", 0)
    swap = max(0, kb.get("SwapTotal", 0) - kb.get("SwapFree", 0))
    return (avail / 2 ** 20, swap / 2 ** 20, (int(100 * avail / total) if total else -1), 1)


def memory():
    """(free + inactive GB, used swap GB, kern.memorystatus_level [free memory percentage], kern.memorystatus_vm_pressure_level [1 normal, 2 warning, 4 critical]).
    macOS: vm_stat and sysctl (the setting of version 1.0). Linux: /proc/meminfo (`memory_linux`). Other systems: RuntimeError."""
    if sys.platform.startswith("linux") and os.path.exists("/proc/meminfo"):
        with open("/proc/meminfo") as fh:
            return memory_linux(fh.read())
    if sys.platform != "darwin":
        raise RuntimeError(f"memory(): the free memory is measured with vm_stat / sysctl (macOS) or /proc/meminfo (Linux); not available on {sys.platform!r}")
    o = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+) bytes", o).group(1))
    g = lambda name: int(re.search(name + r":\s+(\d+)", o).group(1)) * page / 2 ** 30
    sw = subprocess.run(["sysctl", "-n", "vm.swapusage", "kern.memorystatus_level", "kern.memorystatus_vm_pressure_level"], capture_output=True, text=True).stdout
    number = re.findall(r"^\s*(\d+)\s*$", sw, re.M)
    return (g("Pages free") + g("Pages inactive"), float(re.search(r"used = ([\d.]+)M", sw).group(1)) / 1024, (int(number[0]) if len(number) >= 1 else -1),
            (int(number[1]) if len(number) >= 2 else 1))


def add(path_, line):
    """One line to a file: open-append-close, O_APPEND, a single write call (no record is lost if the working tree is rewritten; lines do not mix under concurrent writes)."""
    data = (line.rstrip("\n") + "\n").encode("utf-8")
    with _write_lock:
        fd = os.open(path_, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, data)
        finally:
            os.close(fd)


_write_lock = threading.Lock()


class Monitor(threading.Thread):
    """Background memory sample every `interval` s (free + inactive, swap, level, OS pressure level); if `path_` is given, each sample is appended to a CSV."""

    def __init__(self, interval=2.0, path_=None):
        super().__init__(daemon=True)
        self.interval = interval
        self.path_ = path_
        self.history = collections.deque(maxlen=20000)
        self.lock = threading.Lock()
        self.min_free, self.max_swap, self.min_level = float("inf"), 0.0, 101
        self.stop = False
        if path_ and not os.path.exists(path_):
            add(path_, "timestamp,free_inactive_GB,swap_GB,level,pressure")
        self.samples()

    def samples(self):
        try:
            b, t, d, bp = memory()
        except Exception:
            return
        with self.lock:
            self.history.append((time.time(), b, t, d, bp))
            self.min_free = min(self.min_free, b); self.max_swap = max(self.max_swap, t)
            if d >= 0:
                self.min_level = min(self.min_level, d)
        if self.path_:
            try:
                add(self.path_, f"{time.strftime('%F %T')},{b:.2f},{t:.2f},{d},{bp}")
            except Exception:
                pass

    def run(self):
        while not self.stop:
            time.sleep(self.interval)
            self.samples()

    def window(self, s=20.0):
        with self.lock:
            t0 = time.time() - s
            return [x for x in self.history if x[0] >= t0 - self.interval]

    def between(self, t0, t1):
        """Summary of the interval [t0, t1]: (min free + inactive, max swap, min level)."""
        with self.lock:
            P = [x for x in self.history if t0 - self.interval <= x[0] <= t1 + self.interval]
        if not P:
            return None, None, None
        return min(p[1] for p in P), max(p[2] for p in P), min(p[3] for p in P)

    def end(self):
        with self.lock:
            return self.history[-1]


def disk_free_GB(path_):
    return shutil.disk_usage(path_).free / 2 ** 30


def data_dir(version):
    return os.path.join(ROOT, "cylscat", "data", version)


def log(live, text):
    s = f"{time.strftime('%F %T')} {text}"
    print(s, flush=True)
    try:
        add(os.path.join(live, "run.log"), s)
    except Exception:
        pass


# ============================================================ code snapshot
def tree_digest(series):
    """sha256 tree digest (16 hex digits) of the `cylscat` code tree (benchmark, engine, production; .py and .json; without __pycache__) and the list of (relative path, sha256)."""
    L = []
    for lower in CODE_SUBDIRS:
        for d, ds, fs in os.walk(os.path.join(series, lower)):
            ds[:] = sorted(x for x in ds if x != "__pycache__")
            for f in sorted(fs):
                if f.endswith((".py", ".json")):
                    p = os.path.join(d, f)
                    L.append((os.path.relpath(p, series), hashlib.sha256(open(p, "rb").read()).hexdigest()))
    p = os.path.join(series, "__init__.py")
    if os.path.exists(p):
        L.append(("__init__.py", hashlib.sha256(open(p, "rb").read()).hexdigest()))
    L.sort()
    return hashlib.sha256("\n".join(f"{h}  {r}" for r, h in L).encode("utf-8")).hexdigest()[:16], L


def code_snapshot(live, refresh=False):
    """Code snapshot: `live/code_snapshot/cylscat/…`. Reused if present and `refresh` is not set (its integrity is checked). Returns: (stamp, copy root, note)."""
    source = os.path.join(ROOT, "cylscat")
    target = os.path.join(live, "code_snapshot")
    dfile = os.path.join(target, "STAMP.json")
    now, L = tree_digest(source)
    if os.path.exists(dfile) and not refresh:
        D = json.load(open(dfile))
        present, _ = tree_digest(os.path.join(target, "cylscat"))
        if present != D["stamp"]:
            raise SystemExit(f"STOP: code snapshot is corrupt (stamp {D['stamp']}, tree {present}); refresh it with `--code-refresh`")
        return D["stamp"], target, ("existing copy; working tree IDENTICAL" if present == now else f"existing copy; WARNING: working tree DIFFERENT ({now}); the copy is used, refresh with --code-refresh")
    if os.path.isdir(target):
        shutil.rmtree(target)
    for r, _h in L:
        p = os.path.join(target, "cylscat", r)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        shutil.copy2(os.path.join(source, r), p)
    try:
        head = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--", "cylscat/benchmark", "cylscat/engine", "cylscat/production"], capture_output=True, text=True).stdout.strip())
    except Exception:
        head, dirty = "unknown", None
    with open(dfile, "w") as fh:
        strictjson.dump(dict(stamp=now, timestamp=time.strftime("%F %T"), path=len(L), git_head=head, working_tree_dirty=dirty, files=[[r, h] for r, h in L]), fh, indent=0)
    return now, target, f"new copy ({len(L)} files; git HEAD {head}{', uncommitted changes present' if dirty else ''})"


# ============================================================ case list and estimates
def _case(name, ka, pol):
    from cylscat.benchmark.shapes import shape
    from cylscat.benchmark.schema import make_case
    return make_case(shape(name), ka, pol)


def fem_estimate(v):
    """Dry run (mesh + degrees of freedom) in a separate process; base and tightened setting. Returns: dict(base=(ndof, lower GB, upper GB), tight=(…))."""
    code = ("import sys, json; sys.path.insert(0, %r); from cylscat.engine.fem.fem_general import fem_run, tight_setting; v = json.loads(sys.argv[1]); o = fem_run(v['geometry'], v['ka'], v['polarization'], [0.3], None, dry=True); print('DRY base', o['ndof'], *o['memory_estimate_GB']); o = fem_run(v['geometry'], v['ka'], v['polarization'], [0.3], None, setting=tight_setting(v['geometry'], v['ka']), dry=True); print('DRY tight', o['ndof'], *o['memory_estimate_GB'])" % ROOT)
    r = subprocess.run([sys.executable, "-c", code, json.dumps(v)], capture_output=True, text=True)
    out = {}
    for name in ("base", "tight"):
        m = re.search(r"DRY %s (\d+) ([\d.]+) ([\d.]+)" % name, r.stdout)
        out[name] = (int(m.group(1)), float(m.group(2)), float(m.group(3))) if m else (None, None, None)
    return out


def estimates(p, pair, workers=4):
    """Dry FEM estimate for (shape, ka) pairs, ka ≥ 100 (cache file `p`; missing ones by `workers` concurrent dry runs: one dry run ≈ 4 s, < 1 GB)."""
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(os.path.dirname(p), exist_ok=True)
    T = json.load(open(p)) if os.path.exists(p) else {}
    missing = sorted({(name, ka) for name, ka in pair if ka >= 100 and f"{name}|{ka:g}" not in T})
    lock = threading.Lock()

    def one(x):
        name, ka = x
        r = fem_estimate(_case(name, ka, "TM"))
        with lock:
            T[f"{name}|{ka:g}"] = r
            with open(p + ".tmp", "w") as fh:
                strictjson.dump(T, fh, indent=1)
            os.replace(p + ".tmp", p)
        print(f"   estimate {name} ka={ka:g}: base {r['base']}, tight {r['tight']}", flush=True)

    if missing:
        with ThreadPoolExecutor(max(1, workers)) as ex:
            list(ex.map(one, missing))
    return T


def nys_peak_GB(N_fine):
    """Nystrom case peak (GB): empirical fit, N_fine = node count of the 1.5N level (84 cases; N_fine 3 096 → 1.13, 6 192 → 2.3, 8 640 → 3.5, 9 846 → 4.6 GB;
    ka = 400 trial: 13 320 → 6.4 (estimate 7.8), 15 012 → 8.1 (estimate 9.7): conservative)."""
    return 0.75 + 3.95e-8 * N_fine ** 2


def nys_time_s(N, ka, nt=4):
    """Time (s) of the four Nystrom solves (N/1.5, N, 1.5N, second η): empirical fit 10.5 · (N / 5 760)^2.3 (4 threads) × (1 + (ka / 300)²)
    (far-field matrix M0 ∝ ka; ka = 400 trial: measured / old model 2.5–3.3). With fewer threads × (4 / nt)^0.6."""
    return 10.5 * (N / 5760.0) ** 2.3 * (1.0 + (ka / 300.0) ** 2) * (4.0 / max(1, min(4, nt))) ** 0.6 + 0.5


def fem_sd_small(sd100, ka):
    """FEM degrees-of-freedom estimate for ka < 100, scaled from the ka = 100 dry run (p 12 → 10, PML 1.5 → 1λ; air region with (a + 1.75)²). Coarse upper estimate."""
    return sd100 * (10.0 / 12.0) ** 2 * ((ka / KPI + 1.75) / (100.0 / KPI + 2.25)) ** 2


def fem_time_s(sd, run_entry=3):
    """FEM time (s): base + sub-setting runs; empirical fit ≈ 3.3 µs / dof / run (8 threads; square ka = 200: 4.41 M dof, case 61 s, 4 runs)."""
    return run_entry * (3.3e-6 * sd + 0.4)


def disk_MB(N, M0, pol, cavity, fem):
    """HDF5 size estimate per case (MB): F (M0² c16) + current (N × 32 c16; in TM also the solved density; with FEM the trace + 8-angle solution) + far_8 + near + attributes."""
    b = 16 * M0 * M0 + 16 * N * 32 * (2 if pol == "TM" else 1) + N * (32 + 8 * 6) + (2 * 16 * N * 8 if fem else 0) + 16 * 1440 * 8 + 16 * (720 + (64 if cavity else 0)) * 8 + 60e3
    return b / 1e6


def fem_need(lower, upper):
    """Right-hand side of the measurement-based rule (GB): max(upper estimate, FEM_PEAK_RATIO × lower estimate)."""
    return max(upper, FEM_PEAK_RATIO * lower)


def expand_slices(slice_):
    out = []
    for d in slice_:
        for x in (list(GRID_SLICES) if d == "grid" else [d]):
            if x not in out:
                out.append(x)
    return out


def case_list(a, est_path, free=None, estimate=True):
    """Cases of the selected slices (in slice order) with their estimates. If `free` (assumed free + inactive GB) is given, the measurement-based FEM rule is applied STATICALLY
    (for the dry plan: `fem_fits`, `expected`); in a run the decision is made by a measurement right before the case."""
    from cylscat.benchmark.shapes import SHAPES, KA400_SHAPES, CAVITIES, shape
    from cylscat.engine.bie.geometry import geo_build, node_rule
    from cylscat.engine.verification.indicators import M0_band
    names = list(SHAPES) if a.shapes == ["all"] else a.shapes
    raw = []
    for sl_name in expand_slices(a.slice):
        if sl_name in GRID_SLICES:
            raw += [(name, ka, sl_name) for ka in GRID_SLICES[sl_name] for name in names]
        elif sl_name == "ka400":
            raw += [(name, 400.0, sl_name) for name in KA400_SHAPES if name in names]
        elif sl_name == "resonance":
            R = json.load(open(os.path.join(ROOT, "cylscat", "benchmark", "cavity_resonances.json"), encoding="utf-8"))[a.resonance_region]
            raw += [(name, float(ka), sl_name) for name in CAVITIES if name in names for ka in R[name]]
    if a.ka:
        raw = [x for x in raw if any(abs(x[1] - k) < 1e-9 for k in a.ka)]
    T = estimates(est_path, [(name, ka) for name, ka, sl_name in raw if sl_name != "ka400"] + [(name, 100.0) for name, ka, sl_name in raw if sl_name != "ka400"], workers=4) if estimate else {}
    L = []
    for name, ka, sl_name in raw:
        g = shape(name)["geometry"]
        geo = geo_build(g, ka / KPI, 16)
        N = int(node_rule(geo, KPI, 1.0)); Ni = int(node_rule(geo_build(g, ka / KPI, 16), KPI, 1.5))
        M0 = int(M0_band(ka))
        family = SHAPES[name][0]
        est = T.get(f"{name}|{ka:g}")
        fem, reason, lower, upper, sd, need, with_measurement, fits = True, None, None, None, None, 0.0, False, True
        if sl_name == "ka400":
            fem, reason = False, "ka = 400 slice: Nystrom only (the FEM memory does not fit the production machine)"
        elif ka >= 100 and est and est["base"][1] is not None:
            sd, lower, upper = est["base"]
            need = fem_need(lower, upper)
            with_measurement = True                                             # decided by a measurement right before the case (rule above)
            if free is not None:
                fits = (free - MEMORY_MARGIN) >= need
        elif ka < 100:
            k100 = T.get(f"{name}|100")
            sd = fem_sd_small(k100["base"][0], ka) if (k100 and k100["base"][0]) else 5e5
            lower = 2.4e-6 * sd
            need = FEM_PEAK_RATIO * lower
        t_nys = nys_peak_GB(Ni)
        peak = max(t_nys, need if fem else 0.0)
        for pol in POLS:
            if a.pol and pol not in a.pol:
                continue
            v = _case(name, ka, pol)
            s_nys = nys_time_s(N, ka) + (4.0 + 0.3 * ka if g["kind"] == "circle" else 0.0)
            s_fem = fem_time_s(sd, run_entry=(4 if g["kind"] == "fourier" else 3)) if (fem and sd) else 0.0
            category = "light" if peak <= LIGHT_GB else ("medium" if peak <= HEAVY_GB else "heavy")
            L.append(dict(name=name, family=family, ka=ka, pol=pol, slice=sl_name, case_id=v["case_id"], N=N, N_fine=Ni, M0=M0, fem=fem, fem_reason=reason, fem_measured=with_measurement,
                          fem_fits=(fem and fits), est=est, fem_lower=lower, fem_upper=upper, fem_sd=sd, fem_need=need, peak_nys=t_nys, peak=peak,
                          duration=s_nys + s_fem, time_nys=s_nys, category=category, disk=disk_MB(N, M0, pol, family == "E", fem and fits),
                          expected=("tier0" if g["kind"] == "circle" else ("tier1" if (fem and fits) else "tier2"))))
    if a.category:
        L = [x for x in L if x["category"] in a.category]
    return L


# ============================================================ single case (subprocess)
def single(a):
    """Subprocess mode: runs one case; writes ONLY its own files: `live/_case/<id>.h5` (unless rejected) and `live/_case/<id>.json` (summary line)."""
    name, ka, pol = a.single[0], float(a.single[1]), a.single[2]
    nt = int(a.nt)
    nt_nys = max(1, min(4, nt))
    for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[_v] = str(nt_nys)
    from cylscat.benchmark import h5io
    from cylscat.engine.verification.pipeline import case_run
    live = os.path.join(a.data_path or data_dir(a.version), "live")
    v = _case(name, ka, pol)
    if os.environ.get("CYLSCAT_TRIAL_ERROR") == v["case_id"]:             # testing only: to exercise the ERROR path
        raise RuntimeError("trial error (CYLSCAT_TRIAL_ERROR)")
    info = json.loads(a.fem_info) if a.fem_info else None
    k = case_run(v, fem=(info is None), nthreads=nt, threads=nt_nys, memory_limit=float(a.fem_boundary), extra_levels=(C2_LEVELS if a.c2 else ()),
                 orders=((1, 2) if a.p2 else (1,)), fem_info=info)
    vk = os.path.join(live, "_case")
    os.makedirs(vk, exist_ok=True)
    s = k["verification"]
    if s["tier"] != "rejected":
        temp = os.path.join(vk, v["case_id"] + ".h5.tmp")
        h5io.write(temp, k, mode="w")
        os.replace(temp, os.path.join(vk, v["case_id"] + ".h5"))
    line = h5io.summary_line(k)
    f = k.get("fem", {})
    line.update(slice=a.slice_name, fem_ran=bool(f.get("ran", False)), fem_reason=f.get("reason"), fem_memory_estimate_GB=f.get("memory_estimate_GB"), fem_ndof=f.get("ndof"),
                 fem_base=(dict(ind=f.get("ind"), nys=f.get("nys"), current_nys=f.get("current_nys")) if f.get("ran") else None),
                 exact_time_s=(k.get("exact") or {}).get("time_s"), code_stamp=os.environ.get("CYLSCAT_CODE_STAMP"), fem_limit_lower_GB=float(a.fem_boundary))
    temp = os.path.join(vk, v["case_id"] + ".json.tmp")
    with open(temp, "w", encoding="utf-8") as fh:
        fh.write(strictjson.dumps(line))                                  # strict JSON: no NaN / Inf is written (benchmark/strictjson.py)
    os.replace(temp, os.path.join(vk, v["case_id"] + ".json"))       # .json is written LAST: its presence means 'case files complete'
    d = k["delta"]
    print(f"CASE {name} ka={ka:g} {pol} {v['case_id']}: tier {s['tier']} bar {s['error_bar']} current {s['tier_current']} δ_s {max(d['self'].values()):.1e} "
          f"FEM {'ran' if line['fem_ran'] else 'DID NOT RUN'} corner exponent {s.get('corner_exponent_status', '-')} flags {len(s['flags'])} {s['time_s']:.0f} s peak {s['peak_GB']:.2f} GB", flush=True)


# ============================================================ record, recovery, merge, summary
def lines(path_, report=None):
    """JSON lines. A corrupt line (half-written: if the process was killed) is SKIPPED and reported via `report`; reading does not crash."""
    if not os.path.exists(path_):
        return []
    out = []
    with open(path_, encoding="utf-8", errors="replace") as fh:
        for i, s in enumerate(fh, 1):
            if not s.strip():
                continue
            try:
                out.append(json.loads(s))
            except ValueError:
                if report:
                    report(f"WARNING: {os.path.basename(path_)} line {i} corrupt (skipped; {len(s)} characters)")
    return out


def line_end_repair(path_):
    """If the file does not end with a newline (half line), appends one so that the next record does not stick to the half line. Returns: whether it was repaired."""
    if not os.path.exists(path_) or os.path.getsize(path_) == 0:
        return False
    with open(path_, "rb") as fh:
        fh.seek(-1, os.SEEK_END)
        end = fh.read(1)
    if end != b"\n":
        add(path_, "")
        return True
    return False


def finished(live, report=None):
    return {s["case_id"] for s in lines(os.path.join(live, "cases.jsonl"), report) if "case_id" in s}


def save(live, case_id):
    """Copies the summary line written by the case process into the shared record (called only by the driver). Returns: the line dict."""
    path_ = os.path.join(live, "_case", case_id + ".json")
    line = strictjson.strict_load(open(path_, encoding="utf-8").read())
    if line["tier"] == "rejected":
        with _write_lock:
            path = os.path.join(live, "rejected.json")
            R = json.load(open(path)) if os.path.exists(path) else {}
            R[case_id] = dict(shape=line["shape"], ka=line["ka"], polarization=line["polarization"], slice=line.get("slice"), failed_gates=line["failed_gates"],
                             flags=line["flags"], error_bar=line["error_bar"], delta_self=line["delta"].get("self"), delta_eta=line["delta"].get("eta"))
            with open(path + ".tmp", "w") as fh:
                strictjson.dump(R, fh, indent=1)
            os.replace(path + ".tmp", path)
    add(os.path.join(live, "cases.jsonl"), strictjson.dumps(line))
    return line


def recover(live):
    """At start-up: IDs whose case files were written but which are not in `cases.jsonl` (driver interrupted before recording) are recorded."""
    vk = os.path.join(live, "_case")
    if not os.path.isdir(vk):
        return 0
    bit = finished(live)
    n = 0
    for name in sorted(os.listdir(vk)):
        if not name.endswith(".json"):
            continue
        sid = name[:-5]
        if sid in bit:
            continue
        try:
            s = strictjson.strict_load(open(os.path.join(vk, name), encoding="utf-8").read())
            if s["tier"] != "rejected":
                import h5py
                with h5py.File(os.path.join(vk, sid + ".h5"), "r") as f:
                    assert sid in f
            save(live, sid); n += 1
        except Exception as e:
            log(live, f"NOT RECOVERED {sid}: {e!r} (the case will run again)")
    return n


def h5_name(line):
    return f"{line['family']}_resonance.h5" if line.get("slice") == "resonance" else f"{line['family']}_ka{line['ka']:g}.h5"


def merge(live, delete=True):
    """Moves the `_case/<id>.h5` files into the `live/<family>_ka<ka>.h5` files (single process, sequential). An ID already in the target is replaced by the new one.
    Each target file is verified by closing and reopening it; verified case files are deleted. Returns: (moved, missing)."""
    import h5py
    vk = os.path.join(live, "_case")
    S = {}
    for s in lines(os.path.join(live, "cases.jsonl")):
        S[s["case_id"]] = s                                             # for a repeated ID the LAST line wins
    group = {}
    for sid, s in S.items():
        if s["tier"] != "rejected":
            group.setdefault(h5_name(s), []).append(sid)
    moved = missing = 0
    for path, cids in sorted(group.items()):
        target = os.path.join(live, path)
        new = [k for k in cids if os.path.exists(os.path.join(vk, k + ".h5"))]
        if new:
            with h5py.File(target, "a") as f:
                for k in new:
                    if k in f:
                        del f[k]
                    with h5py.File(os.path.join(vk, k + ".h5"), "r") as g:
                        g.copy(g[k], f, name=k)
        present = set()
        for site in (target, os.path.join(os.path.dirname(live), path)):       # live file or the file in the version folder (from an earlier `--finish`)
            if os.path.exists(site):
                with h5py.File(site, "r") as f:
                    present |= set(f.keys())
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
    for sid, s in S.items():                                           # summary files of rejected cases
        if s["tier"] == "rejected" and delete:
            try:
                os.remove(os.path.join(vk, sid + ".json"))
            except FileNotFoundError:
                pass
    return moved, missing


def manifest(data):
    sat = []
    for name in sorted(os.listdir(data)):
        p = os.path.join(data, name)
        if name in ("MANIFEST.sha256", "errors.log", "run.log", "memory.csv") or name.startswith("nohup") or not os.path.isfile(p):
            continue
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for segment in iter(lambda: f.read(1 << 22), b""):
                h.update(segment)
        sat.append(f"{h.hexdigest()}  {name}  {os.path.getsize(p)}")
    open(os.path.join(data, "MANIFEST.sha256"), "w").write("\n".join(sat) + "\n")
    print(f"MANIFEST.sha256: {len(sat)} files, total {sum(int(s.split()[-1]) for s in sat) / 1e6:.1f} MB")


def finish(data):
    """After the run (while the driver is NOT RUNNING): transfers the live outputs to the version folder. HDF5 files are moved (if the target exists, groups are added / replaced),
    record files are COPIED (`live/` is the run state and is not deleted), MANIFEST is written."""
    import h5py
    live = os.path.join(data, "live")
    lock = os.path.join(live, "run.lock")
    if os.path.exists(lock):
        try:
            os.kill(int(open(lock).read().split()[0]), 0)
            raise SystemExit("STOP: the driver is running; call `--finish` after the run has ended")
        except (ValueError, ProcessLookupError, IndexError):
            pass
    n_moved, n_missing = merge(live)
    n_h5 = 0
    for name in sorted(os.listdir(live)):
        if not name.endswith(".h5"):
            continue
        src_path, tgt = os.path.join(live, name), os.path.join(data, name)
        if not os.path.exists(tgt):
            os.replace(src_path, tgt)
        else:
            with h5py.File(tgt, "a") as f, h5py.File(src_path, "r") as g:
                for k in g.keys():
                    if k in f:
                        del f[k]
                    g.copy(g[k], f, name=k)
            with h5py.File(tgt, "r") as f, h5py.File(src_path, "r") as g:
                assert set(g.keys()) <= set(f.keys())
            os.remove(src_path)
        n_h5 += 1
    o = summary(live)
    copied = []
    for name in ("cases.jsonl", "runs.jsonl", "errors.jsonl"):       # CLEAN copy: corrupt (half) lines are dropped; in cases.jsonl the LAST line per ID
        if os.path.exists(os.path.join(live, name)):
            discarded = []
            Z = lines(os.path.join(live, name), discarded.append)
            if name == "cases.jsonl":
                end, old = {}, []
                for z in Z:
                    if z["case_id"] in end:                               # the replaced old record is kept in a separate file
                        e = dict(end[z["case_id"]]); e["replaced"] = dict(date=z.get("date"), code_stamp=z.get("code_stamp")); old.append(e)
                    end[z["case_id"]] = z
                repeated = len(Z) - len(end)
                Z = list(end.values())
                if old:
                    with open(os.path.join(data, "cases_replaced.jsonl.tmp"), "w", encoding="utf-8") as fh:
                        for e in old:
                            fh.write(strictjson.dumps(e) + "\n")
                    os.replace(os.path.join(data, "cases_replaced.jsonl.tmp"), os.path.join(data, "cases_replaced.jsonl"))
            else:
                repeated = 0
            with open(os.path.join(data, name + ".tmp"), "w", encoding="utf-8") as fh:
                for z in Z:
                    fh.write(strictjson.dumps(z) + "\n")
            os.replace(os.path.join(data, name + ".tmp"), os.path.join(data, name))
            copied.append(name + (f" (corrupt lines {len(discarded)}, repeated IDs {repeated} dropped)" if (discarded or repeated) else ""))
    for name in ("rejected.json", "summary.json", "run.log", "memory.csv"):
        if os.path.exists(os.path.join(live, name)):
            shutil.copy2(os.path.join(live, name), os.path.join(data, name)); copied.append(name)
    d = os.path.join(live, "code_snapshot", "STAMP.json")
    if os.path.exists(d):
        shutil.copy2(d, os.path.join(data, "code_stamp.json")); copied.append("code_stamp.json")
    print(f"finish: merge (moved {n_moved}, missing {n_missing}); HDF5 {n_h5} files to the version folder; copied records: {', '.join(copied)}; cases {o['case']}, tiers {o['tier']}")
    manifest(data)


def summary(live, extra=None, write=True):
    """Summary of the whole live folder (tier counts, rejected, ERROR, time, peak memory). Writes it to `summary.json` and returns it."""
    S = {}
    for s in lines(os.path.join(live, "cases.jsonl")):
        S[s["case_id"]] = s
    V = list(S.values())
    count = lambda key, collection=V: dict(collections.Counter(str(s.get(key)) for s in collection))
    H = lines(os.path.join(live, "errors.jsonl"))
    open_error = {h["case_id"]: h for h in H if h.get("case_id") not in S}
    Ko = lines(os.path.join(live, "runs.jsonl"))
    o = dict(timestamp=time.strftime("%F %T"), case=len(V), tier=count("tier"), tier_current=count("tier_current"), tier_current_full=count("tier_current_full"),
             slice={d: dict(case=len(k), tier=count("tier", k)) for d in sorted({str(s.get("slice")) for s in V}) for k in [[s for s in V if str(s.get("slice")) == d]]},
             rejected=sum(s["tier"] == "rejected" for s in V), flagged=sum(bool(s.get("flags")) for s in V),
             corner_exponent=count("corner_exponent_status"), corner_exponent_flagged=sum(s.get("corner_exponent_consistent") is False for s in V),
             fem_ran_count=sum(bool(s.get("fem_ran")) for s in V), fem_tightened=sum(bool(s.get("fem_first")) for s in V),
             fem_by_memory_dropped=sum(("measurement-based" in str(s.get("fem_reason"))) for s in V),
             node_enlarged=sum(len((s["solvers"]["nystrom"].get("growth_history") or [])) > 1 for s in V),
             code_stamps=count("code_stamp"),
             ERROR=sum(h.get("kind") == "ERROR" for h in open_error.values()), TIMEOUT=sum(h.get("kind") == "TIMEOUT" for h in open_error.values()),
             MEMORY=sum(h.get("kind") == "MEMORY" for h in open_error.values()),
             bad_ids=[dict(shape=h["shape"], ka=h["ka"], pol=h["pol"], kind=h["kind"]) for h in open_error.values()][:50],
             case_times_total_s=round(sum(s.get("time_s") or 0 for s in V), 1), case_peak_GB_max=max((s.get("peak_GB") or 0 for s in V), default=0),
             bar_max={k: max((s["error_bar"] for s in V if s["tier"] == k and s["error_bar"] is not None), default=None) for k in ("tier0", "tier1", "tier2")},
             run_record=len(Ko))
    if extra:
        o.update(extra)
    if write:
        with open(os.path.join(live, "summary.json"), "w") as fh:
            strictjson.dump(o, fh, indent=1)
    return o


# ============================================================ run
class CleanStop(Exception):
    pass


class ReleaseSlice(Exception):
    pass


def execute(command, boundary_s, trace, critical, output):
    """Runs the subprocess in its own process group; watches the timeout and the pressure level. Returns: (rc, kind, stdout, stderr); kind: None | 'TIMEOUT' | 'MEMORY'."""
    with open(output + ".out", "w") as fo, open(output + ".err", "w") as fe:
        pr = subprocess.Popen(command, stdout=fo, stderr=fe, start_new_session=True)
        t0 = time.time(); kind = None; lower_count = 0; last_t = None
        while pr.poll() is None:
            time.sleep(1.0)
            if time.time() - t0 > boundary_s:
                kind = "TIMEOUT"
            else:
                s = trace.end()
                if s[0] != last_t:
                    last_t = s[0]
                    lower_count = lower_count + 1 if ((0 <= s[3] < critical) or s[4] >= 4) else 0
                    if lower_count >= 3:
                        kind = "MEMORY"
            if kind:
                try:
                    os.killpg(pr.pid, signal.SIGTERM)
                    for _ in range(10):
                        if pr.poll() is not None:
                            break
                        time.sleep(1.0)
                    os.killpg(pr.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                break
        pr.wait()
    out = open(output + ".out", encoding="utf-8", errors="replace").read()
    err = open(output + ".err", encoding="utf-8", errors="replace").read()
    for fr in (".out", ".err"):
        try:
            os.remove(output + fr)
        except FileNotFoundError:
            pass
    return pr.returncode, kind, out, err


def run(a):
    data = os.path.abspath(a.data_path) if a.data_path else data_dir(a.version)
    live = os.path.join(data, "live")
    os.makedirs(os.path.join(live, "_case"), exist_ok=True)
    if not a.from_snapshot:                                                 # frozen code: restart from the snapshot
        stamp, target, description = code_snapshot(live, refresh=a.code_refresh)
        os.environ["CYLSCAT_CODE_STAMP"] = stamp
        log(live, f"CODE SNAPSHOT {stamp}: {description}; the driver restarts from the copy")
        sys.stdout.flush()
        os.execv(sys.executable, [sys.executable, os.path.join(target, "cylscat", "production", "core.py")] + sys.argv[1:] + ["--from-snapshot", "--data-path", data])
    stamp = os.environ.get("CYLSCAT_CODE_STAMP", "none")
    lock_path = os.path.join(live, "run.lock")
    if os.path.exists(lock_path):
        try:
            pid = int(open(lock_path).read().split()[0])
            os.kill(pid, 0)
            print(f"STOP: another driver is running in this version folder (pid {pid}; {lock_path})"); sys.exit(2)
        except (ValueError, ProcessLookupError, IndexError):
            pass
    open(lock_path, "w").write(f"{os.getpid()} {time.strftime('%F %T')}\n")
    t_start = time.time()
    trace = Monitor(interval=a.sample_s, path_=os.path.join(live, "memory.csv")); trace.start()
    swap0 = trace.end()[2]
    status = dict(flag=False, stop=None, error=0, timestamp=0, memory=0, n_rejected=0, done=0, skipped=0, nofem=0, wait_s=0.0, released=[], attempt={})
    n_ran = {}                                                         # ID → peak estimate (concurrent budget)
    budget = threading.Condition()
    dropped = {}                                                         # (shape, ka) → reason for running without FEM (the other polarization of the pair follows)
    report = lambda m: log(live, m)
    try:
        for name in ("cases.jsonl", "runs.jsonl", "errors.jsonl"):
            if line_end_repair(os.path.join(live, name)):
                log(live, f"WARNING: {name} did not end with a newline (half line); newline added")
        n_build = recover(live)
        est_path = os.path.join(live, "fem_estimate.json")
        if not os.path.exists(est_path) and os.path.exists(os.path.join(data, "fem_estimate.json")):
            shutil.copy2(os.path.join(data, "fem_estimate.json"), est_path)
        L = case_list(a, est_path)
        bit = finished(live, report)
        remaining = list(L) if a.rerun else [x for x in L if x["case_id"] not in bit]
        if a.rerun:
            log(live, f"RERUN: the {len(L)} selected cases run again, including the finished ones ({sum(x['case_id'] in bit for x in L)}) (the last record line wins)")
        heavy_present = [x for x in remaining if x["category"] == "heavy"]
        if heavy_present and not a.flag:
            log(live, f"SKIPPING: {len(heavy_present)} heavy cases (peak estimate > {HEAVY_GB:g} GB) do not run without --flag")
            remaining = [x for x in remaining if x["category"] != "heavy"]
        slices = expand_slices(a.slice)
        log(live, f"STARTED version {a.version} code {stamp} slices {slices} category {a.category or 'all'}: selected {len(L)}, finished {len(L) - len([x for x in L if x['case_id'] not in bit])}, "
                      f"to run {len(remaining)} (light {sum(x['category'] == 'light' for x in remaining)}, medium {sum(x['category'] == 'medium' for x in remaining)}, heavy {sum(x['category'] == 'heavy' for x in remaining)}); "
                      f"recovered {n_build}; workers {a.workers}, threads {a.core}, FEM rule: measurement-based (margin {MEMORY_MARGIN:g} GB, ratio {FEM_PEAK_RATIO:g}), light / medium FEM limit {a.fem_boundary:g} GB (lower); "
                      f"budget {a.budget:g} GB; level threshold {a.level_threshold}, critical {a.level_critical}, swap cap +{a.swap_cap:g} GB; "
                      f"free + inactive {trace.end()[1]:.1f} GB, swap {trace.end()[2]:.2f} GB, level {trace.end()[3]}, free disk {disk_free_GB(data):.0f} GB")

        def general_check():
            if status["stop"]:
                raise CleanStop(status["stop"])
            if disk_free_GB(data) < a.disk_threshold:
                raise CleanStop(f"free disk space {disk_free_GB(data):.1f} GB < {a.disk_threshold:g} GB")
            P = trace.window(20.0)
            if len(P) >= 3 and min(p[2] for p in P) > swap0 + a.swap_cap:
                raise CleanStop(f"swap {P[-1][2]:.2f} GB > initial {swap0:.2f} + cap {a.swap_cap:g} GB")

        def memory_wait(need, time_s, label):
            """Waits until free + inactive ≥ need AND level ≥ threshold over the last 20 s (at most time_s). Returns: (ok, min free + inactive, min level)."""
            t0 = time.time(); last_write = 0.0
            while True:
                general_check()
                P = trace.window(20.0)
                b = min(p[1] for p in P); dz = min(p[3] for p in P); bp = max(p[4] for p in P)
                if len(P) >= 3 and P[-1][0] - P[0][0] >= 9.0 and b >= need and (dz < 0 or dz >= a.level_threshold) and bp < 2:
                    status["wait_s"] += time.time() - t0
                    return True, b, dz
                if time.time() - t0 > time_s:
                    status["wait_s"] += time.time() - t0
                    return False, b, dz
                if time.time() - last_write > 120.0 and time.time() - t0 > 30.0:
                    log(live, f"   WAITING ({label}): required {need:.1f} GB and level ≥ {a.level_threshold}; free + inactive {b:.1f} GB, level {dz}, pressure {bp}, swap {P[-1][2]:.2f} GB; {(time.time() - t0) / 60:.1f} / {time_s / 60:g} min")
                    last_write = time.time()
                time.sleep(5.0)

        def save_run(x, **kw):
            add(os.path.join(live, "runs.jsonl"), strictjson.dumps(dict(dict(shape=x["name"], ka=x["ka"], pol=x["pol"], case_id=x["case_id"], slice=x["slice"], category=x["category"],
                 time_estimate_s=round(x["duration"], 1), peak_estimate_GB=round(x["peak"], 2), fem_need_GB=round(x["fem_need"], 2), flag=status["flag"], code=stamp,
                 timestamp=time.strftime("%F %T")), **kw)))

        def one(x, nt, nofem_re=None):
            if status["stop"]:
                return
            name, ka, pol, sid = x["name"], x["ka"], x["pol"], x["case_id"]
            label = f"{name} ka={ka:g} {pol}"
            heavy = x["category"] == "heavy"
            with budget:                                               # sum of concurrent peak estimates ≤ budget
                while n_ran and sum(n_ran.values()) + x["peak"] > a.budget and not status["stop"]:
                    budget.wait(5.0)
                n_ran[sid] = x["peak"]
            try:
                fem, reason, boundary_lower, measurement = x["fem"], x["fem_reason"], float(a.fem_boundary), None
                if fem and nofem_re:
                    fem, reason = False, nofem_re
                if fem and (name, ka) in dropped:
                    fem, reason = False, dropped[(name, ka)] + " (same decision as for the other polarization of the pair)"
                if fem and x["fem_measured"] and heavy:                 # measurement-based FEM rule
                    need = x["fem_need"]
                    # The first check waits up to MEASUREMENT_SETTLE_S, not 0 s. The window (minimum over the last 20 s) could still hold
                    # the dip of the previous FEM case: a U_05 ka=150 TE case ended at 14.48 GB free and the next decision, 3 s later, dropped FEM at 14.48 GB;
                    # since Nystrom-only cases take 2–3 s, the same dip carried over to successive decisions (132 cases, while free + inactive was 22.8 GB).
                    ok, b, dz = memory_wait(need + MEMORY_MARGIN, MEASUREMENT_SETTLE_S, label)
                    if not ok and (need + MEMORY_MARGIN - b) <= 2.0 or (not ok and b >= need + MEMORY_MARGIN):
                        ok, b, dz = memory_wait(need + MEMORY_MARGIN, a.heavy_wait_dk * 60.0, label)
                    measurement = dict(free_inactive_GB=round(b, 2), level=dz, need_GB=round(need, 2), margin_GB=MEMORY_MARGIN, lower_GB=x["fem_lower"], upper_GB=x["fem_upper"])
                    if ok:
                        boundary_lower = (b - MEMORY_MARGIN) / max(FEM_PEAK_RATIO, x["fem_upper"] / x["fem_lower"])
                    else:
                        fem = False
                        reason = (f"measurement-based memory rule: free + inactive {b:.1f} GB − {MEMORY_MARGIN:g} GB < required {need:.1f} GB "
                                 f"(upper estimate {x['fem_upper']:.1f}, {FEM_PEAK_RATIO:g} × lower {x['fem_lower']:.1f}); level {dz}")
                        dropped[(name, ka)] = reason
                        status["nofem"] += 1
                        log(live, f"   NO FEM {label}: {reason}")
                # admission condition
                peak = x["peak"] if fem else x["peak_nys"]
                if heavy and peak > HEAVY_GB:
                    if not (fem and measurement):                           # heavy, Nystrom only (ka = 400): may be skipped
                        ok, b, dz = memory_wait(peak + MEMORY_MARGIN, a.heavy_wait_dk * 60.0, label)
                        if not ok:
                            status["skipped"] += 1
                            log(live, f"SKIPPED {label} {sid}: required {peak + MEMORY_MARGIN:.1f} GB; free + inactive {b:.1f} GB, level {dz} (waited {a.heavy_wait_dk:g} min)")
                            save_run(x, status="SKIPPED", free_before=round(b, 1), level_before=dz)
                            return
                else:
                    ok, b, dz = memory_wait(max(6.0, peak + 1.0), a.wait_dk * 60.0, label)
                    if not ok:
                        raise ReleaseSlice(f"admission condition not met within {a.wait_dk:g} min ({label}: required {max(6.0, peak + 1.0):.1f} GB and level ≥ {a.level_threshold}; free + inactive {b:.1f} GB, level {dz})")
                b1, t1, d1, _bp = memory(); t0 = time.time()
                command = [sys.executable, os.path.abspath(__file__), "--single", name, repr(ka), pol, "--version", a.version, "--data-path", data, "--nt", str(nt),
                         "--fem-boundary", f"{boundary_lower:.3f}", "--slice-name", x["slice"]] + (["--c2"] if a.c2 else []) + (["--p2"] if a.p2 else [])
                if not fem:
                    command += ["--fem-info", json.dumps(dict(reason=reason, memory_estimate_GB=(list(x["est"]["base"][1:]) if x["est"] else None),
                                                             ndof=(x["est"]["base"][0] if x["est"] else None)))]
                time_k = x["duration"] if fem else x["time_nys"]
                boundary = max(1800.0 if heavy else 900.0, 6.0 * time_k) if a.time_min is None else a.time_min
                rc, kind, output, error = execute(command, boundary, trace, a.level_critical, os.path.join(live, "_case", sid))
                duration = time.time() - t0
                b2, t2, d2, _bp = memory()
                bmin, tmax, dmin = trace.between(t0, time.time())
                end = [s for s in (output or "").splitlines() if s.startswith("CASE ")]
                ok = (kind is None and rc == 0 and bool(end) and os.path.exists(os.path.join(live, "_case", sid + ".json")))
                line = None
                if ok:
                    line = save(live, sid)
                    status["done"] += 1
                    status["n_rejected"] += line["tier"] == "rejected"
                    log(live, f"{end[-1]} [{x['slice']} {x['category']}; {status['done']} / {len(remaining)}; free min {bmin:.1f} GB, level min {dmin}]" + (f" FLAGS {line['flags']}" if line["flags"] else ""))
                else:
                    kind = kind or "ERROR"
                    status[dict(ERROR="error", TIMEOUT="timestamp", MEMORY="memory")[kind]] += 1
                    queue = (error or "").strip().splitlines()[-1] if (error or "").strip() else ""
                    log(live, f"{kind} {label} {sid} rc={rc} {duration:.0f} s (limit {boundary:.0f} s; free min {bmin}, level min {dmin}): {queue[:300]}")
                    add(os.path.join(live, "errors.jsonl"), strictjson.dumps(dict(kind=kind, shape=name, ka=ka, pol=pol, case_id=sid, slice=x["slice"], rc=rc, time_s=round(duration, 1),
                                                                                time_limit_s=round(boundary), fem=fem, stderr_last=(error or "")[-1500:], timestamp=time.strftime("%F %T"))))
                    add(os.path.join(live, "errors.log"), f"=== {kind} {label} {sid} {time.strftime('%F %T')}\n{(error or '')[-4000:]}")
                save_run(x, status=("OK" if ok else kind), rc=rc, time_s=round(duration, 1), nt=nt, fem=fem, fem_reason=reason, fem_measurement=measurement, fem_limit_lower_GB=round(boundary_lower, 2),
                            case_peak_GB=(line or {}).get("peak_GB"), tier=(line or {}).get("tier"), free_before=round(b1, 1), free_after=round(b2, 1), free_min=bmin,
                            swap_before=round(t1, 2), swap_after=round(t2, 2), swap_max=tmax, level_before=d1, level_after=d2, level_min=dmin)
                dn = status["attempt"].setdefault(x["slice"], [0, 0])
                dn[0] += 1; dn[1] += (not ok) or (line["tier"] == "rejected")
                if x["slice"] == "ka10" and dn[0] >= 30 and dn[1] / dn[0] > a.stop_ratio:
                    status["stop"] = f"ka10 (scaled smoke test) threshold: {dn[1]} / {dn[0]} cases rejected / ERROR / TIMEOUT (> {a.stop_ratio:g})"
                if kind == "MEMORY":
                    if status["memory"] >= 3:
                        status["stop"] = "3 cases were killed because of the memory pressure level"
                    elif fem:
                        log(live, f"   {label}: pressure level fell below critical; the case reruns without FEM")
                        nd = f"memory pressure: a run with FEM was killed at level < {a.level_critical} (free + inactive at least {bmin} GB, level at least {dmin})"
                        dropped[(name, ka)] = nd
                        with budget:
                            n_ran.pop(sid, None)
                        time.sleep(30.0)
                        one(x, nt, nofem_re=nd)
            except CleanStop as e:
                status["stop"] = status["stop"] or str(e)
            finally:
                with budget:
                    n_ran.pop(sid, None)
                    budget.notify_all()

        from concurrent.futures import ThreadPoolExecutor
        workers = max(1, int(a.workers))
        for sl_name in slices:
            if status["stop"]:
                break
            K_ = [x for x in remaining if x["slice"] == sl_name]
            if not K_:
                continue
            light = [x for x in K_ if x["category"] == "light"]
            medium = [x for x in K_ if x["category"] == "medium"]
            heavy = sorted([x for x in K_ if x["category"] == "heavy"], key=lambda x: (x["peak"], x["name"], x["ka"]))       # increasing memory order; heaviest last
            log(live, f"SLICE {sl_name}: {len(K_)} cases (light {len(light)}, medium {len(medium)}, heavy {len(heavy)})")
            release = {}

            def safe(x, nt):
                if release or status["stop"]:
                    return
                try:
                    one(x, nt)
                except ReleaseSlice as e:
                    release["reason"] = str(e)
                except CleanStop as e:
                    status["stop"] = status["stop"] or str(e)
                except Exception as e:                                # a driver error drops the case, not the run
                    status["error"] += 1
                    log(live, f"DRIVER ERROR {x['name']} ka={x['ka']:g} {x['pol']}: {e!r}")
                    add(os.path.join(live, "errors.jsonl"), strictjson.dumps(dict(kind="ERROR", shape=x["name"], ka=x["ka"], pol=x["pol"], case_id=x["case_id"], slice=x["slice"], rc=None,
                                                                                stderr_last=f"driver: {e!r}", timestamp=time.strftime("%F %T"))))

            if light:
                nt = max(2, a.core // workers)
                if workers > 1:
                    with ThreadPoolExecutor(workers) as ex:
                        list(ex.map(lambda x: safe(x, nt), light))
                else:
                    for x in light:
                        safe(x, a.core)
            for x in medium:
                safe(x, a.core)
            if heavy and not release and not status["stop"]:
                try:
                    os.makedirs(os.path.dirname(PEAK_FLAG), exist_ok=True)
                    open(PEAK_FLAG, "w").write(f"{time.strftime('%F %T')} cylscat production, heavy phase ({sl_name}: {len(heavy)} cases, single run ≤ {max(y['peak'] for y in heavy):.0f} GB estimate, {a.core} threads)\n")
                    status["flag"] = True
                    log(live, f"PEAK flag written ({sl_name}); waiting {a.flag_wait_s:g} s")
                    time.sleep(a.flag_wait_s)
                    for x in heavy:
                        safe(x, a.core)
                finally:
                    if os.path.exists(PEAK_FLAG):
                        os.remove(PEAK_FLAG)
                        log(live, "PEAK flag removed")
                    status["flag"] = False
            if release:
                status["released"].append(sl_name)
                log(live, f"SLICE RELEASED {sl_name}: {release['reason']}; moving to the next slice")
        if status["stop"]:
            log(live, f"CLEAN STOP: {status['stop']}")
    finally:
        if os.path.exists(PEAK_FLAG) and status["flag"]:
            os.remove(PEAK_FLAG)
            log(live, "PEAK flag removed (on exit)")
        trace.stop = True
        try:
            n_moved, n_missing = merge(live)
            log(live, f"MERGE: {n_moved} cases moved, missing {n_missing}")
        except Exception as e:
            log(live, f"MERGE ERROR: {e!r} (the case files remain under `live/_case/`; repeat with `--merge`)")
        o = summary(live, extra=dict(last_run=dict(slice=expand_slices(a.slice), category=a.category, workers=a.workers, core=a.core, fem_boundary=a.fem_boundary, code=stamp,
                                               initial=time.strftime("%F %T", time.localtime(t_start)), wall_time_s=round(time.time() - t_start),
                                               accept_wait_s=round(status["wait_s"]), this_in_run_finished=status["done"], rejected=status["n_rejected"], ERROR=status["error"], TIMEOUT=status["timestamp"],
                                               MEMORY=status["memory"], skipped=status["skipped"], by_memory_nofem_pair=status["nofem"], released_slices=status["released"],
                                               clean_stop=status["stop"], free_min_GB=round(trace.min_free, 1), swap_start_GB=round(swap0, 2), swap_max_GB=round(trace.max_swap, 2),
                                               level_min=trace.min_level)))
        log(live, f"FINISHED: cases {o['case']}, tiers {o['tier']}, rejected {o['rejected']}, ERROR {o['ERROR']}, TIMEOUT {o['TIMEOUT']}, MEMORY {o['MEMORY']}, flagged {o['flagged']}, skipped {status['skipped']}, "
                      f"pairs without FEM (memory) {status['nofem']}, released slices {status['released']}, wall time {(time.time() - t_start) / 3600:.2f} h, max case peak {o['case_peak_GB_max']:.1f} GB, "
                      f"min free + inactive {trace.min_free:.1f} GB, min level {trace.min_level}, swap {swap0:.2f} → max {trace.max_swap:.2f} GB" + (f"; CLEAN STOP: {status['stop']}" if status["stop"] else ""))
        try:
            os.remove(lock_path)
        except FileNotFoundError:
            pass
    sys.exit(3 if (status["stop"] or status["released"]) else 0)


# ============================================================ dry plan
def items(a):
    data = os.path.abspath(a.data_path) if a.data_path else data_dir(a.version)
    os.makedirs(data, exist_ok=True)
    live = os.path.join(data, "live")
    b_meas, t_meas, d_meas, _bp = memory()
    free = a.free if a.free is not None else b_meas
    L = case_list(a, os.path.join(data, "fem_estimate.json"), free=free)
    bit = finished(live)
    workers = max(1, int(a.workers))
    nt_h = max(2, a.core // workers)
    slices = expand_slices(a.slice)
    print(f"version {a.version}; slices (run order) {slices}; workers {workers}; threads {a.core}")
    print(f"measured: free + inactive {b_meas:.1f} GB, swap {t_meas:.2f} GB, level {d_meas}; ASSUMED free + inactive for the FEM rule {free:.1f} GB → usable {free - MEMORY_MARGIN:.1f} GB "
          f"(in a run it is measured right before each heavy case)")
    print(f"cases: {len(L)} (unique IDs {len({x['case_id'] for x in L})}); finished {sum(x['case_id'] in bit for x in L)}")
    print(f"expected tier (total): {dict(collections.Counter(x['expected'] for x in L))}   [tier1 expected = FEM will run; if Tier 1 fails it can become tier2 or rejected]")
    total = 0.0
    for sl_name in slices:
        K_ = [x for x in L if x["slice"] == sl_name]
        if not K_:
            continue
        sat = []
        wall_dl = 0.0
        for sn in ("light", "medium", "heavy"):
            S_ = [x for x in K_ if x["category"] == sn]
            if not S_:
                continue
            duration = lambda x: (x["duration"] if x["fem_fits"] or not x["fem"] and False else (x["duration"] if x["fem_fits"] else x["time_nys"]))
            series = sum(duration(x) * ((4.0 / min(4, nt_h)) ** 0.6 if (sn == "light" and workers > 1) else 1.0) for x in S_)
            wall = series / (min(workers, 3.0) if sn == "light" else 1.0) + (a.flag_wait_s if sn == "heavy" else 0.0)
            wall_dl += wall
            sat.append(f"{sn} {len(S_)} (peak ≤ {max(x['peak'] if x['fem_fits'] else x['peak_nys'] for x in S_):.1f} GB, {wall / 60:.0f} min)")
        total += wall_dl
        print(f"  slice {sl_name:10s}: {len(K_):5d} cases; expected {dict(collections.Counter(x['expected'] for x in K_))}; " + "; ".join(sat) +
              f"; wall ≈ {wall_dl / 3600:.2f} h; disk {sum(x['disk'] for x in K_) / 1e3:.1f} GB")
    print(f"total wall time ≈ {total / 3600:.1f} h (flag waits included; admission waits excluded); disk ≈ {sum(x['disk'] for x in L) / 1e3:.1f} GB; free disk {disk_free_GB(data):.0f} GB")
    # measurement-based FEM rule, ka ≥ 100
    C = {}
    for x in L:
        if x["fem_measured"]:
            C[(x["name"], x["ka"])] = x
    for ka in sorted({k for _, k in C}):
        R = sorted([x for (name, k), x in C.items() if k == ka], key=lambda x: x["fem_need"])
        sig = [x for x in R if x["fem_fits"]]
        print(f"ka = {ka:g}: {len(R)} shapes; FEM runs (Tier 1 candidate) {len(sig)}, without FEM (Tier 2) {len(R) - len(sig)}   [required = max(upper, {FEM_PEAK_RATIO:g} × lower) ≤ {free - MEMORY_MARGIN:.1f} GB]")
        print("   sensitivity (free + inactive GB → shapes with FEM): " + ", ".join(f"{b:g} → {sum((b - MEMORY_MARGIN) >= x['fem_need'] for x in R)}" for b in (18, 19, 20, 21, 22, 24, 26, 28, 30, 33)))
        stay = [x for x in R if not x["fem_fits"]]
        if stay:
            print("   left without FEM (shape: lower–upper GB): " + ", ".join(f"{x['name']} {x['fem_lower']:.1f}–{x['fem_upper']:.1f}" for x in stay))
        if sig:
            print(f"   heaviest that fits: {sig[-1]['name']} ({sig[-1]['fem_lower']:.1f}–{sig[-1]['fem_upper']:.1f} GB)")
    ag = sorted({(x["name"], x["ka"], x["slice"], round(x["peak_nys"], 1)) for x in L if x["category"] == "heavy" and not x["fem"]}, key=lambda t: (t[1], t[0]))
    if ag:
        print(f"heavy, Nystrom only (shape, ka): {len(ag)}: " + ", ".join(f"{t[0]}@{t[1]:g} {t[3]} GB" for t in ag))
    if a.table:
        strictjson.dump(L, open(a.table, "w"), indent=0)
        print("table:", a.table)
    return L


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", nargs=3)
    ap.add_argument("--version", default="v1.0")
    ap.add_argument("--data-path", dest="data_path", default=None)
    ap.add_argument("--slice", nargs="*", default=["grid"], choices=["grid"] + list(SLICES))
    ap.add_argument("--category", nargs="*", default=[], choices=["light", "medium", "heavy"])
    ap.add_argument("--ka", nargs="*", type=float, default=[])
    ap.add_argument("--pol", nargs="*", default=[], choices=list(POLS))
    ap.add_argument("--shapes", nargs="*", default=["all"])
    ap.add_argument("--flag", action="store_true")
    ap.add_argument("--items", action="store_true")
    ap.add_argument("--free", type=float, default=None)
    ap.add_argument("--table", default=None)
    ap.add_argument("--manifest", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--finish", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--c2", action="store_true")
    ap.add_argument("--p2", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--core", type=int, default=8)
    ap.add_argument("--fem-boundary", dest="fem_boundary", type=float, default=12.0)
    ap.add_argument("--budget", type=float, default=20.0)
    ap.add_argument("--disk-threshold", dest="disk_threshold", type=float, default=20.0)
    ap.add_argument("--wait-dk", dest="wait_dk", type=float, default=30.0)
    ap.add_argument("--heavy-wait-dk", dest="heavy_wait_dk", type=float, default=5.0)
    ap.add_argument("--flag-wait-s", dest="flag_wait_s", type=float, default=240.0)
    ap.add_argument("--level-threshold", dest="level_threshold", type=int, default=50)
    ap.add_argument("--level-critical", dest="level_critical", type=int, default=25)
    ap.add_argument("--sample-s", dest="sample_s", type=float, default=2.0)
    ap.add_argument("--swap-cap", dest="swap_cap", type=float, default=6.0)
    ap.add_argument("--stop-ratio", dest="stop_ratio", type=float, default=0.15)
    ap.add_argument("--time-min", dest="time_min", type=float, default=None)       # testing only: timeout limit (s) instead of the estimate
    ap.add_argument("--resonance-region", dest="resonance_region", default="ka_peak", choices=["ka_peak", "ka"])
    ap.add_argument("--code-refresh", dest="code_refresh", action="store_true")
    ap.add_argument("--rerun", action="store_true")                 # reruns the selected cases even if finished (e.g. after an engine fix; together with the filters)
    ap.add_argument("--from-snapshot", action="store_true")
    ap.add_argument("--nt", type=int, default=8)
    ap.add_argument("--fem-info", dest="fem_info", default=None)
    ap.add_argument("--slice-name", dest="slice_name", default="grid")
    a = ap.parse_args()
    _data = os.path.abspath(a.data_path) if a.data_path else data_dir(a.version)
    if a.single:
        single(a)
    elif a.manifest:
        manifest(_data)
    elif a.merge:
        print("merge (moved, missing):", merge(os.path.join(_data, "live")))
    elif a.finish:
        finish(_data)
    elif a.summary:
        print(json.dumps(summary(os.path.join(_data, "live"), write=False), ensure_ascii=False, indent=1))
    elif a.items:
        items(a)
    else:
        run(a)
