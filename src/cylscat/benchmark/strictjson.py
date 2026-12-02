"""Strict (standard) JSON writing and checking.

NaN and ±Infinity are not JSON (RFC 8259); Python's `json` module writes and reads them by default, but `JSON.parse` and strict readers
(for example archive tools) reject the file. Rule:

  * A quantity that is not applicable or not measured is written as `null` in JSON (example: `indicators.endpoints` for a shape without corners; `delta.cross` for a Tier 2 case).
    HDF5 counterpart: the numeric attribute is NOT WRITTEN (no NaN is written); `null` in attributes that carry JSON text.
  * All JSON / JSONL writing goes through this module: `dumps` / `dump` first turn non-finite numbers into `null` with `sanitize`, then
    write with `allow_nan=False`. So that an unexpected NaN (failed computation) is not silent, `sanitize` returns the paths it found; the case record
    carries them in the `non_finite` field (`h5io.summary_line`) and the driver prints a warning.
  * Read checks: `strict_load` (parse_constant raises), `file_check` (.json, .jsonl), `h5_check` (attributes with JSON text + NaN numeric attributes).
"""
import json
import math

import numpy as np


def sanitize(o, path_="", found=None):
    """Prepares an object for standard JSON: numpy types → Python; NaN / ±Inf → None. Returns: (clean object, list of paths of the non-finite values)."""
    if found is None:
        found = []
    if isinstance(o, dict):
        return {str(k): sanitize(v, f"{path_}.{k}" if path_ else str(k), found)[0] for k, v in o.items()}, found
    if isinstance(o, (list, tuple)):
        return [sanitize(v, f"{path_}[{i}]", found)[0] for i, v in enumerate(o)], found
    if isinstance(o, np.ndarray):
        return sanitize(o.tolist(), path_, found)
    if isinstance(o, (bool, np.bool_)):
        return bool(o), found
    if isinstance(o, (int, np.integer)):
        return int(o), found
    if isinstance(o, (float, np.floating)):
        x = float(o)
        if not math.isfinite(x):
            found.append(path_)
            return None, found
        return x, found
    if o is None or isinstance(o, str):
        return o, found
    raise TypeError(f"type cannot be written to JSON: {type(o)} ({path_})")


def dumps(o, **kw):
    """Strict JSON text (NaN / Inf → null, `allow_nan=False`)."""
    kw.setdefault("ensure_ascii", False)
    return json.dumps(sanitize(o)[0], allow_nan=False, **kw)


def dump(o, fh, **kw):
    fh.write(dumps(o, **kw))


def _constant_error(name):
    raise ValueError(f"non-standard JSON constant: {name}")


def strict_load(text):
    """Strict parsing: ValueError when NaN, Infinity or -Infinity is seen."""
    return json.loads(text, parse_constant=_constant_error)


def file_check(path_):
    """Strictly parses a .json (one document) or .jsonl (one document per line) file. Returns: (record count, faulty record count, first error text | None)."""
    n = error = 0
    first = None
    with open(path_, encoding="utf-8") as fh:
        segments = [s for s in fh if s.strip()] if path_.endswith(".jsonl") else [fh.read()]
    for i, s in enumerate(segments):
        n += 1
        try:
            strict_load(s)
        except ValueError as e:
            error += 1
            if first is None:
                first = f"record {i + 1}: {e}"
    return n, error, first


def h5_check(path_):
    """In an HDF5 file, (i) strictly parses the attributes that carry JSON text, (ii) counts the NaN / Inf numeric attributes.
    Returns: dict(json_attr, json_error, numeric_attr, numeric_inf_nan, first_error)."""
    import h5py
    o = dict(json_attr=0, json_error=0, numeric_attr=0, numeric_inf_nan=0, first_error=None)

    def look(name, g):
        for k, a in g.attrs.items():
            if isinstance(a, bytes):
                a = a.decode()
            if isinstance(a, str):
                if a[:1] in "[{":
                    o["json_attr"] += 1
                    try:
                        strict_load(a)
                    except ValueError as e:
                        o["json_error"] += 1
                        o["first_error"] = o["first_error"] or f"{name}@{k}: {e}"
            elif isinstance(a, (float, np.floating)):
                o["numeric_attr"] += 1
                if not math.isfinite(float(a)):
                    o["numeric_inf_nan"] += 1
                    o["first_error"] = o["first_error"] or f"{name}@{k}: {a}"

    with h5py.File(path_, "r") as f:
        look("/", f)
        f.visititems(look)
    return o
