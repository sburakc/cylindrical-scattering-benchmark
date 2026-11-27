"""Folders of the learned baseline: ML set of the data record, splits of the package, outputs and external inputs.

Environment variables (optional):
  CYLSCAT_DATA              root folder of the data record (default: <package root>/DATA); the ML set is DATA/ml_v1.0
  CYLSCAT_ANALYSIS_OUT      output folder (default: analysis/output); results go to OUT/ml_baseline
  CYLSCAT_ANALYSIS_INPUTS   inputs that are not produced by this package (default: analysis/inputs)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.dirname(HERE)
ROOT = os.path.dirname(ANALYSIS)
DATA = os.environ.get("CYLSCAT_DATA", os.path.join(ROOT, "DATA"))
ML = os.path.join(DATA, "ml_v1.0")
SPLITS = os.path.join(ROOT, "src", "cylscat", "benchmark", "splits.json")
OUT = os.environ.get("CYLSCAT_ANALYSIS_OUT", os.path.join(ANALYSIS, "output"))
OUT_ML = os.path.join(OUT, "ml_baseline")
INPUTS = os.environ.get("CYLSCAT_ANALYSIS_INPUTS", os.path.join(ANALYSIS, "inputs"))


def out_file(name):
    """Path of an output file in OUT/ml_baseline (the folder is created)."""
    os.makedirs(OUT_ML, exist_ok=True)
    return os.path.join(OUT_ML, name)


def need(path, hint):
    """Return `path`; stop with a short message when it does not exist."""
    if not os.path.exists(path):
        sys.exit(f"missing input: {path}\n{hint}")
    return path
