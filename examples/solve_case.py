"""Solve one case of the catalogue with the verification pipeline (Nystrom, FEM-PML, and the exact series for the circle) and
write it in the format of the benchmark.

    python examples/solve_case.py [SHAPE] [KA] [POL] [OUT.h5]      default: square 10 TM example_case.h5

The case identifier is the same as in the published data, so the result can be compared with the stored group.
"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from cylscat.benchmark.shapes import shape
from cylscat.benchmark.schema import make_case
from cylscat.benchmark import h5io
from cylscat.engine.verification.pipeline import case_run

name = sys.argv[1] if len(sys.argv) > 1 else "square"
ka = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
pol = sys.argv[3] if len(sys.argv) > 3 else "TM"
out = sys.argv[4] if len(sys.argv) > 4 else "example_case.h5"
t0 = time.time()
record = case_run(make_case(shape(name), ka, pol), nthreads=4, threads=4)
cid = h5io.write(out, record)
s = record["verification"]
print(f"{name} ka = {ka:g} {pol}: case {cid}, tier {s['tier']}, error bar {s['error_bar']:.2e}, gates passed {s['gates_passed']}, "
      f"{time.time() - t0:.1f} s -> {out}")
