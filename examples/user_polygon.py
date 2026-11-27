"""Tiered reference for a polygon that is not in the catalogue.

    python examples/user_polygon.py [KA] [POL] [OUT.h5]      default: 2 TM user_polygon.h5

The vertices are scaled to the unit enclosing circle with the same routine as the catalogue polygons, and the case runs through the
full verification pipeline (Nystrom solver, finite element check, gates, tier and error bar). The interior angles of the catalogue are
not smaller than 20 degrees; sharper corners need more nodes than the rule of the article provides for.
"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from cylscat.engine.bie.geometry import polygon_normalize
from cylscat.benchmark.schema import make_case
from cylscat.benchmark import h5io
from cylscat.engine.verification.pipeline import case_run

ka = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
pol = sys.argv[2] if len(sys.argv) > 2 else "TM"
out = sys.argv[3] if len(sys.argv) > 3 else "user_polygon.h5"
V = [(0.0, 0.0), (2.0, 0.1), (2.4, 1.3), (1.0, 2.0), (-0.3, 1.1)]           # any simple polygon, in any unit and orientation
geometry = dict(kind="polygon", vertices=polygon_normalize(V).tolist())
case = make_case(dict(family="user", shape="pentagon", geometry=geometry), ka, pol)
t0 = time.time()
record = case_run(case, nthreads=2, threads=2)
cid = h5io.write(out, record)
s = record["verification"]
print(f"user pentagon ka = {ka:g} {pol}: case {cid}, tier {s['tier']}, error bar {s['error_bar']:.2e}, gates passed {s['gates_passed']}, "
      f"interior angles {[round(a, 1) for a in case['corners']['interior_angle_deg']]} deg, {time.time() - t0:.1f} s -> {out}")
