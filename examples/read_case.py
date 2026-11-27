"""Read one case of the benchmark and print its tier, error bar and a few far-field values.

    python examples/read_case.py DATA_DIR/B_ka10.h5 [CASE_ID]

Without CASE_ID the first case of the file is used. Only h5py and numpy are needed.
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from cylscat.benchmark import h5io

path = sys.argv[1]
case_id = sys.argv[2] if len(sys.argv) > 2 else h5io.ids(path)[0]
c = h5io.read(path, case_id)
v = c["verification"]
print(f"case {case_id}: shape {c['shape']} (family {c['family']}), ka = {c['ka']:g}, {c['polarization']}")
print(f"tier {v['tier']} (far {v['tier_far']}, near {v['tier_near']}), error bar {v['error_bar']:.2e}")
F = c["far"]["F"]                                   # far-field matrix F[observation, incidence] (M0 x M0, complex128)
phi, phi0 = c["far"]["phi"], c["far"]["phi0"]
# The incident wave exp[jk rho cos(phi - phi0)] comes FROM the direction phi0 (time factor exp(jwt)):
# backscattering is f(phi = phi0; phi0) and forward scattering is f(phi = phi0 + pi; phi0).
j = 0                                               # first angle of incidence
i_back = int(np.argmin(np.abs(np.angle(np.exp(1j * (phi - phi0[j]))))))
i_fwd = int(np.argmin(np.abs(np.angle(np.exp(1j * (phi - phi0[j] - np.pi))))))
print(f"far-field matrix {F.shape}; incidence phi0 = {phi0[j]:.6f} rad")
print(f"backscattering |f(phi0; phi0)|        = {abs(F[i_back, j]):.6f}")
print(f"forward scattering |f(phi0 + pi; phi0)| = {abs(F[i_fwd, j]):.6f}")
print("indicators:", {k: v["indicators"][k] for k in ("optical", "S_unitarity", "reciprocity")})
