"""S0 - example case: necked cavity at a quasi-resonance, two independent solvers and the corner singularity.

Every pixel is drawn from computed data and from the geometry; no generative image tool.
Data:
  (a), (b)  INPUTS/s0_field.npz + .json  (field computation of the example case, not part of the package; the engine is only
            called: Nystrom + FEM-PML + checks)
  (c)       DATA/v1.0/E_resonance.h5, case 6693227712a3: current/nystrom_solved_8 and current/fem_trace_8 (phi0 = 90 deg column),
            verification/corner_exponent (median of the measured slope per corner). Read only.
Panels:
  (a) total field |u| in the plane z = 0 (log colour, inferno), the PEC slice as a prism on top; k arrow and E || z arrow for TM; lambda scale.
  (b) |u_N - u_F| (log, viridis) in the FEM air region; measurement sets (circle a + 0.5 lambda, cavity axis) dashed white; body grey.
  (c) on the edge at the inner end of the neck (convex corner psi = 270 deg -> concave corner psi = 90 deg) TM surface density
      |du/dn| versus the distance rho to the corner; Nystrom solid blue, FEM dashed cinnabar; guide slopes rho^{1/n - 1};
      pointwise relative difference strip below.
Output: FIG/S0_example_case.{pdf,png,json} (style.save: layout check, colour L*, PDF font size), + FIG/S0_example_case_grey.png.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np                                  # noqa: E402
import h5py                                         # noqa: E402
import style                                        # noqa: E402  (rcParams)
import render3d as S                                # noqa: E402
import matplotlib.pyplot as plt                     # noqa: E402
from matplotlib.colors import LogNorm               # noqa: E402
from matplotlib.patches import Polygon, Circle, FancyArrowPatch   # noqa: E402
from matplotlib.lines import Line2D                 # noqa: E402

style.subscript_ratio(0.8)
K = 2 * np.pi
INPUT_DIR = style.INPUTS
H5 = os.path.join(style.DATA, 'v1.0', 'E_resonance.h5')
CASE_ID = '6693227712a3'
W_MM, H_MM = 137.6, 96.0
# camera and scene (visibility: chosen with `render3d.visibility`; written to the json)
CAM_AZ, CAM_EL, CAM_DIST = 18.0, 58.0, 6.0
H_PRISM = 0.15                                      # lambda (drawing only)
U_RANGE = (1e-2, 3e1)                               # |u| colour range (log)
D_RANGE = (1e-9, 1e-3)                              # |u_N - u_F| colour range (log)
RHO_MIN = 1e-13                                     # lambda: lower limit of (c) = start of the corner-exponent band of the production run
CORNER_OUT, CORNER_IN = 4, 5                        # edge at the inner end of the neck: corner 4 (psi = 270 deg) -> corner 5 (psi = 90 deg)


def mm(v):
    return v / W_MM


def load_data():
    if not os.path.exists(os.path.join(INPUT_DIR, 's0_field.npz')):
        raise SystemExit(f'missing input: {os.path.join(INPUT_DIR, "s0_field.npz")} (+ s0_field.json), the field computation of the example case')
    z = np.load(os.path.join(INPUT_DIR, 's0_field.npz'))
    J = json.load(open(os.path.join(INPUT_DIR, 's0_field.json')))
    return z, J


def corner_current():
    """Nodes on the edge 4 -> 5: TM density |du/dn| = |solved| / |x'|, two solvers, phi0 = 90 deg."""
    with h5py.File(H5, 'r') as f:
        g = f[CASE_ID]
        xy = g['current/node_xy'][:]; speed = g['current/speed'][:]; rho = g['current/rho_corner'][:]
        j = int(np.argmin(np.abs(g['near/phi0_8'][:] - np.pi / 2)))
        cN = g['current/nystrom_solved_8'][:, j]; cF = g['current/fem_trace_8'][:, j]
        mask = g['current/mask'][:].astype(bool)
        case = json.loads(g.attrs['case_json'])
        ce = json.loads(g['verification'].attrs['corner_exponent'])
        cm = json.loads(g['verification'].attrs['corner_mask'])
    a = case['ka'] / K
    V = a * np.asarray(case['geometry']['vertices'], float)
    psi = np.asarray(case['corners']['psi_deg'], float)
    base = 1e-13 * np.max(np.abs(cN))                       # reliability floor of the production run (current floor . maximum)
    e = V[CORNER_IN] - V[CORNER_OUT]; e = e / np.linalg.norm(e)
    on_edge = np.abs((xy[:, 0] - V[CORNER_OUT, 0]) * e[1] - (xy[:, 1] - V[CORNER_OUT, 1]) * e[0]) < 1e-9
    t = (xy - V[CORNER_OUT]) @ e
    L = float(np.linalg.norm(V[CORNER_IN] - V[CORNER_OUT]))
    on_edge &= (t > 0) & (t < L)
    D = np.hypot(xy[:, None, 0] - V[None, :, 0], xy[:, None, 1] - V[None, :, 1])
    nearest = np.argmin(D, axis=1)
    out = dict(edge_length_lambda=L, base=float(base), corner_mask=cm)
    for k in (CORNER_OUT, CORNER_IN):
        s = on_edge & (nearest == k)
        r = rho[s]; o = np.argsort(r)
        r = r[o]
        JN = (np.abs(cN[s]) / speed[s])[o]; JF = (np.abs(cF[s]) / speed[s])[o]
        gv = (np.abs(cN[s]) >= base)[o] & (r >= RHO_MIN)
        n = psi[k] / 180.0
        expected = 1.0 / n - 1.0
        # slope fit (Nystrom, reliable nodes, corner band inside the mask)
        band = gv & (r >= 1e-12) & (r <= 1e-4) if expected < 0 else gv & (r >= 1e-8) & (r <= 1e-4)
        slope = float(np.polyfit(np.log(r[band]), np.log(JN[band]), 1)[0])
        # smallest rho tracked by FEM: smallest rho with pointwise relative difference <= 1e-3
        rel = np.abs(JF - JN) / JN
        tracks = gv & (rel <= 1e-3)
        kk = [c for c in ce['corners'] if c['vertices'] == k][0]
        out[str(k)] = dict(psi_deg=float(psi[k]), n=n, expected_exponent=expected, slope_fit=slope, slope_band=[float(r[band].min()), float(r[band].max())],
                           slope_band_nodes=int(band.sum()), record_slope_median=kk['slope_median'], record_deviation_median=kk['deviation_median'],
                           node=int(s.sum()), reliable=int(gv.sum()), rho_reliable_min=float(r[gv].min()),
                           fem_tracked_min_rho=float(r[tracks].min()), rel_diff_outside_mask_max=float(rel[gv & (r >= 0.01)].max()),
                           rel_diff_rho_above_1em7_max=float(rel[gv & (r >= 1e-7)].max()),
                           r=r[gv], JN=JN[gv], JF=JF[gv])
    out['rho_mask_lambda'] = float(min(cm['rho_lambda'], cm['edge_ratio'] * min(
        np.linalg.norm(V[CORNER_IN] - V[CORNER_OUT]), np.linalg.norm(V[CORNER_OUT] - V[CORNER_OUT - 1]), np.linalg.norm(V[(CORNER_IN + 1) % len(V)] - V[CORNER_IN]))))
    return out, V


def panel_a(fig, ax, z, J):
    x = z['x']; uN = z['uN']; outer = z['outer']; V = z['V']; a = float(z['a'])
    A = np.abs(uN)
    valid = outer & np.isfinite(A)
    Ad = S.fill_nearest(np.where(valid, A, 1.0), valid)
    cam = S.Camera(CAM_AZ, CAM_EL, CAM_DIST)
    norm = LogNorm(*U_RANGE)
    m, _ = S.ground(ax, cam, x, np.clip(Ad, *U_RANGE), 'inferno', norm)
    S.prism(ax, cam, V, H_PRISM, segment=0.02, zorder=5)
    # frame of the ground
    X0, X1 = x[0] - (x[1] - x[0]) / 2, x[-1] + (x[1] - x[0]) / 2
    frame = cam(np.array([[X0, X0, 0], [X1, X0, 0], [X1, X1, 0], [X0, X1, 0]]))
    ax.add_patch(Polygon(frame, closed=True, fill=False, ec=(0.35, 0.35, 0.35), lw=0.5, zorder=2))
    # incident wave: k arrow (in the -y direction, towards the mouth) and TM: E || z
    zk = 0.50
    k0 = cam(np.array([[0.0, 1.85, zk]]))[0]; k1 = cam(np.array([[0.0, 1.05, zk]]))[0]
    ax.add_patch(FancyArrowPatch(k0, k1, arrowstyle='-|>', mutation_scale=11, lw=1.6, color=style.BLUE, zorder=9))
    ax.text(*(0.5 * (k0 + k1) + np.array([0.08, 0.0])), r'$\mathbf{k}$', color=style.BLUE, fontsize=10, ha='left', va='center', zorder=9)
    e0 = cam(np.array([[0.0, 1.85, zk]]))[0]; e1 = cam(np.array([[0.0, 1.85, zk + 0.45]]))[0]
    ax.add_patch(FancyArrowPatch(e0, e1, arrowstyle='-|>', mutation_scale=9, lw=1.2, color=style.INK, zorder=9))
    ax.text(*(e1 + np.array([0.06, -0.06])), r'$E_z$', color=style.INK, fontsize=10, ha='left', va='center', zorder=9)
    # lambda scale (along the front edge of the ground)
    yb = X0 + 0.10
    sb_ = cam(np.array([[X0 + 0.15, yb, 0], [X0 + 1.15, yb, 0]]))
    ax.add_line(Line2D(sb_[:, 0], sb_[:, 1], color='white', lw=1.4, solid_capstyle='butt', zorder=9))
    for p in sb_:
        ax.add_line(Line2D([p[0], p[0]], [p[1] - 0.025, p[1] + 0.025], color='white', lw=0.9, zorder=9))
    tb = sb_[1] - sb_[0]; nb = np.array([-tb[1], tb[0]]) / np.hypot(*tb)
    ax.text(*(sb_.mean(axis=0) + 0.13 * nb), r'$\lambda$', color='white', fontsize=10, ha='center', va='center', zorder=9)
    ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([])
    ax.axis('off')
    allp = np.vstack([frame, cam(np.array([[0, 1.85, zk + 0.50], [0, 1.85, zk]]))])
    margin = 0.03
    ax.set_xlim(allp[:, 0].min() - margin, allp[:, 0].max() + margin)
    ax.set_ylim(allp[:, 1].min() - margin, allp[:, 1].max() + margin)
    # visibility numbers
    XX, YY = np.meshgrid(x, x)
    cav = outer & (np.abs(XX) < J['case']['cavity_interior_half_width_lambda']) & (YY > -0.5050762722761053 * a) & (YY < J['case']['cavity_interior_half_width_lambda'])
    covered = S.visibility(cam, V, H_PRISM, np.c_[XX[cav], YY[cav]])
    i = int(np.nanargmax(np.where(outer, A, 0)))
    hidden_max = bool(S.visibility(cam, V, H_PRISM, np.c_[XX.ravel()[i], YY.ravel()[i]])[0])
    vis = dict(camera=dict(az=CAM_AZ, el=CAM_EL, distance_lambda=CAM_DIST), prism_height_lambda=H_PRISM,
               cavity_floor_hidden_fraction=float(covered.mean()), max_field_point_hidden=hidden_max,
               color_range=list(U_RANGE), below_range_fraction=float(np.mean(A[valid] < U_RANGE[0])),
               above_range_fraction=float(np.mean(A[valid] > U_RANGE[1])))
    return m, vis


def panel_b(ax, z, J):
    x = z['x']; uN = z['uN']; uF = z['uF']; fs = z['fem_select']; V = z['V']; a = float(z['a']); Ri = float(z['Ri'])
    D = np.where(fs, np.abs(uF - uN), np.nan)
    h = x[1] - x[0]
    ext = (x[0] - h / 2, x[-1] + h / 2, x[0] - h / 2, x[-1] + h / 2)
    m = ax.imshow(np.clip(D, *D_RANGE), origin='lower', extent=ext, cmap='viridis', norm=LogNorm(*D_RANGE), interpolation='nearest', rasterized=True)
    ax.add_patch(Polygon(V, closed=True, fc=S.BODY_TOP, ec=S.BODY_EDGE, lw=0.6, zorder=4))
    # the edge of (c): corner 4 (psi = 270 deg) -> corner 5 (psi = 90 deg), thick cinnabar
    ax.plot(V[[CORNER_OUT, CORNER_IN], 0], V[[CORNER_OUT, CORNER_IN], 1], color=style.VERMILION, lw=1.8, solid_capstyle='butt', zorder=5, gid='guide')
    t = np.linspace(0, 2 * np.pi, 361)
    ax.plot((Ri - 0.005) * np.cos(t), (Ri - 0.005) * np.sin(t), color=style.GREY, lw=style.THIN, gid='guide')
    ax.plot((a + 0.5) * np.cos(t), (a + 0.5) * np.sin(t), color='white', lw=0.7, ls=(0, (2.5, 1.5)), gid='guide')
    p0, p1 = a * np.array([[0.0, -0.5050762722761053], [0.0, 0.7071067811865476]])
    u = 0.05 + 0.95 * (np.arange(64) + 0.5) / 64
    axis_pts = p0[None] + u[:, None] * (p1 - p0)[None]
    ax.plot(axis_pts[:, 0], axis_pts[:, 1], color='white', lw=0.7, ls=(0, (2.5, 1.5)), gid='guide')
    L = 1.45
    ax.set_xlim(-L, L); ax.set_ylim(-L, L)
    ax.set_aspect('equal')
    ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
    ax.set_xlabel(r'$x/\lambda$', labelpad=2.5); ax.set_ylabel(r'$y/\lambda$', labelpad=1)
    return m


def panel_c(ax, ax_s, ka):
    pal = {CORNER_OUT: style.BLUE, CORNER_IN: style.BLUE}
    for k in (CORNER_OUT, CORNER_IN):
        d = ka[str(k)]
        r, JN, JF = d['r'], d['JN'], d['JF']
        ax.plot(r, JN, color=style.BLUE, lw=style.THICK, label=(style.NYS if k == CORNER_OUT else None))
        ax.plot(r, JF, color=style.VERMILION, lw=style.THICK, ls=style.DASHED, zorder=3, label=('FEM' if k == CORNER_OUT else None))
        rel = np.abs(JF - JN) / JN
        ax_s.plot(r, np.clip(rel, 1e-12, None), color=style.VERMILION, lw=style.STRIP, ls=('-' if k == CORNER_OUT else style.DASH_DOT))
    # guide slopes rho^{1/n - 1} (on the outer side of the curve, dotted dark grey) and corner labels (at the left end of the curve)
    for k, shift, xr in ((CORNER_OUT, 6.0, (1e-12, 1e-8)), (CORNER_IN, 15.0, (1e-8, 1e-5))):
        d = ka[str(k)]
        expected = d['expected_exponent']
        i = np.argmin(np.abs(np.log(d['r']) - np.log(np.sqrt(xr[0] * xr[1]))))
        c = d['JN'][i] / d['r'][i] ** expected * shift
        rr = np.array(xr)
        ax.plot(rr, c * rr ** expected, color=style.DARK_GREY, lw=style.THIN, ls=(0, (1, 1.2)), gid='guide')
        if k == CORNER_OUT:
            ax.text(rr[1], c * rr[1] ** expected * 2.5, r'$\rho^{-1/3}$', fontsize=style.FS_STRIP, ha='left', va='bottom')
            ax.text(2e-13, 2e2, r'$\psi = 270\degree$', fontsize=style.FS_STRIP, ha='left', va='center')
        else:
            ax.text(rr[1] / 2.5, c * rr[1] ** expected, r'$\rho^{1}$', fontsize=style.FS_STRIP, ha='right', va='bottom')
            ax.text(d['r'][0] / 3, d['JN'][0], r'$\psi = 90\degree$', fontsize=style.FS_STRIP, ha='right', va='center')
    rm = ka['rho_mask_lambda']
    for a_ in (ax, ax_s):
        a_.axvline(rm, color=style.GUIDE, lw=style.THIN, ls=(0, (1, 1.5)), gid='guide', zorder=0)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax_s.set_xscale('log'); ax_s.set_yscale('log')
    ax.set_xlim(RHO_MIN, 0.2)
    ax_s.set_ylim(1e-10, 10.0)
    ax.set_ylim(1e-7, 1e9)
    style.log_ticks(ax, 'x', step=4); style.log_ticks(ax, 'y', step=4)
    ax_s.set_yticks([1e-8, 1e-4, 1.0]); ax_s.yaxis.set_minor_locator(plt.NullLocator())
    ax.set_ylabel(r'$|\partial u/\partial n|\,\lambda$', labelpad=2.5)
    ax_s.set_xlabel(r'$\rho/\lambda$', labelpad=1)
    ax_s.set_ylabel('rel.\ndiff.', fontsize=style.FS_STRIP, labelpad=3)


def mirror_check(z):
    """Geometry and incidence (phi0 = 90 deg) are symmetric under the mirror x -> -x: the true field is symmetric. The asymmetry of
    each solver tells from which of them the difference of the two solvers comes. The same measure for the recorded boundary
    traces (production run)."""
    x = z['x']; uN = z['uN']; uF = z['uF']; fs = z['fem_select']
    assert np.allclose(x, -x[::-1])
    both = fs & fs[:, ::-1]
    aN = np.abs(uN - uN[:, ::-1])[both]; aF = np.abs(uF - uF[:, ::-1])[both]
    XX, YY = np.meshgrid(x, x)
    i = int(np.argmax(np.where(both, np.abs(uF - uF[:, ::-1]), 0)))
    from scipy.spatial import cKDTree
    with h5py.File(H5, 'r') as f:
        g = f[CASE_ID]
        xy = g['current/node_xy'][:]; speed = g['current/speed'][:]; m = g['current/mask'][:].astype(bool)
        j = int(np.argmin(np.abs(g['near/phi0_8'][:] - np.pi / 2)))
        yN = g['current/nystrom_solved_8'][:, j] / speed; yF = g['current/fem_trace_8'][:, j] / speed
    dd, jj = cKDTree(xy).query(np.c_[-xy[:, 0], xy[:, 1]])
    ok = (dd < 1e-12) & m & m[jj]
    return dict(map_nystrom_max=float(aN.max()), map_fem_max=float(aF.max()), map_fem_median=float(np.median(aF)),
                map_fem_max_location_lambda=[float(XX.ravel()[i]), float(YY.ravel()[i])], map_points=int(both.sum()),
                trace_matched_nodes=int(ok.sum()),
                trace_nystrom_rel=float(np.max(np.abs(yN - yN[jj])[ok]) / np.max(np.abs(yN[ok]))),
                trace_fem_rel=float(np.max(np.abs(yF - yF[jj])[ok]) / np.max(np.abs(yF[ok]))),
                definition='|u(x, y) - u(-x, y)|; trace: at nodes outside the mask, divided by the largest |du/dn|')


def peak_info():
    s9 = json.load(open(os.path.join(style.FIG, 'S9_cavity_resonances.json')))
    t = [t for t in s9['peaks'] if t['shape'] == 'neck_1_50' and abs(t['ka_peak'] - 4.190459) < 1e-9][0]
    return dict(source='figures/S9_cavity_resonances.json peaks', Q=t['Q'], E_peak=t['E_peak'], half_width=t['half_width'], target=t['target'])


def cavity_interior(z, J):
    """|u| inside the cavity (rectangle bounded by the psi = 90 deg corners: |x| < inner half width, floor < y < ceiling), at >= D_MASK from the boundary."""
    x = z['x']; A = np.abs(z['uN']); outer = z['outer']
    XX, YY = np.meshgrid(x, x)
    w = J['case']['cavity_interior_half_width_lambda']
    s = outer & (np.abs(XX) < w) & (np.abs(YY) < w)
    return dict(point=int(s.sum()), median=float(np.median(A[s])), mean=float(np.mean(A[s])), max=float(A[s].max()))


def main():
    z, J = load_data()
    ka, Vk = corner_current()
    fig = plt.figure(figsize=(W_MM * style.MM, H_MM * style.MM))
    # ---- layout (figure fractions; mm -> fraction)
    axa = fig.add_axes([0.0, 12.0 / H_MM, mm(84.0), 1 - (12.0 + 5.0) / H_MM])
    caxa = fig.add_axes([mm(14.0), 6.0 / H_MM, mm(52.0), 2.2 / H_MM])
    bx0, bw = mm(90.0), mm(28.0)
    axb = fig.add_axes([bx0, 1 - (5.0 + 28.0) / H_MM, bw, 28.0 / H_MM])
    caxb = fig.add_axes([bx0 + bw + mm(1.6), 1 - (5.0 + 28.0) / H_MM, mm(2.0), 28.0 / H_MM])
    cy0 = 10.0
    axs = fig.add_axes([bx0 + mm(4.0), cy0 / H_MM, mm(38.0), 12.0 / H_MM])
    axc = fig.add_axes([bx0 + mm(4.0), (cy0 + 12.0) / H_MM, mm(38.0), 26.0 / H_MM], sharex=axs)
    axc.tick_params(labelbottom=False)

    ma, vis = panel_a(fig, axa, z, J)
    cb = fig.colorbar(ma, cax=caxa, orientation='horizontal')
    cb.set_ticks([1e-2, 1e-1, 1, 10], labels=['0.01', '0.1', '1', '10']); cb.ax.minorticks_off()
    fig.text(mm(12.5), 7.1 / H_MM, r'$|u|$', ha='right', va='center', fontsize=style.FS_AXIS)
    mb = panel_b(axb, z, J)
    cb2 = fig.colorbar(mb, cax=caxb)
    cb2.set_ticks([1e-9, 1e-7, 1e-5, 1e-3]); cb2.ax.minorticks_off()
    cb2.set_label(r'$|u_{\mathrm{N}} - u_{\mathrm{F}}|$', labelpad=3)
    panel_c(axc, axs, ka)
    axc.legend(loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=style.FS_STRIP, handlelength=1.8, columnspacing=1.0, borderaxespad=0.15)

    fig.text(mm(1.0), 1 - mm(1.0), '(a)', ha='left', va='top', fontsize=style.FS_AXIS)
    style.panel_label(axb, 'b', x=-0.30, y=1.02)
    style.panel_label(axc, 'c', x=-0.30, y=1.02)
    v = J['case']
    fig.text(mm(9.0), 1 - mm(1.0), f"necked cavity, $ka = {v['ka']:.3f}$, TM", ha='left', va='top', fontsize=style.FS_LEGEND)

    # ---- numbers
    kj = {str(k): {kk: vv for kk, vv in ka[str(k)].items() if kk not in ('r', 'JN', 'JF')} for k in (CORNER_OUT, CORNER_IN)}
    counts = dict(data=dict(area='inputs/s0_field.json', current=os.path.relpath(H5, style.ROOT) + ':' + CASE_ID),
                  case=v, checks={k: J[k] for k in J if k.startswith('check')}, area=J['area'], nystrom=J['nystrom'], fem=J['fem'],
                  visibility=vis, mirror=mirror_check(z), peak=peak_info(), cavity_interior=cavity_interior(z, J), corner_current=dict(edge=f'{CORNER_OUT}->{CORNER_IN}', edge_length_lambda=ka['edge_length_lambda'],
                                                 rho_mask_lambda=ka['rho_mask_lambda'], base=ka['base'], corners=kj),
                  size_mm=[W_MM, H_MM])
    o = style.save(fig, 'S0_example_case', counts)
    png = os.path.join(style.FIG, 'S0_example_case.png')
    style.grey_copy(png)
    return o


if __name__ == '__main__':
    main()
