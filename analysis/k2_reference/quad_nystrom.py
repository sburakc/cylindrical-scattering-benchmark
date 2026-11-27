"""Independent Nystrom reference in quadruple precision (IEEE binary128, about 33 digits): the "true error" measure of the Tier 2 bar test.

WHY. In Tier 2 cases max(δ_s, δ_η) mostly lies on the rounding plateau (1e-15 … 1e-11). On the plateau no double-precision reference (2N, another
grading, another η, a rotated geometry) can be 10 times more accurate than the tested solution: the rounding of the reference itself is of the same
order. An exact solution exists only for the circle. This module solves the same boundary integral equation (direct CFIE, Kress quadrature) with a
SEPARATE code in quadruple precision.

HOW.
  1. Fortran (gfortran `real(16)`, libquadmath Bessel functions) builds the geometry, the nodes and the kernels in quadruple precision. The matrix
     is stored as A_q = A_hi (complex128) + A_lo (complex64) (relative 2^-77 ≈ 7e-24).
  2. Iterative refinement with a double-precision LU (from the `Nystrom` class of the engine; ONLY a preconditioner): x ← x + LU⁻¹ (b_q − A_q x).
     The fixed point is A_q x = b_q; the preconditioner sets only the speed of convergence, not the solution. The residual is summed in
     double-double precision with error-free transformations (TwoSum, TwoProd with FMA) (≈ 1e-30 · ‖A‖‖x‖).
  3. Far field, near field and trigonometric interpolation of the density in quadruple precision (mixed-radix FFT).
Problem definition (the EXACT problem that the reference solves): λ = 1, k = 2π, a = ka/(2π) in quadruple precision; the numbers of the unit shape
(vertices, Fourier coefficients), the incidence angles, the observation angles and the near-field points are the EXACT values of the double-precision
numbers of the record. The rounding of k and a to double precision by the tested code therefore counts as its error.

The Fortran source is a string in this file. It is compiled at run time; the build output goes to a temporary folder (`CYLSCAT_QUAD_BUILD` or the
system temporary folder). Requirements: gfortran (binary128 + OpenMP + `ieee_fma`), numpy, scipy.

Validation: `validate_quad.py` (circle against the exact series in mpmath; matrix entries against the engine; FFT against direct sums; double-double
residual against the quadruple-precision residual).
"""
import ctypes, hashlib, os, subprocess, sys, tempfile
import numpy as np

SOURCE = r"""
module qnys
  use iso_c_binding
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  use omp_lib
  implicit none
  private
  integer, parameter :: qp = selected_real_kind(30), dp = c_double, sp = c_float
  real(qp), parameter :: pi = 3.14159265358979323846264338327950288419716939937510582097_qp
  real(qp), parameter :: egam = 0.57721566490153286060651209008240243104215933593992359880_qp
  ! ---- geometry definition
  integer :: g_kind = 0, g_M = 0, g_p = 16, g_nh = 0          ! 1 circle, 2 ellipse, 3 fourier, 4 polygon
  real(qp) :: g_a = 0, g_b = 0, g_scale = 0, g_mx = 0, g_my = 0
  real(qp), allocatable :: g_V(:,:), g_ac(:), g_bs(:)
  integer, allocatable :: g_nk(:)
  ! ---- level
  integer :: N = 0, m = 0, pol = 0                            ! pol: 1 TM, 2 TE
  real(qp) :: k = 0, eta = 0, h = 0
  real(qp), allocatable :: tt(:), ax(:), ay(:), ox(:), oy(:), xp(:,:), xpp(:,:), speed(:)
  ! Matrices are stored TRANSPOSED: X(j, i) = X_ij.  TM: TMh + TMl.  TE: A = M_a + M_b Dt;  M_a = TEh + TEl,  M_b = TBh + TBl.
  complex(dp), allocatable, target :: TMh(:,:), TEh(:,:), TBh(:,:)
  complex(sp), allocatable, target :: TMl(:,:), TEl(:,:), TBl(:,:)
  complex(dp), pointer :: Ah(:,:) => null(), Bh(:,:) => null()   ! matrices of the active polarization (qn_select)
  complex(sp), pointer :: Al(:,:) => null(), Bl(:,:) => null()
  logical :: has_tm = .false., has_te = .false.
  complex(qp), allocatable :: xq(:,:), bq(:,:)
  ! ---- FFT roots
  integer :: w_n = 0
  complex(qp), allocatable :: w_tab(:)
  public :: qn_select, qn_geo, qn_build, qn_rhs, qn_step, qn_x, qn_far, qn_near, qn_refine, qn_matrix, qn_free, qn_node, qn_fft_test, qn_bessel, qn_threads, qn_to_nodes
contains

  subroutine qn_threads(nt) bind(C, name="qn_threads")
    integer(c_int), value :: nt
    call omp_set_num_threads(nt)
  end subroutine

  subroutine qn_free() bind(C, name="qn_free")
    if (allocated(tt)) deallocate(tt, ax, ay, ox, oy, xp, xpp, speed)
    nullify(Ah, Al, Bh, Bl)
    if (allocated(TMh)) deallocate(TMh, TMl)
    if (allocated(TEh)) deallocate(TEh, TEl, TBh, TBl)
    has_tm = .false.; has_te = .false.
    if (allocated(xq)) deallocate(xq)
    if (allocated(bq)) deallocate(bq)
    N = 0; m = 0
  end subroutine

  subroutine qn_select(pole) bind(C, name="qn_select")
    ! active polarization (1 TM, 2 TE): used by the right-hand side, the refinement step and the fields
    integer(c_int), value :: pole
    pol = pole
    if (pol == 1) then
      if (.not. has_tm) error stop "qn_select: TM not built"
      Ah => TMh; Al => TMl; nullify(Bh, Bl)
    else
      if (.not. has_te) error stop "qn_select: TE not built"
      Ah => TEh; Al => TEl; Bh => TBh; Bl => TBl
    end if
    if (allocated(xq)) deallocate(xq)
    if (allocated(bq)) deallocate(bq)
    m = 0
  end subroutine

  ! ------------------------------------------------------------ geometry
  subroutine qn_geo(shape_kind, ka, M_, V, p, b_a, nh, ac, bs, center, shape_scale) bind(C, name="qn_geo")
    integer(c_int), value :: shape_kind, M_, p, nh
    real(c_double), value :: ka, b_a, shape_scale
    real(c_double), intent(in) :: V(2, *), ac(*), bs(*), center(2)
    integer :: i
    g_kind = shape_kind; g_M = M_; g_p = p; g_nh = nh
    k = 2 * pi
    g_a = real(ka, qp) / (2 * pi)
    if (allocated(g_V)) deallocate(g_V)
    if (allocated(g_ac)) deallocate(g_ac, g_bs)
    if (allocated(g_nk)) deallocate(g_nk)
    select case (shape_kind)
    case (2)
      g_b = g_a * real(b_a, qp)
    case (3)
      allocate(g_ac(nh), g_bs(nh))
      do i = 1, nh
        g_ac(i) = real(ac(i), qp); g_bs(i) = real(bs(i), qp)
      end do
      g_scale = g_a * real(shape_scale, qp); g_mx = real(center(1), qp); g_my = real(center(2), qp)
    case (4)
      allocate(g_V(2, M_), g_nk(M_))
      do i = 1, M_
        g_V(1, i) = g_a * real(V(1, i), qp); g_V(2, i) = g_a * real(V(2, i), qp)
      end do
      g_nk = 0
    end select
  end subroutine

  subroutine kress(s, p, f0, g0, w1, w2)
    real(qp), intent(in) :: s
    integer, intent(in) :: p
    real(qp), intent(out) :: f0, g0, w1, w2
    real(qp) :: rp, c3, sg, sb, v, vb, v1, v2, vb1, vb2, lq, g, g1, q2
    rp = real(p, qp)
    c3 = 1 / rp - 0.5_qp
    sg = s / pi; sb = 2 - sg
    v = sg * ((1.5_qp - 2 / rp) + 3 * c3 * sg - c3 * sg * sg)
    vb = sb * ((1.5_qp - 2 / rp) + 3 * c3 * sb - c3 * sb * sb)
    v1 = (-3 * c3 * (1 - sg)**2 + 1 / rp) / pi
    v2 = 6 * c3 * (1 - sg) / pi**2
    vb1 = -(-3 * c3 * (1 - sb)**2 + 1 / rp) / pi
    vb2 = 6 * c3 * (1 - sb) / pi**2
    lq = rp * (log(vb) - log(v))
    lq = max(-11000.0_qp, min(11000.0_qp, lq))
    g = rp * (vb1 / vb - v1 / v)
    g1 = rp * (vb2 / vb - (vb1 / vb)**2 - v2 / v + (v1 / v)**2)
    f0 = 1 / (1 + exp(lq)); g0 = 1 / (1 + exp(-lq))
    q2 = g * g + g1
    w1 = -2 * pi * (g * f0 * g0)
    w2 = -2 * pi * (q2 * f0 * g0 - 2 * g * g * f0 * g0 * g0)
  end subroutine

  subroutine make_nodes(Nn, mult, t_, ax_, ay_, ox_, oy_, xp_, xpp_)
    ! Nn nodes; for a polygon mult * g_nk(i) per edge (their sum must be Nn)
    integer, intent(in) :: Nn, mult
    real(qp), intent(out) :: t_(Nn), ax_(Nn), ay_(Nn), ox_(Nn), oy_(Nn), xp_(2, Nn), xpp_(2, Nn)
    integer :: i, ie, l, ns, i0, mh
    real(qp) :: c, s, f0, g0, w1, w2, fk, e(2), c0(2), c1(2), r, r1, r2, cm, sm
    complex(qp) :: E_, z0, z1, z2
    do i = 1, Nn
      t_(i) = (i - 0.5_qp) * 2 * pi / Nn
    end do
    ax_ = 0; ay_ = 0
    select case (g_kind)
    case (1)
      do i = 1, Nn
        ox_(i) = g_a * cos(t_(i)); oy_(i) = g_a * sin(t_(i))
        xp_(1, i) = -g_a * sin(t_(i)); xp_(2, i) = g_a * cos(t_(i))
        xpp_(1, i) = -g_a * cos(t_(i)); xpp_(2, i) = -g_a * sin(t_(i))
      end do
    case (2)
      do i = 1, Nn
        ox_(i) = g_a * cos(t_(i)); oy_(i) = g_b * sin(t_(i))
        xp_(1, i) = -g_a * sin(t_(i)); xp_(2, i) = g_b * cos(t_(i))
        xpp_(1, i) = -g_a * cos(t_(i)); xpp_(2, i) = -g_b * sin(t_(i))
      end do
    case (3)
      do i = 1, Nn
        r = 1; r1 = 0; r2 = 0
        do mh = 1, g_nh
          if (g_ac(mh) == 0 .and. g_bs(mh) == 0) cycle
          cm = cos(mh * t_(i)); sm = sin(mh * t_(i))
          r = r + g_ac(mh) * cm + g_bs(mh) * sm
          r1 = r1 + mh * (-g_ac(mh) * sm + g_bs(mh) * cm)
          r2 = r2 - real(mh, qp)**2 * (g_ac(mh) * cm + g_bs(mh) * sm)
        end do
        E_ = cmplx(cos(t_(i)), sin(t_(i)), qp)
        z0 = g_scale * (r * E_ - cmplx(g_mx, g_my, qp))
        z1 = g_scale * (cmplx(r1, r, qp)) * E_
        z2 = g_scale * (cmplx(r2 - r, 2 * r1, qp)) * E_
        ox_(i) = real(z0); oy_(i) = aimag(z0)
        xp_(1, i) = real(z1); xp_(2, i) = aimag(z1)
        xpp_(1, i) = real(z2); xpp_(2, i) = aimag(z2)
      end do
    case (4)
      i0 = 0
      do ie = 1, g_M
        ns = mult * g_nk(ie)
        c = real(Nn, qp) / real(ns, qp)
        fk = c / (2 * pi)
        c0 = g_V(:, ie); c1 = g_V(:, mod(ie, g_M) + 1)
        e = c1 - c0
        do l = 1, ns
          s = (l - 0.5_qp) * 2 * pi / ns
          call kress(s, g_p, f0, g0, w1, w2)
          i = i0 + l
          if (2 * l - 1 <= ns) then
            ax_(i) = c0(1); ay_(i) = c0(2); ox_(i) = f0 * e(1); oy_(i) = f0 * e(2)
          else
            ax_(i) = c1(1); ay_(i) = c1(2); ox_(i) = -g0 * e(1); oy_(i) = -g0 * e(2)
          end if
          xp_(:, i) = e * (w1 * fk)
          xpp_(:, i) = e * (w2 * fk * c)
        end do
        i0 = i0 + ns
      end do
      if (i0 /= Nn) error stop "make_nodes: the edge node counts do not sum to N"
    end select
  end subroutine

  subroutine qn_node(xh, yh, hh) bind(C, name="qn_node")
    ! nodes of the level (rounded to double precision): x, y, |x'|
    real(c_double), intent(out) :: xh(*), yh(*), hh(*)
    integer :: i
    do i = 1, N
      xh(i) = real(ax(i) + ox(i), dp); yh(i) = real(ay(i) + oy(i), dp); hh(i) = real(speed(i), dp)
    end do
  end subroutine

  ! ------------------------------------------------------------ assembly
  subroutine put_hl(z, zh, zl)
    complex(qp), intent(in) :: z
    complex(dp), intent(out) :: zh
    complex(sp), intent(out) :: zl
    real(dp) :: hr, hi
    hr = real(real(z), dp); hi = real(aimag(z), dp)
    zh = cmplx(hr, hi, dp)
    zl = cmplx(real(real(z) - real(hr, qp), sp), real(aimag(z) - real(hi, qp), sp), sp)
  end subroutine

  subroutine qn_build(pole, Nn, nk, eta_fold) bind(C, name="qn_build")
    integer(c_int), value :: pole, Nn
    integer(c_int), intent(in) :: nk(*)
    real(c_double), value :: eta_fold
    real(qp), allocatable :: Rv(:), Tv(:), lnS(:), cotv(:), cs(:), curv(:), nu0(:), nu1(:), a2(:), ab(:)
    complex(qp), allocatable :: diagS(:)
    integer :: i, j, l, n2
    integer(8) :: q8
    real(qp) :: dx, dy, r, kr, bj0, by0, bj1, by1, m1, J1s, g, gp, q, pp, sR, sT
    complex(qp) :: m2, Sb, H1, zij, zji, L1, L2, Db, C1, C2, CC, jeta
    call qn_free()
    N = Nn; eta = real(eta_fold, qp) * k; h = 2 * pi / N
    has_tm = (pole == 1 .or. pole == 3); has_te = (pole == 2 .or. pole == 3)      ! 3: both polarizations together (shared Bessel values)
    if (g_kind == 4) g_nk = nk(1:g_M)
    allocate(tt(N), ax(N), ay(N), ox(N), oy(N), xp(2, N), xpp(2, N), speed(N))
    call make_nodes(N, 1, tt, ax, ay, ox, oy, xp, xpp)
    allocate(Rv(0:N-1), Tv(0:N-1), lnS(N-1), cotv(N-1), cs(0:N-1), curv(N), nu0(N), nu1(N), a2(N), ab(N), diagS(N))
    speed = sqrt(xp(1, :)**2 + xp(2, :)**2)
    nu0 = xp(2, :); nu1 = -xp(1, :)
    a2 = speed**2
    ab = xp(1, :) * xpp(1, :) + xp(2, :) * xpp(2, :)
    curv = (xp(2, :) * xpp(1, :) - xp(1, :) * xpp(2, :)) / a2 / (4 * pi)
    do i = 1, N
      diagS(i) = cmplx(-(log(0.5_qp * k * speed(i)) + egam) / (2 * pi), -0.25_qp, qp)
    end do
    n2 = N / 2
    do i = 0, N - 1
      cs(i) = cos(2 * pi * i / N)
    end do
    ! Rv(l) = -(2 pi/N) [2 sum_{mm=1}^{n2-1} cos(2 pi mm l/N)/mm + (-1)^l / n2];  Tv(l) = -(1/N) [2 sum mm cos(...) + n2 (-1)^l]
    !$omp parallel do schedule(dynamic, 16) private(l, j, q8, sR, sT)
    do l = 0, n2
      sR = 0; sT = 0
      do j = 1, n2 - 1
        q8 = mod(int(j, 8) * int(l, 8), int(N, 8))
        sR = sR + cs(q8) / j
        sT = sT + j * cs(q8)
      end do
      if (mod(l, 2) == 0) then
        Rv(l) = -(2 * pi / N) * (2 * sR + 1.0_qp / n2); Tv(l) = -(2 * sT + n2) / N
      else
        Rv(l) = -(2 * pi / N) * (2 * sR - 1.0_qp / n2); Tv(l) = -(2 * sT - n2) / N
      end if
      if (l > 0) then
        Rv(N - l) = Rv(l); Tv(N - l) = Tv(l)
      end if
    end do
    do l = 1, N - 1
      lnS(l) = log(4 * sin(pi * l / N)**2)
      cotv(l) = cos(pi * l / N) / sin(pi * l / N)
    end do
    if (has_tm) allocate(TMh(N, N), TMl(N, N))
    if (has_te) allocate(TEh(N, N), TEl(N, N), TBh(N, N), TBl(N, N))
    jeta = cmplx(0.0_qp, 1.0_qp, qp) / eta
    !$omp parallel do schedule(dynamic, 4) private(i, j, l, dx, dy, r, kr, bj0, by0, bj1, by1, m1, m2, Sb, H1, J1s, g, gp, q, pp, zij, zji, L1, L2, Db, C1, C2, CC)
    do i = 1, N
      ! diagonal
      Sb = Rv(0) * (-1 / (4 * pi)) + h * diagS(i)
      if (has_tm) then
        zij = h * curv(i) + cmplx(0.0_qp, eta * speed(i), qp) * Sb + 0.5_qp
        call put_hl(zij, TMh(i, i), TMl(i, i))
      end if
      if (has_te) then
        zij = -speed(i) * h * curv(i) + jeta * (k * k * a2(i) * Sb + 0.5_qp * Tv(0)) + 0.5_qp * speed(i)
        call put_hl(zij, TEh(i, i), TEl(i, i))
        zij = jeta * (h * (-ab(i) / (4 * pi * a2(i))))
        call put_hl(zij, TBh(i, i), TBl(i, i))
      end if
      do j = i + 1, N
        l = j - i
        dx = (ax(i) - ax(j)) + (ox(i) - ox(j)); dy = (ay(i) - ay(j)) + (oy(i) - oy(j))
        r = sqrt(dx * dx + dy * dy); kr = k * r
        bj0 = bessel_j0(kr); by0 = bessel_y0(kr); bj1 = bessel_j1(kr); by1 = bessel_y1(kr)
        m1 = -bj0 / (4 * pi)
        m2 = cmplx(-0.25_qp * by0, -0.25_qp * bj0, qp) - m1 * lnS(l)
        Sb = Rv(l) * m1 + h * m2
        H1 = (0.25_qp * k) * cmplx(by1, bj1, qp)
        J1s = k * bj1 / (4 * pi)
        if (has_tm) then
          g = (nu0(i) * dx + nu1(i) * dy) / r
          zij = Rv(l) * (J1s * g) + h * (H1 * g - (J1s * g) * lnS(l)) + cmplx(0.0_qp, eta * speed(i), qp) * Sb
          g = -(nu0(j) * dx + nu1(j) * dy) / r
          zji = Rv(l) * (J1s * g) + h * (H1 * g - (J1s * g) * lnS(l)) + cmplx(0.0_qp, eta * speed(j), qp) * Sb
          call put_hl(zij, TMh(j, i), TMl(j, i))
          call put_hl(zji, TMh(i, j), TMl(i, j))
        end if
        if (has_te) then
          pp = xp(1, i) * xp(1, j) + xp(2, i) * xp(2, j)
          ! (i, j):  d = x_i - x_j,  cot((t_i - t_j)/2) = -cotv(l)
          gp = (nu0(j) * dx + nu1(j) * dy) / r
          L1 = -J1s * gp; L2 = -H1 * gp - L1 * lnS(l); Db = Rv(l) * L1 + h * L2
          q = (dx * xp(1, i) + dy * xp(2, i)) / r
          C1 = J1s * q; C2 = H1 * q - cotv(l) / (4 * pi) - C1 * lnS(l); CC = Rv(l) * C1 + h * C2
          zij = -speed(i) * Db + jeta * (k * k * pp * Sb + 0.5_qp * Tv(l))
          call put_hl(zij, TEh(j, i), TEl(j, i))
          call put_hl(jeta * CC, TBh(j, i), TBl(j, i))
          ! (j, i):  d -> -d,  cot -> +cotv(l)
          gp = -(nu0(i) * dx + nu1(i) * dy) / r
          L1 = -J1s * gp; L2 = -H1 * gp - L1 * lnS(l); Db = Rv(l) * L1 + h * L2
          q = -(dx * xp(1, j) + dy * xp(2, j)) / r
          C1 = J1s * q; C2 = H1 * q + cotv(l) / (4 * pi) - C1 * lnS(l); CC = Rv(l) * C1 + h * C2
          zji = -speed(j) * Db + jeta * (k * k * pp * Sb + 0.5_qp * Tv(l))
          call put_hl(zji, TEh(i, j), TEl(i, j))
          call put_hl(jeta * CC, TBh(i, j), TBl(i, j))
        end if
      end do
    end do
    if (pole == 1 .or. pole == 2) call qn_select(pole)
  end subroutine

  subroutine qn_matrix(which, A) bind(C, name="qn_matrix")
    ! which = 1: A (TM) or M_a (TE);  2: M_b (TE).  Output: A_ij (rounded to double precision), column-major (N, N)
    integer(c_int), value :: which
    complex(c_double_complex), intent(out) :: A(N, *)
    integer :: i, j
    do i = 1, N
      do j = 1, N
        if (which == 1) then
          A(i, j) = Ah(j, i)
        else
          A(i, j) = Bh(j, i)
        end if
      end do
    end do
  end subroutine

  ! ------------------------------------------------------------ right-hand side
  subroutine qn_rhs(m_, phi0, bh) bind(C, name="qn_rhs")
    integer(c_int), value :: m_
    real(c_double), intent(in) :: phi0(*)
    complex(c_double_complex), intent(out) :: bh(N, *)
    integer :: i, c
    real(qp) :: c0, s0
    complex(qp) :: ui, dn
    m = m_
    if (allocated(bq)) deallocate(bq)
    if (allocated(xq)) deallocate(xq)
    allocate(bq(N, m), xq(N, m))
    xq = 0
    do c = 1, m
      c0 = cos(real(phi0(c), qp)); s0 = sin(real(phi0(c), qp))
      !$omp parallel do private(i, ui, dn)
      do i = 1, N
        ui = exp(cmplx(0.0_qp, k * ((ax(i) + ox(i)) * c0 + (ay(i) + oy(i)) * s0), qp))
        dn = cmplx(0.0_qp, k * (xp(2, i) * c0 - xp(1, i) * s0), qp) * ui
        if (pol == 1) then
          bq(i, c) = dn + cmplx(0.0_qp, eta * speed(i), qp) * ui
        else
          bq(i, c) = speed(i) * ui - (cmplx(0.0_qp, 1.0_qp, qp) / eta) * dn
        end if
        bh(i, c) = cmplx(real(real(bq(i, c)), dp), real(aimag(bq(i, c)), dp), dp)
      end do
    end do
  end subroutine

  ! ------------------------------------------------------------ FFT (mixed radix, recursive), quadruple precision
  subroutine root_table(n_)
    integer, intent(in) :: n_
    integer :: i
    if (w_n == n_) return
    if (allocated(w_tab)) deallocate(w_tab)
    allocate(w_tab(0:n_-1))
    do i = 0, n_ - 1
      w_tab(i) = cmplx(cos(2 * pi * i / n_), sin(2 * pi * i / n_), qp)
    end do
    w_n = n_
  end subroutine

  recursive subroutine fft_rec(n_, x, incx, y, isgn)
    ! y(kk) = sum_j x(j*incx) exp(isgn 2 pi i j kk / n_);  w_tab holds the roots of the top level (w_n), n_ | w_n
    integer, intent(in) :: n_, incx, isgn
    complex(qp), intent(in) :: x(0:*)
    complex(qp), intent(out) :: y(0:n_-1)
    complex(qp), allocatable :: Y2(:,:)
    complex(qp) :: acc, w
    integer :: p, mm, r_, kk, j, stride
    integer(8) :: q8
    if (n_ == 1) then
      y(0) = x(0); return
    end if
    p = 2
    do while (mod(n_, p) /= 0)
      p = p + 1
      if (p * p > n_) then
        p = n_; exit
      end if
    end do
    stride = w_n / n_
    if (p == n_) then
      do kk = 0, n_ - 1
        acc = 0
        do j = 0, n_ - 1
          q8 = mod(int(j, 8) * int(kk, 8), int(n_, 8)) * stride
          w = w_tab(q8)
          if (isgn < 0) w = conjg(w)
          acc = acc + x(j * incx) * w
        end do
        y(kk) = acc
      end do
      return
    end if
    mm = n_ / p
    allocate(Y2(0:mm-1, 0:p-1))
    do r_ = 0, p - 1
      call fft_rec(mm, x(r_ * incx), incx * p, Y2(:, r_), isgn)
    end do
    do kk = 0, n_ - 1
      acc = 0
      do r_ = 0, p - 1
        q8 = mod(int(r_, 8) * int(kk, 8), int(n_, 8)) * stride
        w = w_tab(q8)
        if (isgn < 0) w = conjg(w)
        acc = acc + w * Y2(mod(kk, mm), r_)
      end do
      y(kk) = acc
    end do
  end subroutine

  subroutine fftq(n_, x, y, isgn)
    integer, intent(in) :: n_, isgn
    complex(qp), intent(in) :: x(0:n_-1)
    complex(qp), intent(out) :: y(0:n_-1)
    call root_table(n_)
    call fft_rec(n_, x, 1, y, isgn)
  end subroutine

  subroutine qn_fft_test(n_, xr, xi, yr, yi, isgn) bind(C, name="qn_fft_test")
    integer(c_int), value :: n_, isgn
    real(c_double), intent(in) :: xr(*), xi(*)
    real(c_double), intent(out) :: yr(*), yi(*)
    complex(qp), allocatable :: x(:), y(:)
    integer :: i
    allocate(x(0:n_-1), y(0:n_-1))
    do i = 0, n_ - 1
      x(i) = cmplx(real(xr(i + 1), qp), real(xi(i + 1), qp), qp)
    end do
    call fftq(n_, x, y, isgn)
    do i = 0, n_ - 1
      yr(i + 1) = real(real(y(i)), dp); yi(i + 1) = real(aimag(y(i)), dp)
    end do
  end subroutine

  subroutine qn_bessel(n_, x, j0h, j0l, y0h, y0l, j1h, j1l, y1h, y1l) bind(C, name="qn_bessel")
    ! test of the libquadmath Bessel functions (compared with mpmath)
    integer(c_int), value :: n_
    real(c_double), intent(in) :: x(*)
    real(c_double), intent(out) :: j0h(*), j0l(*), y0h(*), y0l(*), j1h(*), j1l(*), y1h(*), y1l(*)
    integer :: i
    real(qp) :: v, xx
    do i = 1, n_
      xx = real(x(i), qp)
      v = bessel_j0(xx); j0h(i) = real(v, dp); j0l(i) = real(v - real(j0h(i), qp), dp)
      v = bessel_y0(xx); y0h(i) = real(v, dp); y0l(i) = real(v - real(y0h(i), qp), dp)
      v = bessel_j1(xx); j1h(i) = real(v, dp); j1l(i) = real(v - real(j1h(i), qp), dp)
      v = bessel_y1(xx); y1h(i) = real(v, dp); y1l(i) = real(v - real(y1h(i), qp), dp)
    end do
  end subroutine

  ! ------------------------------------------------------------ iterative refinement step
  subroutine split_hl(z, zh, zl)
    complex(qp), intent(in) :: z
    complex(dp), intent(out) :: zh, zl
    real(dp) :: hr, hi
    hr = real(real(z), dp); hi = real(aimag(z), dp)
    zh = cmplx(hr, hi, dp)
    zl = cmplx(real(real(z) - real(hr, qp), dp), real(aimag(z) - real(hi, qp), dp), dp)
  end subroutine

  subroutine qn_step(d, r, quad) bind(C, name="qn_step")
    ! x <- x + d;  r = b - A x.  quad = 0: residual with double-double summation (fast);  1: entirely in quadruple precision (test).
    complex(c_double_complex), intent(in) :: d(N, *)
    complex(c_double_complex), intent(out) :: r(N, *)
    integer(c_int), value :: quad
    complex(dp), allocatable :: xh(:,:), xl(:,:), vh(:,:), vl(:,:)
    complex(qp), allocatable :: vq(:,:), f1(:), f2(:)
    real(dp), allocatable :: sr(:), cr(:), si(:), ci(:)
    complex(qp), allocatable :: accq(:)
    integer :: i, j, c, mm
    real(dp) :: ar, ai, alr, ali, xr, xi, p, e, s2, bb, hr, hi
    complex(qp) :: aq
    do c = 1, m
      do i = 1, N
        xq(i, c) = xq(i, c) + cmplx(real(real(d(i, c)), qp), real(aimag(d(i, c)), qp), qp)
      end do
    end do
    allocate(xh(m, N), xl(m, N))
    do i = 1, N
      do c = 1, m
        call split_hl(xq(i, c), xh(c, i), xl(c, i))
      end do
    end do
    if (pol == 2) then
      ! v = Dt x (trigonometric derivative, Nyquist mode zero), by FFT in quadruple precision
      allocate(vq(N, m), vh(m, N), vl(m, N))
      call root_table(N)
      !$omp parallel do private(c, i, mm, f1, f2)
      do c = 1, m
        allocate(f1(0:N-1), f2(0:N-1))
        call fft_rec(N, xq(:, c), 1, f1, -1)
        do i = 0, N - 1
          mm = i
          if (i >= N / 2) mm = i - N
          if (i == N / 2) then
            f1(i) = 0
          else
            f1(i) = cmplx(0.0_qp, real(mm, qp), qp) * f1(i) / N
          end if
        end do
        call fft_rec(N, f1, 1, f2, 1)
        vq(:, c) = f2
        deallocate(f1, f2)
      end do
      do i = 1, N
        do c = 1, m
          call split_hl(vq(i, c), vh(c, i), vl(c, i))
        end do
      end do
    end if
    if (quad /= 0) then
      !$omp parallel do private(i, j, c, aq, accq)
      do i = 1, N
        allocate(accq(m))
        accq = bq(i, :)
        do j = 1, N
          aq = cmplx(real(real(Ah(j, i)), qp) + real(real(Al(j, i)), qp), real(aimag(Ah(j, i)), qp) + real(aimag(Al(j, i)), qp), qp)
          do c = 1, m
            accq(c) = accq(c) - aq * xq(j, c)
          end do
          if (pol == 2) then
            aq = cmplx(real(real(Bh(j, i)), qp) + real(real(Bl(j, i)), qp), real(aimag(Bh(j, i)), qp) + real(aimag(Bl(j, i)), qp), qp)
            do c = 1, m
              accq(c) = accq(c) - aq * vq(j, c)
            end do
          end if
        end do
        do c = 1, m
          r(i, c) = cmplx(real(real(accq(c)), dp), real(aimag(accq(c)), dp), dp)
        end do
        deallocate(accq)
      end do
      return
    end if
    !$omp parallel do private(i, j, c, sr, cr, si, ci, ar, ai, alr, ali, xr, xi, p, e, s2, bb, hr, hi)
    do i = 1, N
      allocate(sr(m), cr(m), si(m), ci(m))
      do c = 1, m
        hr = real(real(bq(i, c)), dp); hi = real(aimag(bq(i, c)), dp)
        sr(c) = hr; cr(c) = real(real(bq(i, c)) - real(hr, qp), dp)
        si(c) = hi; ci(c) = real(aimag(bq(i, c)) - real(hi, qp), dp)
      end do
      do j = 1, N
        ar = real(Ah(j, i)); ai = aimag(Ah(j, i))
        alr = real(real(Al(j, i)), dp); ali = real(aimag(Al(j, i)), dp)
        do c = 1, m
          xr = real(xh(c, j)); xi = aimag(xh(c, j))
          ! real part: - (ar xr - ai xi)
          p = ar * xr; e = ieee_fma(ar, xr, -p)
          s2 = sr(c) - p; bb = s2 - sr(c); cr(c) = cr(c) + ((sr(c) - (s2 - bb)) + (-p - bb)) - e; sr(c) = s2
          p = ai * xi; e = ieee_fma(ai, xi, -p)
          s2 = sr(c) + p; bb = s2 - sr(c); cr(c) = cr(c) + ((sr(c) - (s2 - bb)) + (p - bb)) + e; sr(c) = s2
          cr(c) = cr(c) - ((ar * real(xl(c, j)) - ai * aimag(xl(c, j))) + (alr * xr - ali * xi))
          ! imaginary part: - (ar xi + ai xr)
          p = ar * xi; e = ieee_fma(ar, xi, -p)
          s2 = si(c) - p; bb = s2 - si(c); ci(c) = ci(c) + ((si(c) - (s2 - bb)) + (-p - bb)) - e; si(c) = s2
          p = ai * xr; e = ieee_fma(ai, xr, -p)
          s2 = si(c) - p; bb = s2 - si(c); ci(c) = ci(c) + ((si(c) - (s2 - bb)) + (-p - bb)) - e; si(c) = s2
          ci(c) = ci(c) - ((ar * aimag(xl(c, j)) + ai * real(xl(c, j))) + (alr * xi + ali * xr))
        end do
      end do
      if (pol == 2) then
        do j = 1, N
          ar = real(Bh(j, i)); ai = aimag(Bh(j, i))
          alr = real(real(Bl(j, i)), dp); ali = real(aimag(Bl(j, i)), dp)
          do c = 1, m
            xr = real(vh(c, j)); xi = aimag(vh(c, j))
            p = ar * xr; e = ieee_fma(ar, xr, -p)
            s2 = sr(c) - p; bb = s2 - sr(c); cr(c) = cr(c) + ((sr(c) - (s2 - bb)) + (-p - bb)) - e; sr(c) = s2
            p = ai * xi; e = ieee_fma(ai, xi, -p)
            s2 = sr(c) + p; bb = s2 - sr(c); cr(c) = cr(c) + ((sr(c) - (s2 - bb)) + (p - bb)) + e; sr(c) = s2
            cr(c) = cr(c) - ((ar * real(vl(c, j)) - ai * aimag(vl(c, j))) + (alr * xr - ali * xi))
            p = ar * xi; e = ieee_fma(ar, xi, -p)
            s2 = si(c) - p; bb = s2 - si(c); ci(c) = ci(c) + ((si(c) - (s2 - bb)) + (-p - bb)) - e; si(c) = s2
            p = ai * xr; e = ieee_fma(ai, xr, -p)
            s2 = si(c) - p; bb = s2 - si(c); ci(c) = ci(c) + ((si(c) - (s2 - bb)) + (-p - bb)) - e; si(c) = s2
            ci(c) = ci(c) - ((ar * aimag(vl(c, j)) + ai * real(vl(c, j))) + (alr * xi + ali * xr))
          end do
        end do
      end if
      do c = 1, m
        r(i, c) = cmplx(sr(c) + cr(c), si(c) + ci(c), dp)
      end do
      deallocate(sr, cr, si, ci)
    end do
  end subroutine

  subroutine qn_x(xh, xl) bind(C, name="qn_x")
    complex(c_double_complex), intent(out) :: xh(N, *), xl(N, *)
    integer :: i, c
    do c = 1, m
      do i = 1, N
        call split_hl(xq(i, c), xh(i, c), xl(i, c))
      end do
    end do
  end subroutine

  ! ------------------------------------------------------------ far field
  subroutine qn_far(nf, phi, c1, c2, fh, fl) bind(C, name="qn_far")
    ! only the columns c1..c2 (incidence angles) are computed; the other columns are not touched
    integer(c_int), value :: nf, c1, c2
    real(c_double), intent(in) :: phi(*)
    complex(c_double_complex), intent(inout) :: fh(nf, *), fl(nf, *)
    integer :: i, j, c
    real(qp) :: cf, sf, rn
    complex(qp) :: E_
    complex(qp), allocatable :: acc(:)
    !$omp parallel do private(i, j, c, cf, sf, rn, E_, acc)
    do i = 1, nf
      allocate(acc(m)); acc = 0
      cf = cos(real(phi(i), qp)); sf = sin(real(phi(i), qp))
      do j = 1, N
        E_ = exp(cmplx(0.0_qp, k * (cf * (ax(j) + ox(j)) + sf * (ay(j) + oy(j))), qp))
        if (pol == 2) then
          rn = cf * xp(2, j) - sf * xp(1, j)
          E_ = E_ * rn
        end if
        do c = c1, c2
          acc(c) = acc(c) + E_ * xq(j, c)
        end do
      end do
      do c = c1, c2
        if (pol == 1) then
          acc(c) = cmplx(0.0_qp, h / 4, qp) * acc(c)          ! -(h/4j) = j h/4
        else
          acc(c) = (k * h / 4) * acc(c)
        end if
        call split_hl(acc(c), fh(i, c), fl(i, c))
      end do
      deallocate(acc)
    end do
  end subroutine

  ! ------------------------------------------------------------ trigonometric interpolation of the density (fold N nodes, shifted grid)
  subroutine refine(fold, yf)
    integer, intent(in) :: fold
    complex(qp), intent(out) :: yf(N * fold, m)
    complex(qp), allocatable :: G(:), Fu(:), tmp(:)
    integer :: c, i, n2, Nu, mm
    real(qp) :: t0, tu0, ph
    if (fold == 1) then
      yf = xq; return
    end if
    Nu = N * fold; n2 = N / 2
    t0 = pi / N; tu0 = pi / Nu
    allocate(G(0:N-1), Fu(0:Nu-1), tmp(0:Nu-1))
    do c = 1, m
      call fftq(N, xq(:, c), G, -1)
      G = G / N
      Fu = 0
      do i = 0, n2 - 1                                         ! mm = 0 .. n2-1
        ph = -i * t0
        Fu(i) = G(i) * cmplx(cos(ph), sin(ph), qp)
      end do
      do i = 1, n2 - 1                                         ! mm = -i
        ph = i * t0
        Fu(Nu - i) = G(N - i) * cmplx(cos(ph), sin(ph), qp)
      end do
      ph = n2 * t0
      Fu(n2) = 0.5_qp * G(n2) * cmplx(cos(ph), -sin(ph), qp)
      Fu(Nu - n2) = 0.5_qp * G(n2) * cmplx(cos(ph), sin(ph), qp)
      do i = 0, Nu - 1
        mm = i
        if (i >= Nu / 2) mm = i - Nu
        ph = mm * tu0
        Fu(i) = Fu(i) * cmplx(cos(ph), sin(ph), qp)
      end do
      call fftq(Nu, Fu, tmp, 1)
      yf(:, c) = tmp
    end do
  end subroutine

  subroutine qn_refine(fold, yh, yl) bind(C, name="qn_refine")
    integer(c_int), value :: fold
    complex(c_double_complex), intent(out) :: yh(N * fold, *), yl(N * fold, *)
    complex(qp), allocatable :: yf(:,:)
    integer :: i, c
    allocate(yf(N * fold, m))
    call refine(fold, yf)
    do c = 1, m
      do i = 1, N * fold
        call split_hl(yf(i, c), yh(i, c), yl(i, c))
      end do
    end do
  end subroutine

  ! ------------------------------------------------------------ near field (scattered)
  subroutine qn_near(np_, X, Y, fold, uh, ul) bind(C, name="qn_near")
    integer(c_int), value :: np_, fold
    real(c_double), intent(in) :: X(*), Y(*)
    complex(c_double_complex), intent(out) :: uh(np_, *), ul(np_, *)
    complex(qp), allocatable :: yf(:,:), acc(:)
    real(qp), allocatable :: t_(:), ax_(:), ay_(:), ox_(:), oy_(:), xp_(:,:), xpp_(:,:)
    integer :: Nu, i, j, c
    real(qp) :: dx, dy, r, kr, hu, gg
    complex(qp) :: ker
    Nu = N * fold
    allocate(yf(Nu, m), t_(Nu), ax_(Nu), ay_(Nu), ox_(Nu), oy_(Nu), xp_(2, Nu), xpp_(2, Nu))
    call refine(fold, yf)
    call make_nodes(Nu, fold, t_, ax_, ay_, ox_, oy_, xp_, xpp_)
    hu = 2 * pi / Nu
    !$omp parallel do schedule(dynamic, 4) private(i, j, c, dx, dy, r, kr, gg, ker, acc)
    do i = 1, np_
      allocate(acc(m)); acc = 0
      do j = 1, Nu
        dx = real(X(i), qp) - (ax_(j) + ox_(j)); dy = real(Y(i), qp) - (ay_(j) + oy_(j))
        r = sqrt(dx * dx + dy * dy); kr = k * r
        if (pol == 1) then
          ker = cmplx(-0.25_qp * bessel_y0(kr), -0.25_qp * bessel_j0(kr), qp)
        else
          gg = (xp_(2, j) * dx - xp_(1, j) * dy) / r
          ker = (-0.25_qp * k * gg) * cmplx(bessel_y1(kr), bessel_j1(kr), qp)
        end if
        do c = 1, m
          acc(c) = acc(c) + ker * yf(j, c)
        end do
      end do
      do c = 1, m
        if (pol == 1) then
          acc(c) = -hu * acc(c)
        else
          acc(c) = hu * acc(c)
        end if
        call split_hl(acc(c), uh(i, c), ul(i, c))
      end do
      deallocate(acc)
    end do
  end subroutine
  subroutine qn_to_nodes(Nt, yh, yl) bind(C, name="qn_to_nodes")
    ! Trigonometric interpolation of the solved density on a shifted grid of Nt nodes: t_i = (i - 1/2) 2 pi / Nt (direct sum, O(Nt N m)).
    ! Used when the levels are not nested (the condition N_q = K N_t with odd K does not hold).  y(t) = G_0 + sum_{mm=1}^{n2-1} [G_mm z^mm + G_{-mm} conj(z)^mm] + G_n2 cos(n2 th),
    ! z = exp(i th), th = t - t0, t0 = pi / N,  G = fft(x) / N.
    integer(c_int), value :: Nt
    complex(c_double_complex), intent(out) :: yh(Nt, *), yl(Nt, *)
    complex(qp), allocatable :: G(:,:), acc(:)
    complex(qp) :: z, zp
    real(qp) :: th
    integer :: i, c, mm, n2
    n2 = N / 2
    allocate(G(0:N-1, m))
    do c = 1, m
      call fftq(N, xq(:, c), G(:, c), -1)
    end do
    G = G / N
    !$omp parallel do private(i, c, mm, z, zp, th, acc)
    do i = 1, Nt
      allocate(acc(m))
      th = (i - 0.5_qp) * 2 * pi / Nt - pi / N
      z = cmplx(cos(th), sin(th), qp); zp = 1
      acc = G(0, :)
      do mm = 1, n2 - 1
        zp = zp * z
        do c = 1, m
          acc(c) = acc(c) + G(mm, c) * zp + G(N - mm, c) * conjg(zp)
        end do
      end do
      do c = 1, m
        acc(c) = acc(c) + G(n2, c) * cos(n2 * th)
        call split_hl(acc(c), yh(i, c), yl(i, c))
      end do
      deallocate(acc)
    end do
  end subroutine
end module qnys
"""

_LIB = None


def _compile():
    """Compiles the Fortran source (not again when the digest of the source is unchanged). Returns: path of the shared library."""
    digest = hashlib.sha256(SOURCE.encode()).hexdigest()[:16]
    root = os.environ.get("CYLSCAT_QUAD_BUILD") or os.path.join(tempfile.gettempdir(), "cylscat_qnys")
    os.makedirs(root, exist_ok=True)
    so = os.path.join(root, f"qnys_{digest}.dylib" if sys.platform == "darwin" else f"qnys_{digest}.so")
    if not os.path.exists(so):
        f90 = os.path.join(root, f"qnys_{digest}.f90")
        open(f90, "w").write(SOURCE)
        command = ["gfortran", "-O2", "-ffp-contract=off", "-fopenmp", "-shared", "-fPIC", "-J", root, f90, "-o", so]
        r = subprocess.run(command, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("gfortran compilation failed (compiler output below):\n" + r.stderr[-3000:])
    return so


def library():
    global _LIB
    if _LIB is None:
        L = ctypes.CDLL(_compile())
        for name in ("qn_select", "qn_geo", "qn_build", "qn_rhs", "qn_step", "qn_x", "qn_far", "qn_near", "qn_refine", "qn_matrix", "qn_free", "qn_node", "qn_fft_test",
                     "qn_bessel", "qn_threads", "qn_to_nodes"):
            getattr(L, name).restype = None
        _LIB = L
    return _LIB


def _p(a, ctype):
    return a.ctypes.data_as(ctypes.POINTER(ctype))


CD, CI = ctypes.c_double, ctypes.c_int


class Quad:
    """Quadruple-precision Nystrom for one (case geometry, ka, polarization). Only ONE instance lives at a time (Fortran module state).
    pol = "TM" | "TE" | "both" (the kernels of both polarizations are built together, with shared Bessel values; then `select("TM")` / `select("TE")`)."""

    def __init__(self, geometry, ka, pol, p=16, threads=6):
        self.L = library()
        self.L.qn_threads(CI(int(threads)))
        self.pol = pol
        self.ka = float(ka)
        kind = geometry["kind"]
        V = np.zeros((1, 2)); ac = np.zeros(1); bs = np.zeros(1); ctr = np.zeros(2); M = 0; nh = 0; b_a = 0.0; scale = 0.0
        if kind == "circle":
            t = 1
        elif kind == "ellipse":
            t = 2; b_a = float(geometry["b_a"])
        elif kind == "fourier":
            t = 3
            ac = np.ascontiguousarray(geometry["ac"], float); nh = len(ac)
            bs = np.ascontiguousarray(geometry.get("bs") or np.zeros(nh), float)
            ctr = np.ascontiguousarray(geometry.get("center", (0.0, 0.0)), float); scale = float(geometry.get("scale", 1.0))
        elif kind == "polygon":
            t = 4
            V = np.ascontiguousarray(geometry["vertices"], float); M = len(V)
        else:
            raise ValueError(kind)
        self.kind, self.M = t, M
        self.L.qn_geo(CI(t), CD(self.ka), CI(M), _p(V, CD), CI(int(p)), CD(b_a), CI(nh), _p(ac, CD), _p(bs, CD), _p(ctr, CD), CD(scale))
        self.N = 0; self.m = 0

    def build(self, N, n_edge=None, eta_fold=1.0):
        """Builds the level: N nodes (`n_edge` per edge for a polygon), η = eta_fold · k."""
        nk = np.ascontiguousarray(n_edge if n_edge is not None else [0], dtype=np.int32)
        if self.kind == 4:
            assert len(nk) == self.M and int(nk.sum()) == int(N), (nk, N)
        assert N % 2 == 0
        self.L.qn_build(CI(dict(TM=1, TE=2, both=3)[self.pol]), CI(int(N)), _p(nk, CI), CD(float(eta_fold)))
        self.N = int(N); self.m = 0

    def select(self, pol):
        """Active polarization (when built with pol = "both")."""
        self.L.qn_select(CI(1 if pol == "TM" else 2)); self.m = 0

    def node(self):
        x = np.zeros(self.N); y = np.zeros(self.N); spd = np.zeros(self.N)
        self.L.qn_node(_p(x, CD), _p(y, CD), _p(spd, CD))
        return x, y, spd

    def matrix(self, which=1):
        A = np.zeros((self.N, self.N), complex, order="F")
        self.L.qn_matrix(CI(which), _p(A, CD))
        return A

    def solve(self, phi0, lu_apply, iterations=8, target=1e-27, quad_residual=False, write=None):
        """A_q x = b_q by iterative refinement. lu_apply(r) → A⁻¹ r (double-precision preconditioner). Returns: residual and correction history."""
        phi0 = np.ascontiguousarray(np.atleast_1d(phi0), float)
        m = len(phi0); N = self.N
        b = np.zeros((N, m), complex, order="F")
        self.L.qn_rhs(CI(m), _p(phi0, CD), _p(b, CD))
        self.m = m
        bn = np.max(np.abs(b), axis=0)
        d = np.asfortranarray(lu_apply(b))
        history = []
        r = np.zeros((N, m), complex, order="F")
        xn = np.max(np.abs(d), axis=0)
        for it in range(iterations):
            self.L.qn_step(_p(np.asfortranarray(d), CD), _p(r, CD), CI(1 if quad_residual else 0))
            res = float(np.max(np.max(np.abs(r), axis=0) / bn))
            corr = float(np.max(np.max(np.abs(d), axis=0) / xn))
            history.append(dict(step=it, residual=res, correction=corr))
            if write:
                write(f"      refinement {it}: relative residual {res:.2e}, last correction / solution {corr:.2e}")
            if res < target:
                break
            if it >= 2 and res > 0.5 * history[-2]["residual"]:
                break                                             # stalled (double-double floor)
            d = np.asfortranarray(lu_apply(r))
        self.history = history
        return history

    def _pair(self, f, *arg, size):
        h = np.zeros(size, complex, order="F"); l = np.zeros(size, complex, order="F")
        f(*arg, _p(h, CD), _p(l, CD))
        return h, l

    def x(self):
        return self._pair(self.L.qn_x, size=(self.N, self.m))

    def far(self, phi, columns=None):
        """Far field f(phi; incidence-angle column). columns = (c1, c2) (zero based, c2 excluded): only these columns are computed; returns (len(phi), c2 − c1)."""
        phi = np.ascontiguousarray(phi, float)
        c1, c2 = (0, self.m) if columns is None else columns
        h, l = self._pair(self.L.qn_far, CI(len(phi)), _p(phi, CD), CI(c1 + 1), CI(c2), size=(len(phi), self.m))
        return np.ascontiguousarray(h[:, c1:c2]), np.ascontiguousarray(l[:, c1:c2])

    def near(self, X, Y, fold):
        X = np.ascontiguousarray(np.ravel(X), float); Y = np.ascontiguousarray(np.ravel(Y), float)
        return self._pair(self.L.qn_near, CI(len(X)), _p(X, CD), _p(Y, CD), CI(int(fold)), size=(len(X), self.m))

    def refine(self, fold):
        return self._pair(self.L.qn_refine, CI(int(fold)), size=(self.N * int(fold), self.m))

    def to_nodes(self, Nt):
        """Trigonometric interpolation of the density on a shifted grid of Nt nodes (direct sum)."""
        return self._pair(self.L.qn_to_nodes, CI(int(Nt)), size=(int(Nt), self.m))

    def free(self):
        self.L.qn_free()


def engine_nystrom(geometry, ka, pol, N, n_edge=None, eta_fold=1.0, p=16, threads=4, block=256, store=False):
    """Double-precision Nystrom of the engine at the given level (N, n_edge per edge). Here it is ONLY the preconditioner (LU) and gives the node
    spacing for `fold_select`; it does not determine the reference solution."""
    root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
    if root not in sys.path:
        sys.path.append(root)
    from cylscat.engine.bie.geometry import geo_build, GeneralPolygon
    from cylscat.engine.bie.nystrom2d import Nystrom
    K = 2 * np.pi
    geo = geo_build(geometry, ka / K, p)
    if isinstance(geo, GeneralPolygon):
        geo.n_edge = np.asarray(n_edge, int)
        assert int(geo.n_edge.sum()) == int(N)
    return Nystrom(geo, K, int(N), eta=eta_fold * K, pole=(pol,), store=store, block=block, threads=threads)


def lu_solver(ny, pol):
    from scipy.linalg import lu_solve
    lu = ny.lu[pol]
    return lambda r: lu_solve(lu, r, check_finite=False)


def diff(A, B):
    """A (double-precision array) − B (hi, lo pair): (A − B_hi) − B_lo; when A ≈ B_hi the first subtraction is exact."""
    return (np.asarray(A) - B[0]) - B[1]


def diff_cc(A, B):
    """Difference of two (hi, lo) pairs."""
    return (A[0] - B[0]) + (A[1] - B[1])


def rel_column(D, B):
    """Relative L2 column by column: ‖D[:, j]‖ / ‖B[:, j]‖ (B the reference; its hi part suffices). Returns: array over the columns."""
    Bh = B[0] if isinstance(B, tuple) else B
    return np.linalg.norm(D, axis=0) / np.linalg.norm(Bh, axis=0)
