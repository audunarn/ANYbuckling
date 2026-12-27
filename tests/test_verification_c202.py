'''
Regression tests for the DNV-RP-C202 (January 2013) findings of the 2026-12-27 verification.

Expected values come from hand calculations written here from the equations of the RP, or from a property the
standard requires (a full cylinder is the envelope of its two bending extremes, rings are not axial members, fak is
the axial stress at which sigma_j = fks). None of them is taken from the code. Units in the hand part: N, mm, MPa.
'''
import math
from collections import namedtuple

import pytest

from anybuckling import CylStru
from anybuckling.conversions import helper_cylinder_stress_to_force_to_stress
from anybuckling.prescriptive.cylinders import CylinderAndCurvedPlate

pytestmark = pytest.mark.filterwarnings('ignore:set_end_cap_pressure_included_in_stress')

E, NU, G = 210000.0, 0.3, 80769.2
FULL = ['Unstiffened shell', 'Longitudinal Stiffened shell', 'Ring Stiffened shell', 'Orthogonally Stiffened shell']
PANEL = ['Unstiffened panel', 'Longitudinal Stiffened panel', 'Ring Stiffened panel', 'Orthogonally Stiffened panel']
CONE = 'Unstiffened conical shell'
Sec = namedtuple('Sec', 'h tw b tf kind', defaults=('T',))
STF = Sec(160, 10, 80, 12)
RING = Sec(300, 15, 150, 20)


# ---------------------------------------------------------------------------------------------------------
# Hand calculations straight from DNV-RP-C202 (2013)
# ---------------------------------------------------------------------------------------------------------
def coefficient(psi, xi, rho):
    return math.hypot(psi, rho * xi)                                            # (3.3.2), (3.4.2), (3.6.4)


def k_e(t, width):
    return math.pi ** 2 * E / (12 * (1 - NU ** 2)) * (t / width) ** 2           # (3.3.1), (3.4.1), (3.6.3)


def curvature(r, t, width):
    return width ** 2 / (r * t) * math.sqrt(1 - NU ** 2)                        # (3.3.3), (3.4.3)


def cylinder_fe(r, t, l, hydrostatic=False):
    '''Table 3-2, (3.4.4), (3.4.5): fEa, fEm, fEh, fEt.'''
    Z, k = curvature(r, t, l), k_e(t, l)
    fea = coefficient(1, 0.702 * Z, 0.5 * (1 + r / (150 * t)) ** -0.5) * k
    fem = coefficient(1, 0.702 * Z, 0.5 * (1 + r / (300 * t)) ** -0.5) * k
    feh = coefficient(2 if hydrostatic else 4, 1.04 * math.sqrt(Z), 0.6) * k
    fet = coefficient(5.34, 0.856 * Z ** 0.75, 0.6) * k
    if l / r > 2.25 * math.sqrt(r / t):
        feh = 0.25 * E * (t / r) ** 2
    if l / r > 3.85 * math.sqrt(r / t):
        fet = 0.25 * E * (t / r) ** 1.5
    return fea, fem, feh, fet


def panel_fe(r, t, l, s):
    '''Table 3-1, one coefficient for axial and bending stress.'''
    Z, k, q = curvature(r, t, s), k_e(t, s), s / l
    fea = coefficient(4, 0.702 * Z, 0.5 * (1 + r / (150 * t)) ** -0.5) * k
    feh = coefficient((1 + q ** 2) ** 2, 1.04 * q * math.sqrt(Z), 0.6) * k
    fet = coefficient(5.34 + 4 * q ** 2, 0.856 * math.sqrt(q) * Z ** 0.75, 0.6) * k
    return fea, fea, feh, fet


def gamma_m(lam):
    return 1.15 if lam < 0.5 else 0.85 + 0.6 * lam if lam <= 1 else 1.45        # (3.1.3)


Point = namedtuple('Point', 'j fks gamma uf')


def strength(fy, fe, a, m, h, tau, als=False):
    '''One point of the shell, (3.1.1)-(3.2.6). ALS: gammaM divided by 1.15 (convention of the package).'''
    x = a + m
    j = math.sqrt(x * x - x * h + h * h + 3 * tau * tau)
    lam2 = fy / j * (max(-a, 0) / fe[0] + max(-m, 0) / fe[1] + max(-h, 0) / fe[2] + tau / fe[3])
    gamma = gamma_m(math.sqrt(lam2)) / (1.15 if als else 1)
    fks = fy / math.sqrt(1 + lam2 ** 2)
    return Point(j, fks, gamma, j * gamma / fks)


def bisect_fak(fy, fe, m, h, tau):
    '''fak by the search described in 3.8.2: largest compression with sigma_j <= fks; starts feasible at zero.'''
    assert strength(fy, fe, 0, m, h, tau).j <= strength(fy, fe, 0, m, h, tau).fks
    lo, hi = 0.0, fy
    for _ in range(100):
        mid = (lo + hi) / 2
        p = strength(fy, fe, -mid, m, h, tau)
        lo, hi = (mid, hi) if p.j <= p.fks else (lo, mid)
    return lo


def area(sec):
    return sec.h * sec.tw + sec.b * sec.tf


def with_plate(sec, t, width):
    '''Distance shell surface (outside) to centroid, and moment of inertia, with a plate flange of given width.'''
    parts = [(width, t, t / 2), (sec.tw, sec.h, t + sec.h / 2), (sec.b, sec.tf, t + sec.h + sec.tf / 2)]
    A = sum(b * d for b, d, _ in parts)
    z = sum(b * d * y for b, d, y in parts) / A
    return z, sum(b * d ** 3 / 12 + b * d * (y - z) ** 2 for b, d, y in parts)


def torsion_ft(sec, t, pitch, lT, fy, eta):
    '''(3.9.1)-(3.9.5), (3.9.10) for a flanged section; bulb: flange flush with one web side, eccentric by ef.'''
    h, tw, b, tf, kind = sec
    ef = 0 if kind == 'T' else (b - tw) / 2
    It = (h * tw ** 3 + b * tf ** 3) / 3
    Ipo = h * tw * (h ** 2 / 3 + tw ** 2 / 12) + b * tf * ((h + tf / 2) ** 2 + tf ** 2 / 12 + b ** 2 / 12 + ef ** 2)
    Aw, Af = h * tw, b * tf
    Iz = h * tw ** 3 / 12 + tf * b ** 3 / 12 + ef ** 2 * Aw * Af / (Aw + Af)
    C = h / pitch * (t / tw) ** 3 * math.sqrt(max(0, 1 - eta))
    beta = (3 * C + 0.2) / (C + 0.2)
    fet = beta * G * It / Ipo + math.pi ** 2 * E * (h + tf / 2) ** 2 * Iz / (Ipo * lT ** 2)
    lam = math.sqrt(fy / fet)
    if lam <= 0.6:
        return fy
    q = 1 + 0.35 * (lam - 0.6) + lam ** 2
    return fy * (q - math.sqrt(q ** 2 - 4 * lam ** 2)) / (2 * lam ** 2)


def hand_stiffener(r, t, l, s, sec, fy, shell, a, m, h, tau, fT, als=False):
    '''Panel stiffener buckling 3.6.3 at one point: se (3.6.7) and utilisation.'''
    se = s * shell.fks * abs(a + m) / (shell.j * fy)
    ratio = (area(sec) + s * t) / (area(sec) + se * t)                          # 3.6.3.1
    _, I = with_plate(sec, t, se)
    ac = 12 * (1 - NU ** 2) * I / (s * t ** 3)                                  # (3.6.6)
    Z, k = curvature(r, t, l), k_e(t, l)
    fea = coefficient((1 + ac) / (1 + area(sec) / (se * t)), 0.702 * Z, 0.5) * k
    fet = coefficient(5.34 + 1.82 * (l / s) ** (4 / 3) * ac ** (1 / 3), 0.856 * Z ** 0.75, 0.6) * k
    feh = coefficient(2 * (1 + math.sqrt(1 + ac)), 1.04 * math.sqrt(Z), 0.6) * k
    return se, strength(fT, (fea, fea, feh, fet), a * ratio, m * ratio, h, tau, als).uf


def column_section(r, t, sec=None, n=0):
    '''Area and moment of inertia of the complete section (3.8.1), n equally spaced stiffeners inside.'''
    A, I = 2 * math.pi * r * t, math.pi * r * t * (r ** 2 + t ** 2 / 4)
    if n:
        e = (sec.h * sec.tw * sec.h / 2 + sec.b * sec.tf * (sec.h + sec.tf / 2)) / area(sec)
        I += n / 2 * area(sec) * (r - t / 2 - e) ** 2                           # own inertia (< 1e-4) neglected
        A += n * area(sec)
    return A, I


def hand_column(A, I, kL, a, m, fak, gamma):
    fE = math.pi ** 2 * E * I / (kL ** 2 * A)                                   # (3.8.3)
    lam = math.sqrt(fak / fE)                                                   # (3.8.7)
    fkc = (1 - 0.28 * lam ** 2) * fak if lam <= 1.34 else 0.9 * fak / lam ** 2  # (3.8.5), (3.8.6)
    return fE, gamma * (-a / fkc + abs(m) / (1 - (-a) / fE) / fak)              # (3.8.2)


def ring_leo(r, t, l):
    b = l / (1.56 * math.sqrt(r * t))                                           # (2.2.11)
    return l / b * (math.cosh(2 * b) - math.cos(2 * b)) / (math.sinh(2 * b) + math.sin(2 * b))  # (2.2.13)


# ---------------------------------------------------------------------------------------------------------
def build(domain, r=2000, t=20, l=3000, L=18000, s=500, k=1.0, fy=355, S=STF, R=RING, endcap=True, als=False, e=E):
    c = CylStru(domain)
    c.set_material(fy, e, 1.15, NU)
    if domain == CONE:
        c.set_conical_shell_geometry(1500, 3000, 4500, t)
    else:
        c.set_shell_geometry(r, t, l, L)
        c.set_panel_spacing(s)
        c.set_length_between_girder(l)
    if 'Longitudinal' in domain or 'Orthogonally' in domain:
        c.set_longitudinal_stiffener(*S, s)
    if 'Ring' in domain:
        c.set_ring_stiffener(*R, l)
    if 'Orthogonally' in domain:
        c.set_ring_girder(*R, l)
    c.set_imperfection()
    c.set_fabrication_method()
    c.set_end_cap_pressure_included_in_stress(endcap)
    c.set_uls_or_als('ALS' if als else 'ULS')
    c.set_shell_buckling_parmeters(k)
    return c


def shell_uf(c):
    res = c.get_buckling_results()
    return res['Unstiffened shell'] if res['Unstiffened conical shell'] is None else res['Unstiffened conical shell']


def accepted(c):
    return c._CylinderMain.get_utilization_factors(optimizing=True)[0]


def column_data(c):
    return c._CylinderMain.column_buckling()


# ---------------------------------------------------------------------------------------------------------
# V01: the design pressure acts at every station of a cone (4.2.2), (4.2.4), 4.3.1
# ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('N, p', [(-178.822589, -0.30), (0.0, -0.30), (-5000.0, -0.10), (3000.0, 0.8)])
def test_v01_cone_pressure_acts_at_every_station(N, p):
    c = build(CONE)
    c.set_conical_forces(Nsd=N, psd=p)
    res = c.get_buckling_results()

    cos_a = 4500 / math.hypot(4500, 1500)
    te = 20 * cos_a
    fe = cylinder_fe((1500 + 3000) / (2 * cos_a), 20, 4500 / cos_a)             # (4.3.1), (4.3.2)
    ufs = []
    for i in range(101):
        r = 1500 + 15 * i
        a = p * r / (2 * te) + N * 1000 / (2 * math.pi * r * te)                # (4.2.2)
        ufs.append(strength(355, fe, a, 0, p * r / te, 0).uf)                   # (4.2.4)
    assert res['Unstiffened conical shell'] == pytest.approx(max(ufs), rel=1e-9)
    detail = res['Unstiffened conical shell detailed']
    assert detail['governing radius'] == pytest.approx(1.5 + 0.015 * ufs.index(max(ufs)))
    if N == -178.822589:
        assert max(ufs) == pytest.approx(1.567033, abs=1e-6)                    # independent reference value
    assert c._CylinderMain.psd == pytest.approx(p * 1e6)                        # the input is not changed


# ---------------------------------------------------------------------------------------------------------
# V02/V17: both bending extremes; net tension gives the yield utilisation
# ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('m', [140, -140])
@pytest.mark.parametrize('domain', FULL + [CONE])
def test_v02_tension_extreme_of_a_full_circumference(domain, m):
    c = build(domain)
    c.set_stresses(sasd=181, smsd=m)
    # sigma_j = 181 + 140 = 321 at the tensioned generator, lambda_s = 0, fks = fy
    expected = 321 * 1.15 / 355
    if 'Ring' in domain:
        # (2.2.9) with p = 0 adds a hoop stress midway between the rings
        b = 3000 / (1.56 * math.sqrt(2000 * 20))
        zeta = max(0, 2 * (math.sinh(b) * math.cos(b) + math.cosh(b) * math.sin(b)) /
                   (math.sinh(2 * b) + math.sin(2 * b)))
        alpha = area(RING) / (ring_leo(2000, 20, 3000) * 20)
        h = alpha * zeta / (1 + alpha) * 0.3 * 321
        expected = math.sqrt(321 ** 2 - 321 * h + h * h) * 1.15 / 355
    assert shell_uf(c) == pytest.approx(expected, rel=1e-9)
    assert not accepted(c)


@pytest.mark.parametrize('domain', FULL + PANEL + [CONE])
def test_v02_pure_tension_gives_yield_utilisation(domain):
    c = build(domain, l=6000)                                                   # long bay: zeta = 0 in (2.2.10)
    c.set_stresses(sasd=300)
    assert shell_uf(c) == pytest.approx(300 * 1.15 / 355, rel=1e-6)


def test_v17_trial_stress_through_zero_does_not_raise():
    c = build('Unstiffened shell')
    c.set_stresses(sasd=180, smsd=140)
    assert shell_uf(c) == pytest.approx(320 * 1.15 / 355, rel=1e-9)


@pytest.mark.parametrize('domain', FULL + PANEL + [CONE])
def test_v17_unloaded_structure_has_zero_utilisation(domain):
    c = build(domain)
    c.set_stresses()
    assert shell_uf(c) == 0
    assert accepted(c)


@pytest.mark.parametrize('a, m, tau, p', [(181, 140, 0, 0), (-60, 90, 20, -0.4), (-120, 60, 10, 0), (40, -100, 30, 0.3)])
@pytest.mark.parametrize('full, panel', [(FULL[1], PANEL[1]), (FULL[3], PANEL[3])])
def test_v02_full_cylinder_is_the_envelope_of_its_two_bending_extremes(full, panel, a, m, tau, p):
    def ufs(domain, sm):
        c = build(domain)
        c.set_stresses(sasd=a, smsd=sm, tTsd=tau, psd=p)
        res = c.get_buckling_results()
        return res['Unstiffened shell'], res['Longitudinal stiffened shell']
    tension, compression = ufs(panel, abs(m)), ufs(panel, -abs(m))
    assert ufs(full, m) == pytest.approx([max(tension[0], compression[0]), max(tension[1], compression[1])], rel=1e-9)


@pytest.mark.parametrize('a, m', [(-100, 60), (-100, -60), (80, -120), (150, 50)])
def test_v02_panel_keeps_its_own_side(a, m):
    expected = strength(355, panel_fe(2000, 20, 3000, 500), a, m, -0.3 * 2000 / 20, 15).uf
    for domain in (PANEL[0], PANEL[1], PANEL[3]):
        c = build(domain)
        c.set_stresses(sasd=a, smsd=m, tTsd=15, psd=-0.3)
        assert shell_uf(c) == pytest.approx(expected, rel=1e-9)


def test_v02_longitudinal_stiffener_yields_at_the_tension_extreme():
    stocky = Sec(100, 14, 120, 14)                                              # lambda_T <= 0.6
    c = build(FULL[1], l=1500, S=stocky)
    c.set_stresses(sasd=181, smsd=140)
    # Uniaxial tension: sigma_j = |sigma_x| and fks = fy in (3.6.7), so se = s and the utilisation is that of yield.
    assert torsion_ft(stocky, 20, 500, 1500, 355, 1.0) == 355
    assert c.get_buckling_results()['Longitudinal stiffened shell'] == pytest.approx(321 * 1.15 / 355, rel=1e-9)


def test_v02_ring_stress_at_the_tension_extreme():
    c = build(FULL[2])
    c.set_stresses(sasd=10, smsd=80, psd=-0.5)
    alpha = area(RING) / (ring_leo(2000, 20, 3000) * 20)
    rf = 2000 - 10 - 320
    expected = (-0.5 * 2000 / 20 - 0.3 * 90) / (1 + alpha) * 2000 / rf          # (2.2.15) with sigma_x = 10 + 80
    assert c._CylinderMain.shell_buckling()['shRsd'][0] == pytest.approx(expected, rel=1e-9)


# ---------------------------------------------------------------------------------------------------------
# V03: axial and bending stress are clipped separately (3.2.4), (3.2.5)
# ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('a, m', [(-200, 15), (60, -200)])
def test_v03_axial_and_bending_compression_are_not_cancelled(a, m):
    c = build(PANEL[0], r=4000, t=16, l=2500, s=720)
    c.set_stresses(sasd=a, smsd=m)
    expected = strength(355, panel_fe(4000, 16, 2500, 720), a, m, 0, 0).uf
    if a == -200:
        assert expected == pytest.approx(1.027954, abs=1e-6)                    # independent reference value
    assert shell_uf(c) == pytest.approx(expected, rel=1e-9)


def test_v03_compression_cancelled_by_bending_uses_the_limit_of_3_2_2():
    c = build(PANEL[0], r=4000, t=16, l=2500, s=720)
    c.set_stresses(sasd=-200, smsd=200)
    # sigma_j -> 0: gammaM sigma_j/fks -> 1.45*sigma_a0/fEa
    assert shell_uf(c) == pytest.approx(1.45 * 200 / panel_fe(4000, 16, 2500, 720)[0], rel=1e-9)


# ---------------------------------------------------------------------------------------------------------
# V05: compression at or above the Euler stress
# ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('m', [30, 0])
@pytest.mark.parametrize('domain', FULL)
def test_v05_compression_above_euler_stress_fails(domain, m):
    c = build(domain, r=1000, t=16, l=2500, L=100000)
    n = math.floor(2 * math.pi * 1000 / 500) if domain in (FULL[1], FULL[3]) else 0
    A, I = column_section(1000, 16, STF, n)
    fE = math.pi ** 2 * E * I / (100000 ** 2 * A)
    assert 90 < fE < 104
    c.set_stresses(sasd=-1.01 * fE, smsd=m)
    res = c.get_buckling_results()
    assert res['Column stability UF'] == math.inf
    assert res['Column stability check'] is False
    assert not accepted(c)


# ---------------------------------------------------------------------------------------------------------
# V06: rings are not axial members of the column section
# ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('domain', [FULL[2], FULL[3]])
def test_v06_column_section_does_not_depend_on_the_rings(domain):
    ufs = []
    for ring in (Sec(150, 15, 60, 10), RING):
        c = build(domain, r=1200, l=3000, L=120000, R=ring)
        c.set_stresses(sasd=-60)
        ufs.append(c.get_buckling_results()['Column stability UF'])
    assert ufs[0] == pytest.approx(ufs[1], rel=1e-5)                            # zeta of (2.2.10) is about 1e-5
    if domain == FULL[2]:
        fe = cylinder_fe(1200, 20, 3000)
        fak = 355 / math.sqrt(1 + (355 / fe[0]) ** 2)                           # (3.8.8) without hoop stress
        A, I = column_section(1200, 20)
        _, expected = hand_column(A, I, 120000, -60, 0, fak, strength(355, fe, -60, 0, 0, 0).gamma)
        assert ufs[0] == pytest.approx(expected, rel=1e-5)


# ---------------------------------------------------------------------------------------------------------
# V07: eta of (3.9.11) from one shell check
# ---------------------------------------------------------------------------------------------------------
def test_v07_torsional_strength_uses_fks_of_the_selected_shell_check():
    sec = Sec(220, 10, 80, 12)
    c = build(FULL[1], r=2200, l=4000, fy=235, S=sec, als=True)
    c.set_stresses(sasd=-192, tTsd=10)
    shell = strength(235, panel_fe(2200, 20, 4000, 500), -192, 0, 0, 10, als=True)
    fT = torsion_ft(sec, 20, 500, 4000, 235, shell.j / shell.fks)
    assert fT == pytest.approx(200.221, abs=0.01)                               # independent reference value
    assert column_data(c)['fT'] == pytest.approx(fT, rel=1e-6)
    _, uf = hand_stiffener(2200, 20, 4000, 500, sec, 235, shell, -192, 0, 0, 10, fT, als=True)
    assert uf > 1
    assert c.get_buckling_results()['Longitudinal stiffened shell'] == pytest.approx(uf, rel=1e-6)


def test_v07_reference_stiffened_cylinder(cylinder_builder):
    '''Hand value for the case pinned in test_cylinders.py.'''
    bulb = Sec(232, 12, 49, 28, 'bulb')
    s, tau, h = 680.367, 78.2986, -3.8934
    shell = strength(355, panel_fe(6500, 19, 3300, s), -137.557, 0, h, tau)
    fT = torsion_ft(bulb, 19, s, 3300, 355, shell.j / shell.fks)
    _, uf = hand_stiffener(6500, 19, 3300, s, bulb, 355, shell, -137.557, 0, h, tau, fT)
    assert cylinder_builder(FULL[1]).get_buckling_results()['Longitudinal stiffened shell'] == \
        pytest.approx(uf, rel=1e-6)


# ---------------------------------------------------------------------------------------------------------
# V08, V14: l/s < 1, the circular cylinder route (3.3.2) is used in all checks. V24: upper root of fak
# ---------------------------------------------------------------------------------------------------------
def test_v08_column_uses_material_factor_and_strength_of_the_selected_route():
    c = build(FULL[1], r=2200, l=400, s=550, L=120000, k=2)
    c.set_stresses(sasd=-61, tTsd=10)
    fe = cylinder_fe(2200, 20, 400)
    fak = bisect_fak(355, fe, 0, 0, 10)
    A, I = column_section(2200, 20, STF, 25)
    _, expected = hand_column(A, I, 240000, -61, 0, fak, strength(355, fe, -61, 0, 0, 10).gamma)
    assert expected == pytest.approx(1.028639, rel=2e-3)                        # independent reference value
    assert c.get_buckling_results()['Column stability UF'] == pytest.approx(expected, rel=2e-3)


@pytest.mark.parametrize('kwargs', [dict(), dict(endcap=False), dict(r=1500, l=60000, L=60000)])
def test_v08_v24_fak_is_the_upper_root_with_the_strengths_of_the_shell_check(kwargs):
    c = build(FULL[2], **kwargs)
    c.set_stresses(sasd=-40, smsd=25, tTsd=12, psd=-0.05)
    r, l = kwargs.get('r', 2000), kwargs.get('l', 3000)
    fe = cylinder_fe(r, 20, l, hydrostatic=not kwargs.get('endcap', True))
    data = c._CylinderMain.unstiffened_shell()
    h = -0.05 * r / 20
    b = l / (1.56 * math.sqrt(r * 20))
    assert b > 2.36                                                             # zeta = 0 in (2.2.9)
    assert data['max axial stress - 3.4.2 Shell buckling'] == \
        pytest.approx(bisect_fak(355, fe, -25, h, 12), rel=1e-9)


def test_v24_curved_panel_fak_is_the_upper_root():
    c = build(FULL[1])
    c.set_stresses(sasd=-40, smsd=25, tTsd=12, psd=-0.05)
    expected = bisect_fak(355, panel_fe(2000, 20, 3000, 500), -25, -5, 12)
    assert c._CylinderMain.unstiffened_shell()['max axial stress - 3.3 Unstifffed curved panel'] == \
        pytest.approx(expected, rel=1e-9)


def test_v24_reference_stiffened_cylinder_column(cylinder_builder):
    '''Hand value for the case pinned in test_cylinders.py.'''
    fe = panel_fe(6500, 19, 3300, 680.367)
    fak = bisect_fak(355, fe, 0, -3.8934, 78.2986)
    A, I = column_section(6500, 19, Sec(232, 12, 49, 28, 'bulb'), 60)
    _, expected = hand_column(A, I, 20000, -137.557, 0, fak,
                              strength(355, fe, -137.557, 0, -3.8934, 78.2986).gamma)
    assert cylinder_builder(FULL[1]).get_buckling_results()['Column stability UF'] == \
        pytest.approx(expected, rel=1e-6)


def test_v14_effective_width_uses_the_selected_route():
    c = build(FULL[1], r=2200, l=400, s=550)
    c.set_stresses(sasd=-100, tTsd=10)
    shell = strength(355, cylinder_fe(2200, 20, 400), -100, 0, 0, 10)
    fT = torsion_ft(STF, 20, 550, 400, 355, shell.j / shell.fks)
    se, uf = hand_stiffener(2200, 20, 400, 550, STF, 355, shell, -100, 0, 0, 10, fT)
    assert (se, uf) == pytest.approx((473.92, 0.369223), rel=1e-4)              # independent reference values
    assert c.get_buckling_results()['Longitudinal stiffened shell'] == pytest.approx(uf, rel=1e-6)


# ---------------------------------------------------------------------------------------------------------
# V09: ring stress of longitudinally stiffened shells (2.2.5). V11: centroid with leo (Figure 1-2)
# ---------------------------------------------------------------------------------------------------------
def hand_ring_general(r, t, l, ring, p, alpha, sx, fr, As_st=0.0, sx_ring=None):
    '''3.5.2.2 with (3.5.5) and (3.5.8), no shear: utilisation of the moment of inertia, r0, zt, ring stress.'''
    z, _ = with_plate(ring, t, ring_leo(r, t, l))                               # Figure 1-2, point A
    r0, rf = r + t / 2 - z, r - t / 2 - ring.h - ring.tf
    zt = r0 - rf
    lef = min(l, 1.56 * math.sqrt(r * t) / (1 + 12 * t / r))                    # (3.5.3), (3.5.4)
    _, I = with_plate(ring, t, lef)
    sx_ring = sx if sx_ring is None else sx_ring                                # the governing extreme may differ
    shr = (p * r / t - NU * sx_ring) / (1 + alpha) * r / rf                          # (2.2.15)
    Ix = abs(sx) * t * (1 + As_st) * r0 ** 4 / (500 * E * l)
    Ih = -p * r * r0 ** 2 * l / (3 * E) * (1.5 + 3 * E * zt * 0.005 * r / (r0 ** 2 * (fr / 2 - abs(shr))))
    return (Ix + Ih) / I, r0, zt, shr


def test_v09_ring_stress_of_longitudinally_stiffened_shell_uses_ring_area_over_l_t():
    r, t, l, fy = 2500, 35, 3800, 235
    ring = Sec(370, 20, 230, 26)
    assert ring.b >= 7 * ring.h / math.sqrt(10 + E * ring.h / (fy * r))         # (3.5.11): fr = fy
    c = build(FULL[3], r=r, t=t, l=l, L=34200, s=490, fy=fy, R=ring)
    c.set_stresses(psd=-0.95)
    uf, _, _, shr = hand_ring_general(r, t, l, ring, -0.95, area(ring) / (l * t), 0, fy)
    assert c._CylinderMain.shell_buckling()['shRsd'][1] == pytest.approx(shr, rel=1e-9)
    assert c.get_buckling_results()['Heavy ring frame'] == pytest.approx(uf, rel=1e-6)


def test_v09_reference_ring_stress():
    c = build(FULL[3], r=2500, t=35, l=3800, L=34200, s=490, fy=235, R=Sec(370, 20, 150, 26))
    c.set_stresses(psd=-0.89)
    alpha = 11300 / (3800 * 35)                                                 # = 0.08496
    expected = -0.89 * 2500 / 35 / (1 + alpha) * 2500 / (2500 - 17.5 - 396)     # = -70.2
    assert c._CylinderMain.shell_buckling()['shRsd'][1] == pytest.approx(expected, rel=1e-9)
    assert not accepted(c)


def test_v11_ring_centroid_uses_leo_and_inertia_uses_lef():
    r, t, l, fy = 4000, 25, 2000, 355
    ring = Sec(220, 12, 240, 16)
    assert ring.b >= 7 * ring.h / math.sqrt(10 + E * ring.h / (fy * r))         # (3.5.11): fr = fy
    c = build(FULL[2], r=r, t=t, l=l, R=ring)
    c.set_stresses(sasd=-30, psd=-0.4)
    alpha = area(ring) / (ring_leo(r, t, l) * t)
    uf, r0, zt, _ = hand_ring_general(r, t, l, ring, -0.4, alpha, -30, fy)
    parameters = c._CylinderMain.shell_buckling()['parameters'][0]
    assert parameters[5] == pytest.approx(r0, rel=1e-9)
    assert parameters[6] == pytest.approx(zt, rel=1e-9)
    assert c.get_buckling_results()['Ring stiffened shell'] == pytest.approx(uf, rel=1e-6)


# ---------------------------------------------------------------------------------------------------------
# V16: a ring without capacity left for the pressure
# ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('domain, geo, ring, loads', [
    (FULL[2], dict(r=4020.92, t=21.0766, l=4263.70, L=55428.2, s=428.2), (182.107, 21.2156),
     dict(sasd=-127.744, smsd=40.1224, tTsd=37.9823, tQsd=37.1823, psd=-0.0175664)),
    (FULL[2], dict(r=4858.41, t=23.7338, l=2423.94, L=31511.3, s=744.5, k=2.0, fy=420, endcap=False),
     (113.195, 21.7370), dict(sasd=-28.6157, smsd=89.2490, tTsd=37.9648, psd=-0.319781)),
    (PANEL[2], dict(r=3279.89, t=40.7378, l=4429.59, L=31007.1, s=448.0, k=0.7, fy=420, endcap=False),
     (183.747, 14.5739), dict(sasd=-194.027, smsd=-86.1095, tTsd=33.1072, tQsd=40.4219, psd=-0.578332)),
])
def test_v16_exhausted_ring_fails_without_exception(domain, geo, ring, loads):
    Z = curvature(geo['r'], geo['t'], geo['l'])
    required = (2 / Z ** 2 + 0.06) * geo['l'] * geo['t']                        # (3.5.1)
    assert required > 1.3 * ring[0] * ring[1]
    c = build(domain, R=Sec(*ring, 0, 0, 'FB'), **geo)
    c.set_stresses(**loads)
    assert c.get_buckling_results()['Ring stiffened shell'] == math.inf
    assert not accepted(c)


def test_v16_ring_inertia_used_up_by_axial_load_and_shear_has_no_pressure_capacity():
    small = Sec(60, 10, 0, 0, 'FB')
    c = build(FULL[2], R=small)
    c.set_stresses(sasd=-150, tTsd=60, psd=-0.01)
    z, _ = with_plate(small, 20, ring_leo(2000, 20, 3000))
    _, I = with_plate(small, 20, 1.56 * 200 / 1.12)
    r0 = 2010 - z
    Ix = 150 * 20 * r0 ** 4 / (500 * E * 3000)                                  # (3.5.5)
    Ixh = (60 / E) ** 1.6 * (r0 / 18000) ** 0.2 * 18000 * r0 * 20 * 3000        # (3.5.7)
    assert Ix + Ixh > I
    assert c.get_buckling_results()['Ring stiffened shell'] == math.inf


# ---------------------------------------------------------------------------------------------------------
# V15: 3.5.2.6 and 3.5.2.7 are requirements for external pressure only
# ---------------------------------------------------------------------------------------------------------
def hand_ring_without_external_pressure(r, t, l, L, ring, sx, tau, As_st=0.0):
    '''(3.5.1) and (3.5.2) with Ih = 0: area and inertia utilisation.'''
    z, _ = with_plate(ring, t, ring_leo(r, t, l))
    r0 = r + t / 2 - z
    _, I = with_plate(ring, t, min(l, 1.56 * math.sqrt(r * t) / (1 + 12 * t / r)))
    Ix = abs(sx) * t * (1 + As_st) * r0 ** 4 / (500 * E * l)                    # (3.5.5)
    Ixh = (tau / E) ** 1.6 * (r0 / L) ** 0.2 * L * r0 * t * l                   # (3.5.7)
    return (2 / curvature(r, t, l) ** 2 + 0.06) * l * t / area(ring), (Ix + Ixh) / I


@pytest.mark.parametrize('domain, ring, loads', [
    (FULL[2], Sec(300, 16, 225, 18), dict(sasd=-10, psd=2.3)),               # special calculation, was 1.0807
    (FULL[3], Sec(300, 16, 225, 18), dict(sasd=-10, psd=2.3)),               # ring tension above fr/2, was 9.999
    (PANEL[3], Sec(300, 16, 225, 18), dict(sasd=-10, psd=2.3)),
    (FULL[2], Sec(600, 8, 0, 0, 'FB'), dict(sasd=-150)),                     # no pressure: no fr/2 requirement
])
def test_v15_external_pressure_requirements_need_external_pressure(domain, ring, loads):
    c = build(domain, R=ring)
    c.set_stresses(**loads)
    As_st = area(STF) / (500 * 20) if domain in (FULL[3], PANEL[3]) else 0.0
    ufs = hand_ring_without_external_pressure(2000, 20, 3000, 18000, ring, loads['sasd'], 0, As_st)
    key = 'Heavy ring frame' if 'Orthogonally' in domain else 'Ring stiffened shell'
    assert c.get_buckling_results()[key] == pytest.approx(max(ufs), rel=1e-6)
    if 'psd' in loads:
        assert max(ufs) == pytest.approx(0.407074, abs=1e-6)                    # independent reference value


def test_v15_ring_under_internal_pressure_still_needs_inertia_for_axial_load_and_shear():
    ring = Sec(120, 12, 0, 0, 'FB')
    c = build(FULL[2], r=6000, t=12, l=1500, R=ring)
    c.set_stresses(sasd=-80, tTsd=15, psd=0.2)
    ufs = hand_ring_without_external_pressure(6000, 12, 1500, 18000, ring, -80, 15)
    assert ufs[1] > ufs[0]
    assert c.get_buckling_results()['Ring stiffened shell'] == pytest.approx(ufs[1], rel=1e-6)


@pytest.mark.parametrize('domain', [FULL[2], PANEL[2], FULL[3], PANEL[3]])
@pytest.mark.parametrize('loads', [dict(sasd=-120, smsd=-40, tQsd=30), dict(sasd=60, smsd=70)])
def test_v15_internal_pressure_adds_no_ring_requirement(domain, loads):
    key = 'Heavy ring frame' if 'Orthogonally' in domain else 'Ring stiffened shell'
    ufs = []
    for p in (0.0, 0.1, 1.0, 4.0):
        c = build(domain)
        c.set_stresses(psd=p, **loads)
        ufs.append(c.get_buckling_results()[key])
    assert ufs == [ufs[0]] * 4


def test_v15_external_pressure_keeps_both_requirements():
    # (3.5.8) fr/2 > |ring stress| is violated: failure marker. 9.999 is finite because ANYstructure's field view
    # leaves nonfinite cylinder utilisations out of the governing value.
    c = build(FULL[3], R=Sec(300, 16, 225, 18))
    c.set_stresses(sasd=-10, psd=-2.3)
    shr = (-230 + 3) / (1 + 8850 / 60000) * 2000 / (2000 - 10 - 318)
    assert abs(shr) > 355 / 2
    assert c.get_buckling_results()['Heavy ring frame'] >= 9.999
    assert not accepted(c)


# ---------------------------------------------------------------------------------------------------------
# C19: a column on a shell whose capacity is exhausted by the other stresses
# ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('domain', FULL + PANEL[2:])
@pytest.mark.parametrize('loads, uf', [
    (dict(sasd=-20), math.inf), (dict(smsd=10), math.inf), (dict(sasd=50, smsd=-10), math.inf), (dict(), 0.0)])
def test_c19_exhausted_shell_has_no_column_capacity(domain, loads, uf):
    # sigma_h = -450 MPa: for every axial stress x sigma_j^2 = x^2 + 450x + 450^2 >= (sqrt(3)/2*450)^2 > fy^2, so
    # no axial stress satisfies sigma_j <= fks and fak = 0. Without axial load and bending there is no column load.
    assert math.sqrt(3) / 2 * 450 > 355
    c = build(domain)
    c.set_stresses(shsd=-450, **loads)
    assert shell_uf(c) > 1
    data = c.get_buckling_results()
    assert data['Column stability UF'] == uf
    assert data['Column stability check'] is (uf == 0)
    assert not accepted(c)


# ---------------------------------------------------------------------------------------------------------
# C25: sigma_x in (2.2.15) and (2.2.9) is axial plus bending stress (2.2.1), also for a heavy ring frame
# ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('domain, a, m, x_ring', [
    (FULL[3], -20, 90, 70), (FULL[3], -20, -90, 70),                            # complete circumference: a + |m|
    (PANEL[3], -20, 90, 70), (PANEL[3], -20, -90, -110),                        # a panel has its own signed stress
    (FULL[3], 20, 0, 20)])                                                      # no bending: as before
def test_c25_heavy_ring_frame_stress_includes_bending(domain, a, m, x_ring):
    r, t, l, fy, p = 2500, 35, 3800, 355, -1.4
    ring = Sec(370, 20, 265, 26)
    assert ring.b >= 7 * ring.h / math.sqrt(10 + E * ring.h / (fy * r))         # (3.5.11): fr = fy
    c = build(domain, r=r, t=t, l=l, L=34200, s=490, fy=fy, R=ring)
    c.set_stresses(sasd=a, smsd=m, psd=p, shsd=-12)
    x_inertia = a + m if domain in PANEL else a - abs(m)  # (3.5.5)
    uf, _, _, shr = hand_ring_general(r, t, l, ring, p, area(ring) / (l * t), x_inertia, fy,
                                      area(STF) / (490 * t), sx_ring=x_ring)
    assert uf > 0.06 * l * t / area(ring) + 0.001                               # more than the area needs (3.5.1)
    data = c._CylinderMain.shell_buckling()
    assert data['shRsd'][1] == pytest.approx(shr, rel=1e-9)                     # no additional hoop stress in (2.2.15)
    assert abs(shr) < fy / 2
    assert c.get_buckling_results()['Heavy ring frame'] == pytest.approx(uf, rel=1e-6)

    # shell midway between frames (2.2.9), at the stress of the shell check, plus the additional hoop stress
    x = a + m if domain in PANEL else a - abs(m)
    b, leo = l / (1.56 * math.sqrt(r * t)), ring_leo(r, t, l)
    zeta = max(0, 2 * (math.sinh(b) * math.cos(b) + math.cosh(b) * math.sin(b)) / (math.sinh(2 * b) + math.sin(2 * b)))
    alpha = area(ring) / (leo * t)
    assert data['shsd'][-1] == pytest.approx(
        p * r / t - alpha * zeta / (alpha + 1) * (p * r / t - NU * x) - 12, rel=1e-9)


# ---------------------------------------------------------------------------------------------------------
# Review round 1: axial stress in the ring inertia (3.5.5)
# ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('domain, a, m, x', [
    (FULL[3], 50, 110, -60),                # the ring supports the compressed side; the tensile side has +160 MPa
    (FULL[3], 50, -110, -60),
    (PANEL[3], -75, 50, -25),               # a panel has its own signed axial stress
    (PANEL[3], -75, -50, -125),
    (PANEL[2], -75, 50, -25)])
def test_r1_axial_stress_in_ring_inertia(domain, a, m, x):
    r, t, l, L, s, stf, ring = 8500, 15, 3000, 9000, 400, Sec(120, 16, 140, 15), Sec(120, 26, 100, 18)
    c = build(domain, r=r, t=t, l=l, L=L, s=s, S=stf, R=ring)
    c.set_stresses(sasd=a, smsd=m, psd=0.01)
    orthogonal = 'Orthogonally' in domain
    ufs = hand_ring_without_external_pressure(r, t, l, L, ring, x, 0, area(stf) / (s * t) if orthogonal else 0.0)
    key = 'Heavy ring frame' if orthogonal else 'Ring stiffened shell'
    assert c.get_buckling_results()[key] == pytest.approx(max(ufs), rel=1e-6)
    reference = {(50, 110): 0.684386, (-75, 50): 0.552815, (-75, -50): 1.425804}
    if orthogonal and (a, m) in reference:
        assert max(ufs) == pytest.approx(reference[a, m], abs=1e-6)             # independent reference values


# ---------------------------------------------------------------------------------------------------------
# Review round 1: a design with a non-finite input or utilisation is never accepted
# ---------------------------------------------------------------------------------------------------------
LOADS = ['_sasd', '_smsd', '_tTsd', '_tQsd', '_psd', '_shsd']
INPUTS = ['_E', '_v', '_mat_yield', '_mat_factor', '_delta0', '_panel_spacing', '_length_between_girders']
CONE_FORCES = ['_cone_Nsd', '_cone_M1sd', '_cone_M2sd', '_cone_Tsd', '_cone_Q1sd', '_cone_Q2sd']


def assert_refused(core, name):
    for call in (lambda: core.get_utilization_factors(optimizing=True), core.get_utilization_factors):
        with pytest.raises(ValueError, match='not a finite number.*' + name):
            call()


@pytest.mark.parametrize('value', [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize('domain', FULL + PANEL + [CONE])
def test_r1_non_finite_input_is_refused(domain, value):
    c = build(domain)
    if domain == CONE:
        c.set_conical_forces(Nsd=-100, M1sd=10, psd=-0.01)
    else:
        c.set_stresses(sasd=-20, smsd=5, psd=-0.01)
    core = c._CylinderMain
    before = core.get_utilization_factors()
    shell = ['_radius', '_thk', '_dist_between_rings', '_tot_cyl_length', '_k_factor']
    # The panel spacing is not used for a complete cylinder, see test_r2_unused_panel_spacing_...
    own = [name for name in LOADS + INPUTS if not (domain in FULL and name == '_panel_spacing')]
    targets = [(core, name) for name in own] + [(core._Shell, name) for name in shell]
    if domain == CONE:
        targets += [(core, name) for name in CONE_FORCES]
        targets += [(core._Shell, name) for name in ('_cone_r1', '_cone_r2', '_cone_length', '_cone_alpha')]
    for obj in (core._LongStf, core._RingStf, core._RingFrame):
        targets += [] if obj is None else [(obj, name) for name in ('hw', 'tw', 'b', 'tf')]
    for obj, name in targets:
        old = getattr(obj, name)
        setattr(obj, name, value)
        assert_refused(core, name.strip('_'))
        setattr(obj, name, old)
    after = core.get_utilization_factors()
    assert {k: v for k, v in after.items() if 'detailed' not in k} == \
        {k: v for k, v in before.items() if 'detailed' not in k}


@pytest.mark.parametrize('loads', [dict(psd=math.nan), dict(sasd=math.inf)])
@pytest.mark.parametrize('method', ['column_buckling', 'unstiffened_shell', 'longitudinally_stiffened_shell'])
def test_r1_non_finite_load_is_refused_by_the_separate_checks(method, loads):
    c = build(FULL[1])
    c.set_stresses(sasd=-20)
    for name, value in loads.items():       # directly on the core class, which ANYstructure uses; the setter refuses it
        setattr(c._CylinderMain, name, value)
    with pytest.raises(ValueError, match='not a finite number'):
        getattr(c._CylinderMain, method)()


@pytest.mark.parametrize('optimizing', [True, False])
def test_r1_undefined_utilisation_is_refused(monkeypatch, optimizing):
    core = build(FULL[2])._CylinderMain
    core.set_stresses_and_pressure({'sasd': -20e6, 'smsd': 0, 'tTsd': 0, 'tQsd': 0, 'psd': 0, 'shsd': 0})
    monkeypatch.setattr(core, 'ring_stiffened_shell', lambda **kwargs: [math.nan, math.nan])
    with pytest.raises(ValueError, match='Ring stiffened shell'):
        core.get_utilization_factors(optimizing=optimizing)


# ---------------------------------------------------------------------------------------------------------
# Review round 1: axial compression cancelled by bending with an almost zero hoop stress; cone without loads
# ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('domain', FULL + PANEL)
def test_r1_vanishing_equivalent_stress_has_the_finite_limit(domain):
    results = []
    for h in (0, 1e-320, 1e-300, 1e-170, 1e-160, 1e-150, 1e-120, 1e-80, 1e-60, 1e-40):
        for sign in (1, -1):
            c = build(domain)
            c.set_stresses(sasd=-100, smsd=100, shsd=sign * h)
            results.append([v for v in c.get_buckling_results().values() if isinstance(v, float)])
    for res in results[1:]:
        assert res == pytest.approx(results[0], rel=1e-9)
    if domain == PANEL[0]:
        fea = panel_fe(2000, 20, 3000, 500)[0]
        assert results[0][0] == pytest.approx(1.45 * 100 / fea, rel=1e-9)       # (3.1.1), (3.2.2) for sigma_j -> 0
        assert results[0][0] == pytest.approx(0.110630, abs=1e-6)               # independent reference value


def test_r1_cone_without_loads_has_zero_utilisation():
    c = build(CONE)
    c.set_forces()
    assert c.get_buckling_results()['Unstiffened conical shell'] == 0
    assert accepted(c)


# ---------------------------------------------------------------------------------------------------------
# V20: unit of the pressure in the force conversion
# ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('unit', ['m', None])
def test_v20_length_unit_decides_the_pressure_unit(unit):
    args = dict(geometry=9, CylinderAndCurvedPlate=CylinderAndCurvedPlate, conical=True, psd=-0.2, cone_alpha=0)
    metre = helper_cylinder_stress_to_force_to_stress(forces=[0] * 6, shell_t=0.02, shell_radius=2,
                                                      shell_lenght_l=100, length_unit=unit, **args)
    millimetre = helper_cylinder_stress_to_force_to_stress(forces=[0] * 6, shell_t=20, shell_radius=2000,
                                                           shell_lenght_l=100000, length_unit='mm', **args)
    # (4.2.2) p r/(2 t) = -0.2*2000/40 = -10 MPa and (4.2.4) p r/t = -20 MPa
    assert (metre[0], metre[4]) == pytest.approx((-10e6, -20e6))
    assert (millimetre[0], millimetre[4]) == pytest.approx((-10, -20))
    back = helper_cylinder_stress_to_force_to_stress(stresses=metre, shell_t=0.02, shell_radius=2,
                                                     shell_lenght_l=100, length_unit=unit, **args)
    assert back[0] == pytest.approx(0, abs=1e-6)                                # N excludes the end pressure


def test_v20_explicit_millimetres_for_a_small_cone():
    res = helper_cylinder_stress_to_force_to_stress(
        forces=[0] * 6, shell_t=2, shell_radius=50, shell_lenght_l=80, length_unit='mm', geometry=9,
        CylinderAndCurvedPlate=CylinderAndCurvedPlate, conical=True, psd=-0.2, cone_alpha=0)
    assert (res[0], res[4]) == pytest.approx((-2.5, -5.0))


# ---------------------------------------------------------------------------------------------------------
# V21: the limits in 3.10 are inclusive, and the messages state the limit in the right direction
# ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('sec', [Sec(120, 10, 0, 0, 'FB'), Sec(405, 10, 250, 10)])
def test_v21_proportions_exactly_at_the_limit_are_accepted(sec):
    # E/fy = 900: h <= 0.4*10*30 = 120 (3.10.6), h <= 1.35*10*30 = 405 (3.10.7), bf <= 0.4*10*30 = 120 (3.10.8)
    c = build(FULL[1], S=sec, fy=230, e=207000)
    c.set_stresses(sasd=-10)
    assert c.get_buckling_results()['Stiffener check']['longitudinal'] is True


def test_v21_message_states_an_upper_limit():
    c = build(FULL[2], l=2000, R=Sec(240, 10, 100, 16, 'L'))
    c.set_stresses(sasd=-10)
    res = c.get_buckling_results()
    # (3.10.5): ef/tw = 45/10 = 4.5, limit rf Aw/(3 h Af) = 1734*2400/(3*240*1600) = 3.6125
    assert res['Stiffener check']['ring stiffener'] is False
    assert 'ef/tw <= 3.6' in res['Stiffener check detailed']['ring stiffener']


@pytest.mark.parametrize('geometry', FULL)
def test_r2_unused_panel_spacing_of_a_complete_cylinder_may_be_nan(geometry):
    '''ANYstructure's optimiser fills the panel spacing it does not use with nan (create_new_cylinder_obj).'''
    def results(spacing):
        cyl = build(geometry)
        cyl.set_stresses(sasd=-30, psd=-0.05)
        cyl._CylinderMain.panel_spacing = spacing
        return repr(cyl._CylinderMain.get_utilization_factors())
    assert results(math.nan) == results(0.7)


def test_r2_panel_spacing_of_a_curved_panel_must_be_finite():
    cyl = build(PANEL[0])
    cyl.set_stresses(sasd=-30, psd=-0.05)
    cyl._CylinderMain.panel_spacing = math.nan
    with pytest.raises(ValueError, match='panel_spacing'):
        cyl._CylinderMain.get_utilization_factors()
