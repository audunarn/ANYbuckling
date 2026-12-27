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
# V09: ring stress of longitudinally stiffened shells (2.2.5). V11: centroid with leo (Figure 1-2)
# ---------------------------------------------------------------------------------------------------------
def hand_ring_general(r, t, l, ring, p, alpha, sx, fr, As_st=0.0):
    '''3.5.2.2 with (3.5.5) and (3.5.8), no shear: utilisation of the moment of inertia, r0, zt, ring stress.'''
    z, _ = with_plate(ring, t, ring_leo(r, t, l))                               # Figure 1-2, point A
    r0, rf = r + t / 2 - z, r - t / 2 - ring.h - ring.tf
    zt = r0 - rf
    lef = min(l, 1.56 * math.sqrt(r * t) / (1 + 12 * t / r))                    # (3.5.3), (3.5.4)
    _, I = with_plate(ring, t, lef)
    shr = (p * r / t - NU * sx) / (1 + alpha) * r / rf                          # (2.2.15)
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
     (183.747, 14.5739), dict(sasd=-194.027, smsd=86.1095, tTsd=33.1072, tQsd=40.4219, psd=0.578332)),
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
