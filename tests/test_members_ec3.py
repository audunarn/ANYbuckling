'''
Member checks to EN 1993-1-1:2005. The expected values are worked out here with separate arithmetic in N and mm, with
critical loads from the finite-element eigenvalue in member_reference, or are published values.
'''
import math

import pytest

from anybuckling.members import MemberInputError, MemberSection, NationalValues, check_ec3
from anybuckling.members import ec3
from member_reference import ALPHA, ec3_chi, eigen_factor

E, G = 210000.0, 210000 / 2.6
FY = 355e6
HEB200 = MemberSection.rolled_i(.2, .2, .009, .015, .018)
IPE300 = MemberSection.rolled_i(.3, .15, .0071, .0107, .015)
IPE500 = MemberSection.rolled_i(.5, .2, .0102, .016, .021)
WELDED = MemberSection.welded_i(.4, .25, .010, .014)            # flange c/t = 8.57: class 3 in S355
TUBE = MemberSection.tube(.2191, .008, 'hot finished')
BOX = MemberSection.welded_box(.3, .2, .012, .012)
TEE = MemberSection.tee(.1, .01, .15, .015)


def run(section, L=4.0, fy=FY, **loads):
    lengths = {k: loads.pop(k, L) for k in ('buckling_length_y', 'buckling_length_z', 'buckling_length_t')}
    return check_ec3(section, fy=fy, length=L, **lengths, **loads)


# ---- buckling curves

@pytest.mark.parametrize('curve, published', [('a0', .7253), ('a', .6656), ('b', .5970), ('c', .5399), ('d', .4671)])
def test_buckling_curve_against_published_value_at_slenderness_one(curve, published):
    assert ec3.reduction_factor(1.0, curve) == pytest.approx(published, abs=1e-4)


@pytest.mark.parametrize('curve', list(ALPHA))
def test_buckling_curve_against_quadratic(curve):
    for i in range(0, 60):
        assert ec3.reduction_factor(i / 10, curve) == pytest.approx(ec3_chi(i / 10, curve), rel=1e-10)


@pytest.mark.parametrize('section, s460, expected', [
    (IPE300, False, ('a', 'b')), (IPE300, True, ('a0', 'a0')), (HEB200, False, ('b', 'c')), (HEB200, True, ('a', 'a')),
    (MemberSection.rolled_i(.6, .3, .03, .05, .03), False, ('b', 'c')), (MemberSection.rolled_i(.6, .3, .03, .05, .03), True, ('a', 'a')),
    (MemberSection.rolled_i(.6, .5, .08, .12, .03), False, ('d', 'd')), (MemberSection.rolled_i(.6, .5, .08, .12, .03), True, ('c', 'c')),
    (WELDED, False, ('b', 'c')), (WELDED, True, ('b', 'c')), (MemberSection.welded_i(.6, .3, .03, .05), True, ('c', 'd')),
    (TUBE, False, ('a', 'a')), (TUBE, True, ('a0', 'a0')), (MemberSection.tube(.2, .008, 'cold formed'), True, ('c', 'c')),
    (BOX, False, ('c', 'c')), (MemberSection.welded_box(.6, .6, .012, .012), False, ('b', 'b')), (TEE, True, ('c', 'c')),
])
def test_curve_selection_table_6_2(section, s460, expected):
    assert ec3.buckling_curves(section, s460, thick_box_welds=True) == expected


def test_box_with_thin_welds():
    assert ec3.buckling_curves(BOX, False, thick_box_welds=False) == ('b', 'b')


# ---- section class

@pytest.mark.parametrize('section, loads, expected', [
    (HEB200, dict(N=-1e5), 1), (IPE300, dict(My=(1e4, 0)), 1),
    (IPE300, dict(N=-1e5), 4),                              # web c/t = 35.0 above 42 eps = 34.2
    (IPE500, dict(N=-1e5), 4), (IPE500, dict(N=-1e5, My=(6e5, 0)), 1),
    (WELDED, dict(My=(1e4, 0)), 3),                         # flange c/t = 8.57 between 10 eps = 8.14 and 14 eps
    (TUBE, dict(N=-1e5), 1), (MemberSection.tube(.4, .01, 'hot finished'), dict(N=-1e5), 2),
    (MemberSection.tube(.5, .01, 'hot finished'), dict(N=-1e5), 3), (MemberSection.tube(.6, .0099, 'hot finished'), dict(N=-1e5), 4),
    (BOX, dict(N=-1e5), 1), (TEE, dict(N=-1e5), 3), (MemberSection.tee(.2, .01, .15, .015), dict(N=-1e5), 4),
])
def test_section_class(section, loads, expected):
    r = run(section, L=2.0, **loads)
    assert r.steps['section class'] == expected
    assert (r.status == 'refused') == (expected == 4)


def test_web_class_moves_from_compression_to_bending_without_a_gap():
    classes = [run(IPE300, N=-1e5, My=(m, m)).steps['section class'] for m in (0, 1e2, 1e3, 1e4, 1e5, 1e6)]
    assert classes[0] == 4 and classes[-1] == 1 and classes == sorted(classes, reverse=True)


# ---- axial compression

def test_flexural_buckling_by_hand():
    '''HEB 200, S355, 4 m: A = 7808.1 mm2, Iy = 5696.2e4, Iz = 2003.4e4 mm4.'''
    A, L = 7808.12, 4000
    r = run(HEB200, N=-1e6)
    for axis, inertia, curve in (('y', 5696.18e4, 'b'), ('z', 2003.37e4, 'c')):
        slenderness = math.sqrt(A * 355 * L ** 2 / (math.pi ** 2 * E * inertia))
        assert r.steps[f'slenderness {axis}'] == pytest.approx(slenderness, rel=1e-4)
        assert r.checks[f'flexural buckling {axis}'] == pytest.approx(1e6 / (ec3_chi(slenderness, curve) * A * 355), rel=1e-4)
    assert r.checks['flexural buckling y'] == pytest.approx(1000 / 2302.1, rel=1e-3)
    assert r.checks['flexural buckling z'] == pytest.approx(1000 / 1443.5, rel=1e-3)
    assert r.governing == 'flexural buckling z' and r.passed and r.uf == max(r.checks.values())


def test_tube_by_hand():
    r = run(TUBE, N=-1.6e6)
    assert r.uf == pytest.approx(1600 / 1595.9, rel=1e-3)
    assert not r.passed


@pytest.mark.parametrize('section, L', [(TEE, 1.0), (TEE, 3.0), (HEB200, 2.0), (HEB200, 6.0)])
def test_torsional_buckling_against_eigenvalue(section, L):
    s = section
    r = run(s, L=L, N=-3e5)
    mm = dict(Iy=s.Iy * 1e12, Iz=s.Iz * 1e12, It=s.It * 1e12, Iw=s.Iw * 1e18, A=s.A * 1e6, L=L * 1e3)
    if s is HEB200:         # twist only: remove the flexural modes by making them stiff at the same polar radius
        r0 = (mm['Iy'] + mm['Iz']) / mm['A']
        ncr = (G * mm['It'] + math.pi ** 2 * E * mm['Iw'] / mm['L'] ** 2) / r0
    else:
        # buckling about y is a mode of its own: move it away with a large Iy, at an unchanged polar radius
        polar = (mm['Iy'] + mm['Iz']) / mm['A']
        stiff = dict(mm, Iy=100 * mm['Iy'], A=(100 * mm['Iy'] + mm['Iz']) / polar)
        ncr = eigen_factor(E, G, compression=1, z0=s.z_shear_centre * 1e3, **stiff)
    slenderness = math.sqrt(mm['A'] * 355 / ncr)
    assert r.checks['torsional buckling'] == pytest.approx(3e5 / (ec3_chi(slenderness, 'c') * mm['A'] * 355), rel=1e-3)


def test_torsion_governs_a_short_tee():
    r = run(TEE, L=1.0, N=-3e5)
    assert r.governing == 'torsional buckling'
    held = run(TEE, L=1.0, N=-3e5, torsionally_restrained=True)
    assert 'torsional buckling' not in held.checks and held.uf < r.uf


def test_load_far_above_the_critical_load_fails():
    for n in (1e6, 5e6, 5e7, 5e8):
        r = run(HEB200, L=12.0, N=-n, My=(1e4, 0))
        assert r.uf > 1 and not r.passed
        assert r.uf >= n / (math.pi ** 2 * E * 2003.37e4 / 12000 ** 2)


# ---- lateral-torsional buckling

def m_cr(s, L, moment, q_down=0.0, height=0.0):
    '''Critical factor in Nmm-based units, moment(x) in Nmm with x in mm.'''
    return eigen_factor(E, G, s.Iy * 1e12, s.Iz * 1e12, s.It * 1e12, s.Iw * 1e18, L * 1e3, moment=moment, q_down=q_down, height=height)


def test_uniform_moment_general_method():
    r = run(IPE300, My=(1e5, 1e5))
    lam = math.sqrt(IPE300.Wpl_y * 1e9 * 355 / m_cr(IPE300, 4, lambda x: 1.0))
    assert r.steps['slenderness LT'] == pytest.approx(lam, rel=1e-3)
    assert r.checks['lateral-torsional buckling'] == pytest.approx(1e8 / (ec3_chi(lam, 'a') * IPE300.Wpl_y * 1e9 * 355), rel=1e-3)


def test_uniform_load_on_top_flange():
    '''IPE 500, 6 m, 40 kN/m downwards on the top flange: M = q L^2/8 = 180 kNm.'''
    r = run(IPE500, L=6.0, qz=-40e3, load_height=.25)
    factor = m_cr(IPE500, 6, lambda x: 40 * x * (6000 - x) / 2, q_down=40, height=250)
    lam = math.sqrt(IPE500.Wpl_y * 1e9 * 355 / (factor * 180e6))
    assert r.checks['lateral-torsional buckling'] == pytest.approx(180e6 / (ec3_chi(lam, 'b') * IPE500.Wpl_y * 1e9 * 355), rel=1e-3)
    assert r.uf > run(IPE500, L=6.0, qz=-40e3, load_height=0.0).uf > run(IPE500, L=6.0, qz=-40e3, load_height=-.25).uf
    assert run(IPE500, L=6.0, qz=40e3, load_height=-.25).uf == pytest.approx(r.uf)


@pytest.mark.parametrize('section, curve', [(IPE300, 'b'), (IPE500, 'c'), (WELDED, 'c'), (MemberSection.welded_i(.6, .25, .012, .02), 'd')])
@pytest.mark.parametrize('ends, kc', [((1e5, 1e5), 1.0), ((1e5, 0), 1 / 1.33), ((-1e5, 1e5), 1 / 1.66)])
def test_method_for_rolled_and_equivalent_welded_sections(section, curve, ends, kc):
    r = run(section, L=5.0, My=ends, ltb_method='rolled')
    a, b = ends
    Wy = (section.Wel_y if r.steps['section class'] == 3 else section.Wpl_y) * 1e9
    lam = math.sqrt(Wy * 355 / m_cr(section, 5, lambda x: (a * (1 - x / 5000) + b * x / 5000) / 1e5))
    # smaller root of beta lam^2 chi^2 - 2 phi chi + 1 = 0
    phi, bl = .5 * (1 + ALPHA[curve] * (lam - .4) + .75 * lam ** 2), .75 * lam ** 2
    chi = min(1, 1 / lam ** 2, (phi - math.sqrt(phi ** 2 - bl)) / bl)
    f = min(1, 1 - .5 * (1 - kc) * (1 - 2 * (lam - .8) ** 2))
    expected = min(1, 1 / lam ** 2, chi / f)
    assert r.steps['chi LT'] == pytest.approx(expected, rel=2e-3)


def test_general_curves_table_6_4():
    assert [ec3.ltb_curve(s, 'general') for s in (IPE300, IPE500, WELDED, MemberSection.welded_i(.6, .25, .012, .02), BOX)] == list('abcdd')


def test_hollow_sections_and_restraint():
    assert run(TUBE, My=(5e4, 5e4)).steps['chi LT'] == 1.0
    square = MemberSection.welded_box(.2, .2, .01, .01)
    assert run(square, My=(5e4, 5e4)).steps['chi LT'] == 1.0
    tall = MemberSection.welded_box(.6, .1, .012, .012)
    assert run(tall, L=20.0, My=(1e5, 1e5)).steps['chi LT'] < 1.0
    held = run(IPE300, My=(1e5, 1e5), torsionally_restrained=True)
    assert held.steps['chi LT'] == 1.0 and held.uf == pytest.approx(1e5 / (628.4e-6 * FY), rel=1e-3)


# ---- axial compression and bending

def test_beam_column_by_hand():
    '''HEB 200, S355, 4 m, N = 500 kN, My = 80 kNm and Mz = 10 kNm at one end, zero at the other.'''
    r = run(HEB200, N=-5e5, My=(8e4, 0), Mz=(1e4, 0))
    A, Wy, Wz, L = 7808.12, 642.547e3, 305.812e3, 4000
    ly, lz = (math.sqrt(A * 355 * L ** 2 / (math.pi ** 2 * E * i)) for i in (5696.18e4, 2003.37e4))
    ny, nz = 5e5 / (ec3_chi(ly, 'b') * A * 355), 5e5 / (ec3_chi(lz, 'c') * A * 355)
    llt = math.sqrt(Wy * 355 / (1e6 * m_cr(HEB200, 4, lambda x: 1e6 * (1 - x / 4000)) / 1))
    my, mz = 80e6 / (ec3_chi(llt, 'a') * Wy * 355), 10e6 / (Wz * 355)
    # psi = 0: every Cm = 0.6; slenderness z above 1, so the limits of kzy and kzz govern
    kyy, kzz, kzy = .6 * (1 + (ly - .2) * ny), .6 * (1 + 1.4 * nz), 1 - .1 / .35 * nz
    assert (r.steps['kyy'], r.steps['kyz'], r.steps['kzy'], r.steps['kzz']) == pytest.approx((kyy, .6 * kzz, kzy, kzz), rel=1e-4)
    assert r.checks['beam-column (6.61)'] == pytest.approx(ny + kyy * my + .6 * kzz * mz, rel=1e-3)
    assert r.checks['beam-column (6.62)'] == pytest.approx(nz + kzy * my + kzz * mz, rel=1e-3)
    assert r.checks['beam-column (6.61)'] == pytest.approx(.519, abs=1e-3)
    assert r.checks['beam-column (6.62)'] == pytest.approx(.776, abs=1e-3)
    assert r.governing == 'beam-column (6.62)'


def factors(section, plastic, susceptible, ly, lz, ny, nz, cy, cz, clt):
    '''Tables B.1 and B.2 written out once more, row by row.'''
    if plastic:
        kyy = min(cy * (1 + (ly - .2) * ny), cy * (1 + .8 * ny))
        if section.is_i:
            kzz = min(cz * (1 + (2 * lz - .6) * nz), cz * (1 + 1.4 * nz))
        else:
            kzz = min(cz * (1 + (lz - .2) * nz), cz * (1 + .8 * nz))
        kyz, kzy = .6 * kzz, .6 * kyy
        if susceptible:
            kzy = max(1 - .1 * lz / (clt - .25) * nz, 1 - .1 / (clt - .25) * nz)
            if lz < .4:
                kzy = min(.6 + lz, 1 - .1 * lz / (clt - .25) * nz)
    else:
        kyy = min(cy * (1 + .6 * ly * ny), cy * (1 + .6 * ny))
        kzz = min(cz * (1 + .6 * lz * nz), cz * (1 + .6 * nz))
        kyz, kzy = kzz, .8 * kyy
        if susceptible:
            kzy = max(1 - .05 * lz / (clt - .25) * nz, 1 - .05 / (clt - .25) * nz)
    return kyy, kyz, kzy, kzz


@pytest.mark.parametrize('restrained', [False, True])
@pytest.mark.parametrize('section, W', [(HEB200, 'pl'), (WELDED, 'el'), (BOX, 'pl'), (TUBE, 'pl')], ids=['HEB', 'welded', 'box', 'tube'])
@pytest.mark.parametrize('L', [1.0, 3.0, 8.0])
def test_interaction_for_every_table_row(section, W, L, restrained):
    s = section
    My, Mz, N = (3e4, 1.5e4), (-5e3, 5e3), 2e5
    r = run(s, L=L, N=-N, My=My, Mz=Mz, torsionally_restrained=restrained)
    assert (r.steps['section class'] == 3) == (W == 'el')
    ly, lz = (math.sqrt(s.A * FY * L ** 2 / (math.pi ** 2 * E * 1e6 * i)) for i in (s.Iy, s.Iz))
    curves = {id(HEB200): 'bc', id(WELDED): 'bc', id(BOX): 'cc', id(TUBE): 'aa'}[id(s)]
    ny, nz = N / (ec3_chi(ly, curves[0]) * s.A * FY), N / (ec3_chi(lz, curves[1]) * s.A * FY)
    assert bool(r.notes) == (s is TUBE)         # Annex B has no row for round tubes
    k = factors(s, W == 'pl', s.is_i and not restrained, ly, lz, ny, nz, .8, .4, .8)
    assert (r.steps['kyy'], r.steps['kyz'], r.steps['kzy'], r.steps['kzz']) == pytest.approx(k, rel=1e-6)
    my = My[0] / (r.steps['chi LT'] * getattr(s, f'W{W}_y') * FY)
    mz = 5e3 / (getattr(s, f'W{W}_z') * FY)
    assert r.checks['beam-column (6.61)'] == pytest.approx(ny + k[0] * my + k[1] * mz, rel=1e-6)
    if s.is_i and not restrained:           # 6.3.1.4: torsional buckling replaces buckling about z when it is worse
        ncr = (G * 1e6 * s.It + math.pi ** 2 * E * 1e6 * s.Iw / L ** 2) * s.A / (s.Iy + s.Iz)
        nz = max(nz, N / (ec3_chi(math.sqrt(s.A * FY / ncr), 'c') * s.A * FY))
    assert r.checks['beam-column (6.62)'] == pytest.approx(nz + k[2] * my + k[3] * mz, rel=1e-6)


@pytest.mark.parametrize('ends, mid, expected', [
    ((1, 1), 1, 1.0), ((1, 0), .5, .6), ((0, 1), .5, .6), ((1, -1), 0, .4), ((1, -.25), .375, .5),
    ((0, 0), 1, .95), ((1, 1), .5, .6), ((1, 1), -.5, .5), ((1, 1), -.2, .4), ((1, -.5), -.5, .55),
    ((.5, .5), 1, .975), ((-.5, -.5), 1, .925), ((-.5, .25), 1, .95), ((-.8, .2), 1, .95 - .04 * .5), ((0, 0), 0, 1.0),
])
def test_equivalent_moment_factor_table_b3(ends, mid, expected):
    a, b = ends
    assert ec3.equivalent_moment_factor(a, b, mid) == pytest.approx(expected)
    assert ec3.equivalent_moment_factor(-b, -a, -mid) == pytest.approx(expected)


# ---- cross-section

def test_cross_section_with_axial_force_by_hand():
    '''HEB 200, short: n = 0.5, a = (7808.12 - 6000)/7808.12 = 0.23157, so MN,y = Mpl,y 0.5/(1 - 0.1158).'''
    npl, mpl = 7808.12 * 355, 642.547e3 * 355
    r = run(HEB200, L=.5, N=.5 * npl, My=(1e5, 1e5))
    reduced = mpl * .5 / (1 - .5 * .231569)
    # load factor u with M/u = MN(N/u): linear, so u = n + M (1 - a/2)/Mpl
    assert r.checks['cross-section'] == pytest.approx(.5 + .5 * 1e8 / reduced, rel=1e-4)
    assert run(HEB200, L=.5, N=.5 * npl).checks['cross-section'] == pytest.approx(.5, rel=1e-4)


def test_cross_section_factor_scales_with_the_load():
    for section in (HEB200, WELDED, TUBE, BOX):
        one = run(section, L=1.0, N=2e5, My=(2e4, 1e4), Mz=(5e3, 0)).checks['cross-section']
        two = run(section, L=1.0, N=4e5, My=(4e4, 2e4), Mz=(1e4, 0)).checks['cross-section']
        assert two == pytest.approx(2 * one, rel=1e-9)


def test_partial_factors():
    r0 = run(HEB200, N=-5e5, My=(8e4, 0))
    r1 = run(HEB200, N=-5e5, My=(8e4, 0), national=NationalValues(gamma_M1=1.1))
    assert r1.checks['flexural buckling z'] == pytest.approx(1.1 * r0.checks['flexural buckling z'])
    assert r1.checks['cross-section'] == r0.checks['cross-section']
    r2 = run(HEB200, N=-5e5, My=(8e4, 0), national=NationalValues(gamma_M0=1.1))
    assert r2.checks['cross-section'] == pytest.approx(1.1 * r0.checks['cross-section'])


# ---- behaviour

def test_no_load_gives_zero():
    r = run(HEB200)
    assert r.uf == 0 and r.passed


def test_signs_of_moments_and_direction_do_not_matter():
    r = run(HEB200, N=-5e5, My=(8e4, 2e4), Mz=(1e4, 0))
    for My, Mz in (((-8e4, -2e4), (1e4, 0)), ((8e4, 2e4), (-1e4, 0)), ((2e4, 8e4), (0, 1e4))):
        assert run(HEB200, N=-5e5, My=My, Mz=Mz).uf == pytest.approx(r.uf, rel=1e-9)


@pytest.mark.parametrize('section', [HEB200, WELDED, TUBE, BOX], ids=['HEB', 'welded', 'box', 'tube'])
@pytest.mark.parametrize('L', [1.0, 4.0, 10.0])
def test_usage_never_falls_when_the_load_grows(section, L):
    for key, value in (('N', -5e4), ('My', (1e4, 5e3)), ('Mz', (3e3, 3e3))):
        last = 0
        for i in range(0, 40):
            loads = dict(N=-1e5, My=(1e4, 5e3), Mz=(2e3, 0))
            loads[key] = tuple(v * i for v in value) if isinstance(value, tuple) else value * i
            r = run(section, L=L, **loads)
            if r.status == 'refused':       # high shear in the short member
                continue
            assert r.uf >= last - 1e-9
            last = r.uf


def test_tension_gives_no_credit():
    assert run(IPE300, N=5e5, My=(1e5, 1e5)).checks['lateral-torsional buckling'] == run(IPE300, My=(1e5, 1e5)).uf


# ---- refusals and invalid input

@pytest.mark.parametrize('section, change, word', [
    (IPE500, dict(N=-1e5), 'class 4'), (TEE, dict(My=(1e3, 0)), 'T-section'), (TEE, dict(qz=1e3), 'T-section'),
    (TEE, dict(Mz=(1e3, 0)), 'T-section'), (HEB200, dict(fy=500e6, N=-1e5), '460'),
    (HEB200, dict(buckling_length_z=8.0, N=-1e5), 'buckling length'), (HEB200, dict(buckling_length_y=1.0, N=-1e5), 'buckling length'),
    (HEB200, dict(L=.3, My=(1e5, -1e5)), 'shear'), (HEB200, dict(L=.1, Mz=(5e4, -5e4)), 'shear'),
    (MemberSection.welded_i(.9, .3, .01, .02), dict(My=(1e5, 0)), 'shear buckling'),
    (MemberSection.tube(.1, .0029, 'hot finished'), dict(N=-1e4), '3 mm'),
    (MemberSection.rolled_i(.9, .4, .09, .12, .03), dict(N=-1e5), 'Table 6.2'),
])
def test_outside_the_scope_is_refused_without_a_number(section, change, word):
    r = run(section, **change)
    assert r.status == 'refused' and r.uf is None and not r.passed and r.governing is None and not r.checks
    assert any(word in reason for reason in r.refusals), r.refusals


@pytest.mark.parametrize('change', [
    dict(fy=355), dict(fy=0.0), dict(fy=float('nan')), dict(fy=None), dict(L=0.0), dict(L=-4.0), dict(L=float('inf')),
    dict(buckling_length_y=None), dict(buckling_length_z=0.0), dict(N=float('nan')), dict(N='1'), dict(N=True),
    dict(My=1e5), dict(My=(1e5,)), dict(My=(1e5, None)), dict(Mz=(float('inf'), 0)), dict(My='12'),
    dict(qz=-1e3), dict(qz=-1e3, load_height=.3), dict(ltb_method='best'), dict(torsionally_restrained='no'),
    dict(national=None), dict(s460=True), dict(s460=1), dict(thick_box_welds=0),
])
def test_invalid_input_raises(change):
    with pytest.raises(MemberInputError):
        run(HEB200, **change)


@pytest.mark.parametrize('values', [dict(gamma_M1=0), dict(gamma_M1=.9), dict(gamma_M0=float('nan')), dict(gamma_M0=-1),
                                    dict(lambda_LT0=.5), dict(lambda_LT0=-.1), dict(beta=.7), dict(beta=1.1), dict(gamma_M1=11)])
def test_invalid_national_values_raise(values):
    with pytest.raises(MemberInputError):
        NationalValues(**values)


def test_missing_required_input_and_wrong_section_type():
    with pytest.raises(TypeError):
        check_ec3(HEB200, fy=FY, length=4.0, N=-1e5)
    with pytest.raises(MemberInputError):
        run('HEB200', N=-1e5)
