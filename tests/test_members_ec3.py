'''
Member checks to EN 1993-1-1:2005. The expected values are worked out here with separate arithmetic in N and mm, with
critical loads from the finite-element eigenvalue in member_reference, or are published values.
'''
import math

import pytest

from anybuckling.members import MemberInputError, MemberSection, NationalValues, check_ec3
from anybuckling.members import ec3
from member_reference import ALPHA, ec3_chi, eigen_factor, torsion_constant_fd

E, G = 210000.0, 210000 / 2.6
FY = 355e6
HEB200 = MemberSection.rolled_i(.2, .2, .009, .015, .018)
IPE300 = MemberSection.rolled_i(.3, .15, .0071, .0107, .015)
IPE500 = MemberSection.rolled_i(.5, .2, .0102, .016, .021)
WELDED = MemberSection.welded_i(.4, .25, .010, .014)            # flange c/t = 8.57: class 3 in S355
TUBE = MemberSection.tube(.2191, .008, 'hot finished')
HEB300 = MemberSection.rolled_i(.3, .3, .011, .019, .027)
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


def test_curves_change_exactly_at_the_limits_of_table_6_2():
    assert ec3.buckling_curves(MemberSection.rolled_i(.5, .3, .03, .04, .01), False, True) == ('a', 'b')
    assert ec3.buckling_curves(MemberSection.rolled_i(.5, .3, .03, .04000000000002, .01), False, True) == ('b', 'c')
    assert ec3.buckling_curves(MemberSection.rolled_i(.36, .3, .01, .02, .01), False, True) == ('b', 'c')


def test_box_with_thin_welds():
    assert ec3.buckling_curves(BOX, False, thick_box_welds=False) == ('b', 'b')
    # one of the two ratios below 30 is enough
    assert ec3.buckling_curves(MemberSection.welded_box(.6, .3, .019, .020), False, thick_box_welds=True) == ('c', 'c')
    assert ec3.buckling_curves(MemberSection.welded_box(.6, .6, .020, .020), False, thick_box_welds=True) == ('b', 'b')


# ---- section class

@pytest.mark.parametrize('section, loads, expected', [
    (HEB200, dict(N=-1e5), 1), (IPE300, dict(My=(1e4, 0)), 1),
    (IPE300, dict(N=-1e5), 4),                              # web c/t = 35.0 above 42 eps = 34.2
    (IPE500, dict(N=-1e5), 4), (IPE500, dict(N=-1e5, My=(6e5, 6e5)), 1),
    (IPE500, dict(N=-1e5, My=(6e5, 0)), 4),                 # pure compression at the end without moment
    (WELDED, dict(My=(1e4, 0)), 3),                         # flange c/t = 8.57 between 10 eps = 8.14 and 14 eps
    (TUBE, dict(N=-1e5), 1), (MemberSection.tube(.4, .01, 'hot finished'), dict(N=-1e5), 2),
    (MemberSection.tube(.5, .01, 'hot finished'), dict(N=-1e5), 3), (MemberSection.tube(.6, .0099, 'hot finished'), dict(N=-1e5), 4),
    (BOX, dict(N=-1e5), 1), (TEE, dict(N=-1e5), 3), (MemberSection.tee(.2, .01, .15, .015), dict(N=-1e5), 4),
])
def test_section_class(section, loads, expected):
    r = run(section, L=2.0, **loads)
    assert r.steps['section class'] == expected
    assert (r.status == 'refused') == (expected == 4)


def test_class_holds_along_the_whole_member():
    '''The web is class 4 in compression alone, and that is the state wherever the moment is zero.'''
    for loads in (dict(My=(6e4, 0)), dict(My=(0, -6e4)), dict(My=(6e4, -3e4)), dict(My=(6e4, 5e4), qz=-9e4, load_height=0.0)):
        assert run(IPE300, N=-1e5, **loads).status == 'refused'
    # by hand at 50 kNm: compressed part 0.829, limits 32.9 and 37.9 for class 1 and 2, web c/t = 35.0
    assert run(IPE300, N=-1e5, My=(6e4, 5e4)).steps['section class'] == 2
    assert run(IPE300, N=0, My=(6e4, 0)).steps['section class'] == 1


@pytest.mark.parametrize('section', [IPE300, BOX, MemberSection.welded_i(.38, .2, .008, .05), MemberSection.welded_i(.9, .3, .016, .03)])
def test_web_class_uses_the_exact_plastic_stress_block(section):
    '''Neutral axis e from the middle: N = 2 e t fy and M = (Wpl - t e^2) fy. Class 1 must end where Table 5.2 says.'''
    s, eps = section, math.sqrt(235 / 355)
    webs = 1 if s.is_i else 2
    c = s.h - 2 * s.tf - 2 * s.r
    for over, under, below in ((396, 36, 1), (456, 41.5, 2)):
        ratio = c / s.tw / eps
        alpha = (over / ratio + 1) / 13 if over / ratio > 5.5 else under / ratio
        if alpha >= 1:
            continue
        for shift, wanted in ((-1e-6, lambda k: k <= below), (1e-6, lambda k: k > below)):
            e = (alpha + shift - .5) * c
            N, M = 2 * e * webs * s.tw * FY, (s.Wpl_y - webs * s.tw * e ** 2) * FY
            assert e > 0
            assert wanted(ec3._section_class(s, FY, .3 * N, .3 * M, 0.0))


def test_reviewed_case_of_class_3_taken_as_class_2():
    r = run(MemberSection.welded_i(.38, .2, .008, .05), L=1.5, N=-559872, My=(1068235, 1068235), torsionally_restrained=True)
    assert r.steps['section class'] == 3 and r.uf > 1.08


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


def test_wide_box_with_thick_flanges_buckles_laterally():
    '''Wider than deep, but still stronger about y. Slenderness from the eigenvalue, general method, curve d.'''
    box = MemberSection.welded_box(.30, .36, .006, .030)
    assert box.b > box.h and box.Iy > box.Iz
    r = run(box, L=25.0, My=(1041697.8, 1041697.8))
    lam = math.sqrt(box.Wpl_y * 1e9 * 355 / m_cr(box, 25, lambda x: 1.0))
    assert r.uf == pytest.approx(1041697.8e3 / (ec3_chi(lam, 'd') * box.Wpl_y * 1e9 * 355), rel=1e-3)
    assert not r.passed


@pytest.mark.parametrize('section', [MemberSection.welded_box(.1, .6, .012, .025), MemberSection.welded_i(.2, .5, .02, .03)])
def test_bending_about_z_when_that_is_the_strong_axis_is_refused(section):
    r = run(section, L=20.0, Mz=(1e5, 1e5))
    assert r.status == 'refused' and any('strong axis' in reason for reason in r.refusals)
    assert run(section, L=20.0, Mz=(1e5, 1e5), torsionally_restrained=True).status == 'calculated'


@pytest.mark.parametrize('section', [MemberSection.rolled_i(.2, .12, .004, .008, .020), MemberSection.rolled_i(.19, .2, .0065, .010, .018)])
def test_lateral_buckling_with_a_large_root_radius(section):
    s = section
    It = torsion_constant_fd(s.h, s.b, s.tw, s.tf, s.r, .00025)
    r = run(s, L=6.0, My=(2e4, 2e4))
    lam = math.sqrt(s.Wpl_y * 1e9 * 355 / eigen_factor(E, G, s.Iy * 1e12, s.Iz * 1e12, It * 1e12, s.Iw * 1e18, 6e3, moment=lambda x: 1.0))
    assert lam < r.steps['slenderness LT'] < 1.005 * lam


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
    my, mz = 80e6 / (lag(.1, 4.0) * ec3_chi(llt, 'a') * Wy * 355), 10e6 / (Wz * 355)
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
@pytest.mark.parametrize('section, W', [(HEB200, 'pl'), (WELDED, 'el'), (BOX, 'pl')], ids=['HEB', 'welded', 'box'])
@pytest.mark.parametrize('L', [1.0, 3.0, 8.0])
def test_interaction_for_every_table_row(section, W, L, restrained):
    s = section
    My, Mz, N = (3e4, 1.5e4), (-5e3, 5e3), 2e5
    r = run(s, L=L, N=-N, My=My, Mz=Mz, torsionally_restrained=restrained)
    assert (r.steps['section class'] == 3) == (W == 'el')
    ly, lz = (math.sqrt(s.A * FY * L ** 2 / (math.pi ** 2 * E * 1e6 * i)) for i in (s.Iy, s.Iz))
    curves = {id(HEB200): 'bc', id(WELDED): 'bc', id(BOX): 'cc'}[id(s)]
    ny, nz = N / (ec3_chi(ly, curves[0]) * s.A * FY), N / (ec3_chi(lz, curves[1]) * s.A * FY)
    k = factors(s, W == 'pl', s.is_i and not restrained, ly, lz, ny, nz, .8, .4, .8)
    if not s.is_i and not restrained:                 # a box: the larger of both tables
        k = tuple(map(max, k, factors(s, W == 'pl', True, ly, lz, ny, nz, .8, .4, .8)))
    assert (r.steps['kyy'], r.steps['kyz'], r.steps['kzy'], r.steps['kzz']) == pytest.approx(k, rel=1e-6)
    lag_y, lag_z = r.steps['shear lag y'], r.steps['shear lag z']      # tested on their own below
    my = My[0] / (lag_y * r.steps['chi LT'] * getattr(s, f'W{W}_y') * FY)
    mz = 5e3 / (lag_z * getattr(s, f'W{W}_z') * FY)
    assert r.checks['beam-column (6.61)'] == pytest.approx(ny + k[0] * my + k[1] * mz, rel=1e-6)
    if s.is_i and not restrained:           # 6.3.1.4: torsional buckling replaces buckling about z when it is worse
        ncr = (G * 1e6 * s.It + math.pi ** 2 * E * 1e6 * s.Iw / L ** 2) * s.A / (s.Iy + s.Iz)
        nz = max(nz, N / (ec3_chi(math.sqrt(s.A * FY / ncr), 'c') * s.A * FY))
    assert r.checks['beam-column (6.62)'] == pytest.approx(nz + k[2] * my + k[3] * mz, rel=1e-6)


@pytest.mark.parametrize('section, loads, expected', [
    (MemberSection.rolled_i(.3, .15, .0071, .0107, .015), dict(L=6.0, My=(44e3, 44e3), Mz=(24e3, 24e3)), 1.117),
    (HEB300, dict(L=10.0, qz=-22e3, load_height=.15, Mz=(1.2e5, 1.2e5)), 1.103),
    (MemberSection.welded_box(.60, .15, .012, .020), dict(L=14.0, My=(6e5, 6e5), Mz=(1e5, 1e5)), None)])
def test_lateral_buckling_with_bending_about_z_and_no_compression(section, loads, expected):
    '''Tension or no axial force must not give a lower result than a compression of 1 N.'''
    reference = run(section, N=-1.0, **loads).uf
    assert expected is None or reference == pytest.approx(expected, abs=1e-3)
    for N in (0.0, 1.0, 5e4):
        assert run(section, N=N, **loads).uf == pytest.approx(reference, rel=1e-4)


def test_no_jump_at_zero_axial_force():
    for section in (HEB200, HEB300, BOX, TUBE):
        for My in ((0, 0), (4e4, 4e4), (4e4, -2e4)):
            for Mz in ((0, 0), (1e4, 1e4), (-1e4, 5e3)):
                for held in (False, True):
                    a, b = (run(section, L=6.0, N=N, My=My, Mz=Mz, torsionally_restrained=held).uf for N in (-1e-3, 0.0))
                    assert a == pytest.approx(b, rel=1e-6, abs=1e-6)


def test_axial_force_with_moments_of_rounding_size():
    s = MemberSection.welded_i(0.41543020813571646, 0.20771510406785823, 0.02531672722927411, 0.04)
    N = -3998385.076446686
    reference = run(s, L=9.0, N=N).uf
    assert run(s, L=9.0, N=N, My=(5.036169602510492e-13, 0), Mz=(0, 8.893066983713428e-15)).uf == pytest.approx(reference)
    for i in range(200):
        for m in (1e-14, 1e-10, 1e-6):
            assert run(s, L=9.0, N=N * (1 + i / 1000), My=(m, 0), Mz=(0, m / 7)).uf == pytest.approx(reference * (1 + i / 1000), rel=1e-3)


def test_slender_box_uses_the_table_for_members_that_twist():
    s = MemberSection.welded_box(.60, .15, .012, .020)
    loads = dict(L=14.0, N=-1e5, My=(875e3, 875e3), thick_box_welds=False)
    r, held = run(s, **loads), run(s, torsionally_restrained=True, **loads)
    assert r.steps['chi LT'] < 1 and r.steps['kzy'] == pytest.approx(.981269, abs=1e-5)
    assert r.checks['beam-column (6.62)'] == r.uf == pytest.approx(1.060411, abs=1e-4)
    assert held.steps['kzy'] == pytest.approx(.6 * held.steps['kyy'])
    for N in (-1e4, -5e5, -1e6, -1.5e6):              # never below the row for members that do not twist
        for My in ((4e5, 4e5), (4e5, 3e5)):
            one = run(s, L=14.0, N=N, My=My)
            if one.status == 'refused':               # class 4 with much axial force
                assert N <= -1e6
                continue
            assert one.steps['kzy'] >= .6 * one.steps['kyy'] * (1 - 1e-12)
    # also when lateral-torsional buckling does not reduce the resistance
    r = run(MemberSection.welded_box(.90, .32, .045, .046), L=4.5, N=-25.4e6, My=(2.81e6, 2.81e6))
    assert r.steps['chi LT'] == 1 and r.steps['kzy'] == pytest.approx(.949639, abs=1e-5)
    assert 1.087923 <= r.uf < 1.09                    # the difference is shear lag


def test_boxes_with_nearly_equal_inertias():
    s, turned = (MemberSection.welded_box(.30, .285, tw, .015) for tw in (.01828799696002, .01828799696006))
    assert run(s, L=30.0, My=(65e4, 65e4)).uf == pytest.approx(1.157157, abs=1e-4)
    assert run(turned, L=30.0, Mz=(65e4, 65e4)).status == 'refused'
    square = MemberSection.welded_box(.3, .3, .015, .015)
    a, b = run(square, L=30.0, My=(65e4, 65e4)), run(square, L=30.0, Mz=(65e4, 65e4))
    assert a.uf == b.uf and 'lateral-torsional buckling' not in a.checks


def test_small_end_moment_of_the_same_sign_is_not_a_part_of_its_own():
    s = MemberSection.welded_i(.30, .34995, .016, .020)
    r = run(s, L=.35, My=(10000, 100), Mz=(8000, 8000), torsionally_restrained=True)
    assert r.uf == pytest.approx(.150895, abs=1e-5) and r.steps['shear lag y'] == pytest.approx(.477071, abs=1e-5)


def test_small_opposite_moment_with_bending_about_the_other_axis():
    '''The web alone may carry the small moment only when the flanges have no other bending.'''
    s = MemberSection.welded_i(.30, .34995, .016, .020)
    assert run(s, L=10.0, My=(10000, -495), Mz=(0, 28e4), torsionally_restrained=True).uf >= 2.414
    assert run(s, L=10.0, My=(10000, -495), torsionally_restrained=True).uf < .1
    for section in (s, BOX):
        for My, Mz in (((10000, -100), (0, 28e3)), ((10000, 10000), (28e3, -100)))[:1 if section.is_i else 2]:
            r = run(section, L=10.0, My=My, Mz=Mz, torsionally_restrained=True)
            assert r.status == 'refused' and any('opposite sign' in reason for reason in r.refusals)
        # noise from an analysis does not count
        a, b = (run(section, L=10.0, My=(10000, m), Mz=(0, 28e3), torsionally_restrained=True).uf for m in (0, -1e-3))
        assert a == pytest.approx(b, rel=1e-5)


@pytest.mark.parametrize('L', [1.0, 4.0, 10.0])
@pytest.mark.parametrize('tube, W, curve', [(TUBE, 'pl', 'a'), (MemberSection.tube(.5, .01, 'cold formed'), 'el', 'c')])
def test_tube_in_one_plane(tube, W, curve, L):
    '''A row for round tubes is missing in Table B.1; the row for rectangular hollow sections is used.'''
    lam = math.sqrt(tube.A * FY * L ** 2 / (math.pi ** 2 * E * 1e6 * tube.Iy))
    n = 2e5 / (ec3_chi(lam, curve) * tube.A * FY)
    k = .8 * (1 + (min(lam - .2, .8) if W == 'pl' else .6 * min(lam, 1)) * n)
    expected = n + k * 3e4 / (getattr(tube, f'W{W}_y') * FY)
    for loads in (dict(My=(3e4, 1.5e4)), dict(Mz=(-1.5e4, -3e4))):
        r = run(tube, L=L, N=-2e5, **loads)
        assert r.checks['beam-column (6.61)'] == pytest.approx(expected, rel=1e-6) and r.notes


def test_tube_does_not_depend_on_the_direction_of_the_axes():
    for angle in (0, 10, 37, 45, 80, 90, 143):
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        a, b = (6e4, -4e4), (1e4, 2e4)          # moments about two perpendicular axes, then turned
        r = run(TUBE, N=-4e5, My=tuple(c * x + s * y for x, y in zip(a, b)), Mz=tuple(-s * x + c * y for x, y in zip(a, b)))
        assert r.checks['beam-column (6.61)'] == pytest.approx(run(TUBE, N=-4e5, My=a, Mz=b).checks['beam-column (6.61)'], rel=1e-4)


@pytest.mark.parametrize('N, My, Mz, qz', [
    (-4e5, (-64000, 89000), (-12000, -23000), -42000), (-1324582, (29052, 24551), (-1997, 24973), -15843),
    (-1324582, (29052, 24551), (-1997, 24973), 0.0), (-1e6, (3e4, -1e4), (2e4, 3e4), 0.0), (-1e6, (3e4, -3e4), (0.0, 1e2), 1e3)])
def test_tube_is_not_below_any_single_direction(N, My, Mz, qz):
    r = run(TUBE, N=N, My=My, Mz=Mz, qz=qz)
    for angle in [i / 5 for i in range(900)]:
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        one = run(TUBE, N=N, My=tuple(c * a + s * b for a, b in zip(My, Mz)), qz=c * qz)
        assert r.uf >= one.uf * (1 - 1e-9)


# ---- shear lag and flange-induced buckling (EN 1993-1-5)

def lag(b0, Le):
    '''Table 3.1, the lower of hogging and sagging, and equation (3.5).'''
    k = b0 / Le
    if k <= .02:
        return 1.0
    if k <= .7:
        beta = min(1 / (1 + 6 * (k - 1 / (2500 * k)) + 1.6 * k ** 2), 1 / (1 + 6.4 * k ** 2))
    else:
        beta = 1 / (8.6 * k)
    return max(beta, beta ** k)


@pytest.mark.parametrize('loads, Le', [
    (dict(My=(1e4, 1e4)), 2.0), (dict(My=(1e4, 0)), 2.0), (dict(My=(1e4, -1e4)), 1.0), (dict(My=(1e4, 5e3)), 2.0),
    (dict(My=(-2e3, 1e4)), 2 / 1.2), (dict(qz=-1e4, load_height=0.0), 2.0),
    (dict(qz=1e4, My=(-1e4 / 3, -1e4 / 3), load_height=0.0), 2 * (.5 - math.sqrt(1 / 12))),
    (dict(qz=1e4, My=(-3e3, -3e3), load_height=0.0), 2 * (.5 - math.sqrt(.25 - .15))),
    (dict(qz=1e4, My=(-1e2, -1e2), load_height=0.0), 4 * math.sqrt(.25 - .005))])
def test_shear_lag_of_the_flanges(loads, Le):
    '''2 m long. The part of the member around the largest moment without a zero; what follows beyond an end is unknown.'''
    r = run(HEB200, L=2.0, **loads)
    a, b = loads.get('My', (0, 0))
    largest = max(abs(a + (b - a) * x + loads.get('qz', 0) * 4 * x * (1 - x) / 2) for x in (i / 1000 for i in range(1001)))
    assert r.steps['shear lag y'] == pytest.approx(largest / lagged(HEB200, largest, lag(.1, Le)), rel=1e-6)
    assert r.checks['cross-section'] == pytest.approx(lagged(HEB200, largest, lag(.1, Le)) / (642.547e-6 * FY), rel=1e-4)


def web_modulus(s, axis='y', plastic=True):
    '''Modulus of the web plates alone; elastic at the outer edge of the section.'''
    if axis == 'y':
        d, t, h = s.h - 2 * s.tf, s.tw * (1 if s.is_i else 2), s.h
    else:
        d, t, h = s.b - 2 * s.tw, 2 * s.tf, s.b
    return t * d ** 2 / 4 if plastic else t * d ** 3 / 6 / h


def lagged(s, M, factor):
    '''Equivalent moment about y for class 1 and 2: flanges reduced by the factor. A small moment may use the web alone.'''
    return M * min(1 / factor, s.Wpl_y / web_modulus(s) if M <= .05 * s.Wpl_y * FY else math.inf)


def test_shear_lag_where_the_ends_govern_over_a_larger_moment_at_the_middle():
    '''3000 Nm at the middle and 2000 Nm at the ends, with zeros 0.225 m from the ends.'''
    zero = 2 * (.5 - math.sqrt(.25 - .1))
    ends, middle = lagged(HEB200, 2e3, lag(.1, zero)), lagged(HEB200, 3e3, lag(.1, 2 - 2 * zero))
    assert ends > middle
    r = run(HEB200, L=2.0, qz=1e4, My=(-2e3, -2e3), load_height=0.0)
    assert r.checks['cross-section'] == pytest.approx(ends / (642.547e-6 * FY), rel=1e-4)


def test_shear_lag_of_a_box_in_both_planes():
    r = run(BOX, L=2.0, My=(1e4, 0), Mz=(0, 1e4))
    assert (r.steps['shear lag y'], r.steps['shear lag z']) == pytest.approx((lag(.1, 2.0), lag(.15, 2.0)))


def test_reviewed_case_of_shear_lag():
    assert run(MemberSection.welded_i(.30, .30, .033, .0225), L=4.05, qz=-417189, load_height=0.0, torsionally_restrained=True).uf > 1.0001


def test_shear_lag_at_the_smaller_moment():
    '''The smaller moment is close to a zero, so its flanges carry less. The result for the section is 1.048433.'''
    s = MemberSection.welded_i(.16, .60, .011, .027)
    r = run(s, L=.66, buckling_length_y=.33, buckling_length_z=.33, buckling_length_t=.33, N=-8536000, My=(45900, -29400),
            torsionally_restrained=True)
    assert r.uf >= 1.048433
    zero, share = .66 * 459 / 753, s.Wel_y / web_modulus(s, 'y', False)       # both moments are below 5 %
    both = [45900 * min(1 / lag(.3, zero), share), 29400 * min(1 / lag(.3, .66 - zero), share)]
    assert r.steps['shear lag y'] == pytest.approx(45900 / max(both))


def test_vanishing_end_moment_does_not_change_the_result():
    '''The hogging part next to the end is then very short, but the web alone carries its moment.'''
    reference = run(HEB200, L=2.0, qz=-1e4, load_height=0.0).uf
    for m in (1e-20, 1e-3, 1.0, 10.0):
        assert run(HEB200, L=2.0, qz=-1e4, load_height=0.0, My=(m, 0)).uf == pytest.approx(reference, rel=2e-3)
    s = MemberSection.welded_i(.16, .60, .011, .027)
    loads = dict(L=.66, buckling_length_y=.33, buckling_length_z=.33, buckling_length_t=.33, N=-8536000, torsionally_restrained=True)
    assert run(s, My=(5e4, -1), **loads).uf == pytest.approx(run(s, My=(5e4, 0), **loads).uf, rel=1e-3)


def eta_section_capacity(s, factor, N):
    '''Exact plastic moment of an I-section with flanges of the reduced width, at the axial force N.'''
    b, hw = factor * s.b, s.h - 2 * s.tf
    left = 2 * b * s.tf + hw * s.tw - N / FY            # area that is free for bending, taken from the outside
    if left <= 2 * b * s.tf:
        depth = left / 2 / b
        return 2 * b * depth * (s.h / 2 - depth / 2) * FY
    e = N / FY / s.tw / 2
    return (b * s.tf * (s.h - s.tf) + s.tw * (hw ** 2 / 4 - e ** 2)) * FY


def test_shear_lag_with_a_large_axial_force():
    s = MemberSection.welded_i(.30, .60, .04, .045)
    r = run(s, L=.80, N=-18607680, qz=-2e6, load_height=0.0, torsionally_restrained=True)
    assert r.uf > 1.043144
    # a small moment is still the largest one, so its shear lag also counts for the axial force
    assert run(s, L=.80, N=-19.5e6, qz=-1e5, load_height=0.0, torsionally_restrained=True).uf > 1.036176
    # loads that the section with reduced flanges just carries must not come out below 1, apart from the approximation
    # of (6.36) for a small axial force (measured in docs/review/checks)
    for n in (.3, .5, .7, .9):
        for L in (.8, 1.5, 3.0):
            factor = lag(.3, L)
            N = n * factor * s.A * FY
            M = eta_section_capacity(s, factor, N)
            assert run(s, L=L, N=N, qz=-8 * M / L ** 2, load_height=0.0, national=NationalValues()).checks.get('cross-section', 2) > .97


def test_reviewed_case_of_shear_lag_next_to_a_shorter_span():
    '''Unloaded 3 m span beside a loaded 9 m span: Le = 4.6875 m over the support; the result there is 1.000532.'''
    r = run(MemberSection.welded_i(.20, .23, .012, .019), L=3.0, My=(0, -308682.4612), torsionally_restrained=True)
    assert r.uf > 1.000532


def test_vanishing_uniform_load():
    s = MemberSection.rolled_i(.08, .045, .004, .005, .004)
    for q in (5e-324, 1e-300, -1e-160):
        r = run(s, L=.5, My=(100, 100), qz=q, load_height=0.0)
        assert r.uf == pytest.approx(run(s, L=.5, My=(100, 100)).uf, rel=1e-9)
        assert run(s, L=math.sqrt(12), qz=q, load_height=0.0, torsionally_restrained=True).uf < 1e-100


def test_box_web_check_in_both_planes():
    box = MemberSection.welded_box(.600, .296, .0985, .003)
    turned = MemberSection.welded_box(.296, .600, .003, .0985)
    for r in (run(box, L=6.0, Mz=(4e6, 4e6), torsionally_restrained=True), run(turned, L=6.0, My=(4e6, 4e6), torsionally_restrained=True)):
        assert r.status == 'refused' and any('(8.1)' in reason for reason in r.refusals)


def test_flange_under_axial_compression_also_needs_the_web():
    s = MemberSection.welded_i(.226, .80, .004, .060)
    for My in ((0, 0), (1, 1)):
        r = run(s, L=3.0, fy=460e6, N=-30e6, My=My, torsionally_restrained=True)
        assert r.status == 'refused' and any('(8.1)' in reason for reason in r.refusals)


def test_shear_lag_with_bending_about_both_axes():
    '''Flanges of the reduced width have an elastic modulus about z that falls with the square of the width.'''
    s = MemberSection.welded_i(.30, .36, .016, .020)
    r = run(s, L=1.0, My=(9000, 9000), Mz=(264000, 264000), torsionally_restrained=True)
    b = lag(.18, 1.0) * .36
    Iy, Iz = b * .02 ** 3 / 6 + b * .02 * .28 ** 2 / 2 + .016 * .26 ** 3 / 12, .02 * b ** 3 / 6 + .26 * .016 ** 3 / 12
    assert r.steps['section class'] == 3
    exact = 9000 * .15 / Iy / FY + 264000 * b / 2 / Iz / FY
    assert exact <= r.uf < 1.05 * exact
    box = MemberSection.welded_box(.3, .2, .012, .012)
    one = run(box, L=1.0, My=(5e4, 5e4), Mz=(4e4, 4e4), torsionally_restrained=True).checks['cross-section']
    far = run(box, L=20.0, My=(5e4, 5e4), Mz=(4e4, 4e4), torsionally_restrained=True).checks['cross-section']
    assert one == pytest.approx(far / min(lag(.1, 1.0), lag(.15, 1.0)))


def test_moment_that_only_just_reaches_zero():
    '''The two zeros are 4e-9 apart; the discriminant alone rounds to a negative number.'''
    s = MemberSection.welded_i(.30, .36, .016, .020)
    r = run(s, L=1.0, My=(40000, 52000), qz=-366428.0680158621, load_height=0.0, torsionally_restrained=True)
    parts = [lagged(s, 40000, lag(.18, .46725)), lagged(s, 52000, lag(.18, .53275))]
    assert r.steps['shear lag y'] == pytest.approx(52000 / max(parts), rel=1e-3)


def test_two_zeros_close_together():
    '''Each end part ends at its own zero, 0.2499012 m from the end. That puts it just beyond 0.7 in Table 3.1.'''
    s = MemberSection.welded_i(.30, .34995, .016, .020)
    r = run(s, L=.5, My=(1000, 1000), Mz=(23500, 23500), qz=-32000.005, load_height=0.0, torsionally_restrained=True)
    assert r.steps['shear lag y'] == pytest.approx(1 / (8.6 * .174975 / .249901179) ** (.174975 / .249901179), rel=1e-6)
    assert r.uf == pytest.approx(1.006162, abs=2e-5)


def test_nearly_constant_moment_has_no_zero():
    for q in (1e-9, -1e-9, 1e-3, -1e-3):
        assert run(HEB200, L=2.0, My=(5e4, 5e4), qz=q, load_height=0.0).steps['shear lag y'] == pytest.approx(lag(.1, 2.0))


def test_shear_lag_just_above_its_limit():
    s = MemberSection.welded_i(.16, .80, .003, .035)
    r = run(s, L=19.9, qz=-2500, load_height=0.0, torsionally_restrained=True)
    assert r.steps['shear lag y'] <= (1 / (1 + 6.4 * (.4 / 19.9) ** 2)) ** (.4 / 19.9)


def test_flanges_in_tension_need_no_support_from_the_web():
    s = MemberSection.welded_i(.226, .80, .004, .060)
    assert run(s, L=3.0, fy=460e6, N=30e6, My=(1e5, 1e5), torsionally_restrained=True).status == 'calculated'
    assert run(s, L=3.0, fy=460e6, N=1e6, My=(1e6, 1e6), torsionally_restrained=True).status == 'refused'
    # the largest moments are at opposite ends, and no section has a compressed flange
    assert run(s, L=25.0, fy=460e6, N=10e6, My=(0, 44e4), Mz=(45e4, 0), torsionally_restrained=True).status == 'calculated'
    assert run(s, L=25.0, fy=460e6, N=10e6, My=(0, 44e4), Mz=(0, 45e4), torsionally_restrained=True).status == 'refused'


def test_web_that_cannot_hold_the_flange_in_place_is_refused():
    '''EN 1993-1-5 (8.1): h_w/t_w = 100 against 0.55 E/fy sqrt(A_w/A_fc) = 84.0 (61.1 for class 1 and 2).'''
    r = run(MemberSection.welded_i(.52, .40, .004, .060), L=6.0, My=(35e5, 35e5), torsionally_restrained=True)
    assert r.status == 'refused' and any('(8.1)' in reason for reason in r.refusals)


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
    # both N and M with the shear lag factor
    assert r.checks['cross-section'] == pytest.approx((.5 + .5 * 1e8 / reduced) / lag(.1, .5), rel=1e-4)
    assert run(HEB200, L=.5, N=.5 * npl).checks['cross-section'] == pytest.approx(.5, rel=1e-4)


def test_cross_section_factor_scales_with_the_load():
    for section in (HEB200, WELDED, TUBE, BOX):
        one = run(section, L=1.0, N=2e5, My=(2e4, 1e4), Mz=(5e3, 0)).checks['cross-section']
        two = run(section, L=1.0, N=4e5, My=(4e4, 2e4), Mz=(1e4, 0)).checks['cross-section']
        assert two == pytest.approx(2 * one, rel=1e-9)


def test_partial_factors():
    r0 = run(HEB200, L=6.0, N=-5e5, My=(8e4, 0))
    r1 = run(HEB200, L=6.0, N=-5e5, My=(8e4, 0), national=NationalValues(gamma_M1=1.1))
    assert r1.checks['flexural buckling z'] == pytest.approx(1.1 * r0.checks['flexural buckling z'])
    assert r1.checks['cross-section'] == r0.checks['cross-section']
    r2 = run(HEB200, L=6.0, N=-5e5, My=(8e4, 0), national=NationalValues(gamma_M0=1.1))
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
    (TEE, dict(Mz=(1e3, 0)), 'T-section'), (HEB200, dict(fy=500e6, N=-1e5), '460'), (HEB200, dict(fy=214.9e6, N=-1e5), '215'),
    (HEB200, dict(buckling_length_z=8.0, N=-1e5), 'buckling length'), (HEB200, dict(buckling_length_y=1.0, N=-1e5), 'buckling length'),
    (HEB200, dict(L=.3, My=(1e5, -1e5)), 'shear'), (HEB200, dict(L=.1, Mz=(5e4, -5e4)), 'shear'),
    (MemberSection.welded_i(.9, .3, .01, .02), dict(My=(1e5, 0)), 'shear buckling'),
    (MemberSection.tube(.1, .0029, 'hot finished'), dict(N=-1e4), '3 mm'),
    (MemberSection.rolled_i(.10, .10, .002999999999999, .007, .004), dict(N=-2e4), '3 mm'),
    (HEB200, dict(buckling_length_z=4.000000000002, N=-2e4), 'buckling length'),
    (MemberSection.rolled_i(.9, .4, .09, .12, .03), dict(N=-1e5), 'Table 6.2'),
    (IPE300, dict(L=6.0, qz=-2e4, load_height=.31), 'load_height'), (IPE300, dict(L=6.0, qz=-13e3, load_height=.1501), 'load_height'),
    (IPE300, dict(L=6.0, qz=-13e3, load_height=.15000000000002), 'load_height'),
    (IPE300, dict(L=6.0, qz=-13e3, load_height=.2, torsionally_restrained=True), 'load_height'),
    (MemberSection.rolled_i(.6000000000001, .50, .05, .11, .02), dict(N=-2e6), 'Table 6.2'),
])
def test_outside_the_scope_is_refused_without_a_number(section, change, word):
    r = run(section, **change)
    assert r.status == 'refused' and r.uf is None and not r.passed and r.governing is None and not r.checks
    assert any(word in reason for reason in r.refusals), r.refusals


@pytest.mark.parametrize('change', [
    dict(fy=355), dict(fy=0.0), dict(fy=float('nan')), dict(fy=None), dict(L=0.0), dict(L=-4.0), dict(L=float('inf')),
    dict(buckling_length_y=None), dict(buckling_length_z=0.0), dict(N=float('nan')), dict(N='1'), dict(N=True),
    dict(My=1e5), dict(My=(1e5,)), dict(My=(1e5, None)), dict(Mz=(float('inf'), 0)), dict(My='12'),
    dict(qz=-1e3), dict(L=4000.0), dict(L=1e82), dict(L=1e-200), dict(buckling_length_z=1e-300), dict(L=1000.0, buckling_length_z=1001.0), dict(L=.01, buckling_length_z=.005), dict(N=-1e200), dict(My=(1e200, 0)), dict(qz=1e200, load_height=0.0), dict(ltb_method='best'), dict(torsionally_restrained='no'),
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


def test_example_in_the_package_documentation():
    import anybuckling.members
    lines = [line[4:] for line in anybuckling.members.__doc__.splitlines() if line.startswith('    ')]
    values = {}
    exec('\n'.join(lines[:-1]), values)
    r, shown = values['result'], eval(lines[-1].split('#')[1])
    assert (r.passed, round(r.uf, 3), r.governing) == shown
