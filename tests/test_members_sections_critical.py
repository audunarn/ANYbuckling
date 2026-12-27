'''Section constants and elastic critical loads of members, against published values and independent solutions.'''
import math

import pytest

from anybuckling.members import MemberInputError, MemberSection
from anybuckling.members import critical
from member_reference import box_torsion_constant_fd, eigen_factor, plate_torsion_constant_fd, torsion_constant_fd

E, G = 210e9, 81e9
MM = 1e-3


def rolled(h, b, tw, tf, r):
    return MemberSection.rolled_i(h * MM, b * MM, tw * MM, tf * MM, r * MM)


HEB200 = rolled(200, 200, 9, 15, 18)
IPE300 = rolled(300, 150, 7.1, 10.7, 15)
IPE500 = rolled(500, 200, 10.2, 16, 21)
TEE = MemberSection.tee(100 * MM, 10 * MM, 150 * MM, 15 * MM)
CRUCIFORM = dict(A=4e-3, Iy=10 * 200 ** 3 / 12 * 1e-12, Iz=10 * 200 ** 3 / 12 * 1e-12, It=2 * 200 * 1000 / 3 * 1e-12, Iw=0.0)

# Published (EN 10365 tables): A cm2, Iy cm4, Iz cm4, It cm4, Iw 1e3 cm6, Wel,y, Wpl,y, Wel,z, Wpl,z cm3
PUBLISHED = [
    (HEB200, 78.08, 5696, 2003, 59.28, 171.1, 569.6, 642.5, 200.3, 305.8),
    (IPE300, 53.81, 8356, 603.8, 20.12, 125.9, 557.1, 628.4, 80.50, 125.2),
    (IPE500, 115.5, 48200, 2142, 89.29, 1249, 1928, 2194, 214.2, 335.9),
]


@pytest.mark.parametrize('s, A, Iy, Iz, It, Iw, Wy, Wply, Wz, Wplz', PUBLISHED, ids=['HEB200', 'IPE300', 'IPE500'])
def test_rolled_section_against_published_values(s, A, Iy, Iz, It, Iw, Wy, Wply, Wz, Wplz):
    assert s.A * 1e4 == pytest.approx(A, rel=1e-3)
    assert s.Iy * 1e8 == pytest.approx(Iy, rel=1e-3)
    assert s.Iz * 1e8 == pytest.approx(Iz, rel=1e-3)
    # Published torsion constants come from an expression that is a few per cent high for large root radii. The
    # finite-difference solution below is the real check
    assert .97 * It < s.It * 1e8 < 1.005 * It
    assert s.Iw * 1e9 == pytest.approx(Iw, rel=2e-3)
    assert (s.Wel_y * 1e6, s.Wpl_y * 1e6) == pytest.approx((Wy, Wply), rel=1e-3)
    assert (s.Wel_z * 1e6, s.Wpl_z * 1e6) == pytest.approx((Wz, Wplz), rel=1e-3)


@pytest.mark.parametrize('h, b, tw, tf, r', [(200, 200, 9, 15, 18), (300, 150, 7, 11, 15), (120, 120, 12, 12, 12),
                                             (300, 300, 20, 40, 27), (200, 100, 4, 16, 12)])
def test_rolled_torsion_constant_against_finite_differences(h, b, tw, tf, r):
    reference = torsion_constant_fd(h, b, tw, tf, r, .5) * 1e-12
    assert rolled(h, b, tw, tf, r).It == pytest.approx(reference, rel=.01)


def test_welded_i_torsion_constant_is_not_above_finite_differences():
    s = MemberSection.welded_i(.3, .2, .010, .020)
    reference = torsion_constant_fd(300, 200, 10, 20, 0, .5) * 1e-12
    assert .95 * reference < s.It <= reference


@pytest.mark.parametrize('b, h', [(8, 10), (12, 14)])
def test_rolled_torsion_constant_over_its_whole_range(b, h):
    '''Points between those of the table, and its corners, in units of the flange thickness.'''
    for tw in (.25, .4375, .6875, .875, 1.125, 1.375, 1.5):
        for r in (0, .125, .625, 1.125, 1.75, 2.25, 2.75, 3):
            if (b - tw) / 2 - r < 1:
                continue
            reference = torsion_constant_fd(h, b, tw, 1, r, 1 / 32)         # tw/2 is a whole number of cells
            It = rolled(h * 10, b * 10, tw * 10, 10, r * 10).It * 1e8
            assert .98 * reference < It < reference, (tw, r)


def test_reviewed_torsion_constant_of_a_very_stocky_section():
    assert MemberSection.rolled_i(.064, .054, .018, .016, .002).It < 2.3699e-7


@pytest.mark.parametrize('tw', [.25, .5, 1, 1.5])
@pytest.mark.parametrize('outstand', [.5, 1, 3])
def test_torsion_constant_of_plates_is_on_the_safe_side(tw, outstand):
    '''In units of the flange thickness. The junction is not included, so stocky sections are well below.'''
    b, more = tw + 2 * outstand, 1 + 1e-9         # just inside the limits, whatever the rounding
    for hw in (1, 2, 6):
        reference = plate_torsion_constant_fd([(b / 2, 0, 1), (tw / 2, 1, 1 + hw), (b / 2, 1 + hw, 2 + hw)], 1 / 16)
        assert .6 * reference < MemberSection.welded_i((hw + 2) / 100 * more, b / 100 * more, tw / 100, .01).It * 1e8 < reference
    for tw_, hw in ((tw, tw), (tw, 5), (2, 2)):
        b = tw_ + 2 * outstand
        reference = plate_torsion_constant_fd([(tw_ / 2, 0, hw), (b / 2, hw, hw + 1)], 1 / 16)
        assert .7 * reference < MemberSection.tee(hw / 100 * more, tw_ / 100, b / 100 * more, .01 * more).It * 1e8 < reference
    if outstand == 3 and tw <= .5:
        assert MemberSection.tee(.05, tw / 100, b / 100, .01).It * 1e8 > .95 * plate_torsion_constant_fd([(tw / 2, 0, 5), ((tw + 6) / 2, 5, 6)], 1 / 16)


@pytest.mark.parametrize('make', [
    lambda: MemberSection.welded_i(.045, .009, .006, .020), lambda: MemberSection.welded_i(.045, .0159, .006, .010),
    lambda: MemberSection.welded_i(.0299, .1, .006, .010), lambda: MemberSection.tee(.08, .020, .060, .005),
    lambda: MemberSection.tee(.08, .010, .0199, .010), lambda: MemberSection.tee(.0099, .010, .06, .010),
    lambda: MemberSection.welded_i(.06, .02999999999999, .01, .02), lambda: MemberSection.tee(.08, .02000000000001, .06, .01),
    lambda: MemberSection.welded_box(.04000000000000001, .20, .003, .020), lambda: MemberSection.welded_box(.30, .30, .003, .140)])
def test_stocky_plates_outside_the_verified_range_are_refused(make):
    with pytest.raises(MemberInputError):
        make()


def test_closed_torsion_constant_is_on_the_safe_side():
    for t in (.01, .02, .04):
        reference = box_torsion_constant_fd(.3, .2, t, t, .002)
        assert .85 * reference < MemberSection.welded_box(.3, .2, t, t).It < reference


@pytest.mark.parametrize('dims', [(.3, .15, .002, .0107, .015), (.3, .15, .0071, .0107, .033), (.3, .08, .0071, .0107, .03)])
def test_rolled_proportions_outside_the_verified_range_are_refused(dims):
    with pytest.raises(MemberInputError):
        MemberSection.rolled_i(*dims)


def test_tube_and_box_against_hand_values():
    t = MemberSection.tube(.2191, .008, 'hot finished')
    # EN 10210-2: 53.1 cm2, 2960 cm4, 5919 cm4, 270 cm3, 357 cm3
    assert t.A * 1e4 == pytest.approx(53.1, rel=2e-3)
    assert (t.Iy * 1e8, t.It * 1e8) == pytest.approx((2960, 5919), rel=1e-3)
    assert (t.Wel_y * 1e6, t.Wpl_y * 1e6) == pytest.approx((270, 357), rel=2e-3)
    b = MemberSection.welded_box(.3, .2, .010, .012)
    # by hand, mm: A = 2*200*12 + 2*276*10; Iy = (200*300^3 - 180*276^3)/12; Iz = (300*200^3 - 276*180^3)/12
    assert b.A == pytest.approx(10320e-6)
    assert b.Iy == pytest.approx((200 * 300 ** 3 - 180 * 276 ** 3) / 12 * 1e-12)
    assert b.Iz == pytest.approx((300 * 200 ** 3 - 276 * 180 ** 3) / 12 * 1e-12)
    assert b.Wpl_y == pytest.approx((200 * 300 ** 2 - 180 * 276 ** 2) / 4 * 1e-9)
    assert b.Wpl_z == pytest.approx((300 * 200 ** 2 - 276 * 180 ** 2) / 4 * 1e-9)
    # Bredt: 4 (190*288)^2 / (2*190/12 + 2*288/10)
    assert b.It == pytest.approx(4 * (190 * 288) ** 2 / (2 * 190 / 12 + 2 * 288 / 10) * 1e-12)


def test_tee_by_hand():
    # mm: web 100x10, flange 150x15; centroid from the web tip
    zc = (1000 * 50 + 2250 * 107.5) / 3250
    assert TEE.A == pytest.approx(3250e-6)
    assert TEE.z_shear_centre == pytest.approx((107.5 - zc) * MM)
    assert TEE.Iy == pytest.approx((10 * 100 ** 3 / 12 + 1000 * (zc - 50) ** 2 + 150 * 15 ** 3 / 12 + 2250 * (107.5 - zc) ** 2) * 1e-12)
    assert TEE.Iz == pytest.approx((100 * 10 ** 3 + 15 * 150 ** 3) / 12 * 1e-12)


@pytest.mark.parametrize('bad', [
    lambda: rolled(200, 200, 0, 15, 18), lambda: rolled(200, 200, -9, 15, 18), lambda: rolled(200, 200, float('nan'), 15, 18),
    lambda: rolled(200, 200, 9, 15, float('inf')), lambda: rolled(30, 200, 9, 15, 0), lambda: rolled(200, 20, 9, 15, 18),
    lambda: rolled(200, 200, 9, 80, 30), lambda: rolled(200, 200, 9, 15, -1),
    lambda: MemberSection.rolled_i(200, 200, 9, 15, 18),        # mm given as m
    lambda: MemberSection.rolled_i(.2, .2, .009, True, .018), lambda: MemberSection.rolled_i(.2, .2, '9', .015, .018),
    lambda: MemberSection.rolled_i(.2, .2, None, .015, .018),
    lambda: MemberSection.tube(.2, .1, 'hot finished'), lambda: MemberSection.tube(.2, .008, 'seamless'),
    lambda: MemberSection.welded_box(.3, .02, .01, .012), lambda: MemberSection.tee(.1, .01, .005, .015),
])
def test_invalid_sections_are_refused(bad):
    with pytest.raises(MemberInputError):
        bad()


def test_flexural_load_against_eigenvalue():
    n = critical.n_cr_flexural(E, HEB200.Iz, 4.0)
    assert n == pytest.approx(math.pi ** 2 * E * HEB200.Iz / 16)
    assert n == pytest.approx(eigen_factor(E, G, HEB200.Iy, HEB200.Iz, HEB200.It, HEB200.Iw, 4, A=HEB200.A, compression=1), rel=5e-4)


def test_torsional_load_against_eigenvalue():
    c = CRUCIFORM
    n = critical.n_cr_torsional(E, G, c['A'], c['Iy'], c['Iz'], c['It'], c['Iw'], 0.0, 2.0)
    assert n == pytest.approx(3240e3, rel=1e-9)
    assert n == pytest.approx(eigen_factor(E, G, c['Iy'], c['Iz'], c['It'], 0, 2, A=c['A'], compression=1), rel=5e-4)


@pytest.mark.parametrize('L', [.5, 1.0, 2.0, 4.0])
def test_flexural_torsional_load_against_eigenvalue(L):
    s = TEE
    n = critical.n_cr_flexural_torsional(E, G, s.A, s.Iy, s.Iz, s.It, s.Iw, s.z_shear_centre, L, L)
    nz = critical.n_cr_flexural(E, s.Iz, L)
    nt = critical.n_cr_torsional(E, G, s.A, s.Iy, s.Iz, s.It, s.Iw, s.z_shear_centre, L)
    assert n < min(nz, nt)
    lowest = min(n, critical.n_cr_flexural(E, s.Iy, L))
    assert lowest == pytest.approx(eigen_factor(E, G, s.Iy, s.Iz, s.It, s.Iw, L, A=s.A, compression=1, z0=s.z_shear_centre), rel=5e-4)


def test_flexural_torsional_reduces_to_the_lower_mode_without_eccentricity():
    s = HEB200
    n = critical.n_cr_flexural_torsional(E, G, s.A, s.Iy, s.Iz, s.It, s.Iw, 0.0, 4, 4)
    nt = critical.n_cr_torsional(E, G, s.A, s.Iy, s.Iz, s.It, s.Iw, 0.0, 4)
    assert n == pytest.approx(min(critical.n_cr_flexural(E, s.Iz, 4), nt))


def m_cr(s, L, a, b, q=0.0, height=0.0):
    return critical.lateral_torsional_factor(E, G, s.Iz, s.It, s.Iw, L, a, b, q, height)


def test_uniform_moment_against_closed_form():
    s, L = IPE300, 4.0
    exact = math.pi / L * math.sqrt(E * s.Iz * (G * s.It + math.pi ** 2 * E * s.Iw / L ** 2))
    assert m_cr(s, L, 1.0, 1.0) == pytest.approx(exact, rel=1e-9)


@pytest.mark.parametrize('s', [IPE300, IPE500, HEB200], ids=['IPE300', 'IPE500', 'HEB200'])
@pytest.mark.parametrize('L', [2.0, 8.0])
@pytest.mark.parametrize('a, b, q, height', [
    (1, 0, 0, 0), (1, .5, 0, 0), (1, -.5, 0, 0), (1, -1, 0, 0), (0, 0, -1, 0), (0, 0, -1, .5), (0, 0, -1, -.5),
    (0, 0, 1, .5), (0, 0, 1, -.5), (1, 0, -1, .5), (.5, .5, -1, .5), (1, 1, -.5, .5)])
def test_lateral_torsional_factor_against_eigenvalue(s, L, a, b, q, height):
    '''End moments in kNm; q in units of 8/L^2 kN/m so that it gives 1 kNm at midspan; height in section depths.'''
    qz, h = q * 8 / L ** 2, height * s.h
    reference = eigen_factor(E, G, s.Iy, s.Iz, s.It, s.Iw, L, moment=lambda x: a * (1 - x / L) + b * x / L + qz * x * (L - x) / 2,
                             q_down=-qz, height=h)
    assert m_cr(s, L, a, b, qz, h) == pytest.approx(reference, rel=2e-3)


def test_lateral_torsional_factor_symmetries():
    s = IPE500
    assert m_cr(s, 6, 2, 1) == pytest.approx(m_cr(s, 6, 1, 2), rel=1e-9)
    assert m_cr(s, 6, -2, -1) == pytest.approx(m_cr(s, 6, 1, 2), rel=1e-9)
    assert m_cr(s, 6, 1, 1, -2e-2, .25) < m_cr(s, 6, 1, 1, -2e-2, 0) < m_cr(s, 6, 1, 1, -2e-2, -.25)
    assert m_cr(s, 6, 2e5, 1e5) == pytest.approx(m_cr(s, 6, 2, 1) / 1e5, rel=1e-9)
    assert m_cr(s, 6, 0, 0) == math.inf


@pytest.mark.parametrize('args', [(0, 1, 1), (-1, 1, 1), (float('nan'), 1, 1), (4, float('inf'), 1), (4, 1, None), (4, True, 1)])
def test_invalid_critical_input_is_refused(args):
    L, a, b = args
    with pytest.raises(MemberInputError):
        m_cr(IPE300, L, a, b)
    with pytest.raises(MemberInputError):
        critical.n_cr_flexural(E, 0.0, 4)
    with pytest.raises(MemberInputError):
        critical.n_cr_flexural(210000, 1e-5, 4)     # MPa given as Pa
