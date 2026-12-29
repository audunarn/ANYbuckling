'''
Tripping under stresses that vary along the span and over the height (S3), second round of 2026-12-28.

The lateral pressure bends the stiffener: near a frame or at midspan its free edge is compressed far more than the mean.  A transverse
stress that varies along the span varies the stress of the stiffener as well.  The mode gathers where the compression is.

Expected values: a finite strip solution with coupled half-waves (strip_reference.CoupledStrips), upper bounds from trial shapes, closed
forms and limits; never the output of the solver.  MPa, mm, compression positive.
'''
import math
import random
from dataclasses import replace

import numpy as np
import pytest

from anybuckling.semianalytical import solver as S
from strip_reference import CoupledStrips
from test_verification_sa import E, NU, optimiser_panel, s3, section, solve


def factor(panel, **config):
    found = S._stiffener_torsional_buckling(panel, S.S3SolverConfig(**config))
    return math.inf if found is None else found['factor']


# --- 1, 2: elastic factor ------------------------------------------------------------------------------------------

def test_pressure_moment_makes_the_flat_bar_trip():
    '''Upper bound from a trial shape with a rigid plate: 94.35 MPa.  The panel passed with 0.825.'''
    panel = s3(3000, 600, 18, ('Flatbar', 300, 8, 0, 0), sx=120, p=0.108)
    assert factor(panel) < 94.35 / 120
    result = solve(panel)
    assert result.ultimate_usage_factor > 120 / 94.35


def test_uneven_transverse_stress_makes_the_flat_bar_trip():
    '''Upper bound from a trial shape with six half-waves and a rigid plate: 0.96551.  The panel passed with 0.981.'''
    panel = s3(2400, 600, 24, ('Flatbar', 280, 8, 0, 0), sx=180, sy=-170, sy2=140)
    assert factor(panel) < 0.96551
    assert solve(panel).ultimate_usage_factor > 1 / 0.96551


# length, spacing, plate, stiffener, sigma_x, sigma_y at the ends, pressure (negative: stiffener side), half-waves
VARYING = [
    (3000, 600, 18, ('Flatbar', 300, 8, 0, 0), 120, 0, 0, 0.108, 14),
    (3000, 600, 18, ('Flatbar', 300, 8, 0, 0), 120, 0, 0, -0.108, 14),
    (2400, 600, 24, ('Flatbar', 280, 8, 0, 0), 180, -170, 140, 0, 12),
    (4800, 750, 24, ('T-bar', 470, 10, 180, 17), 60, -60, -60, 0.106, 10),
    (5000, 720, 22, ('T-bar', 590, 11.5, 125, 14), 100, -60, -60, 0.10, 10),
    (3000, 830, 26, ('L-bulb', 370, 9, 40, 20), 150, 0, 0, 0.25, 10),
    (4200, 700, 26, ('Angle', 450, 11, 90, 14), 100, 0, 0, 0.12, 10),
    (4200, 700, 26, ('Angle', 450, 11, 90, 14), 100, 0, 0, -0.12, 10),
    (4000, 560, 26, ('L-bulb', 460, 11.5, 58, 23), 150, -120, 100, 0, 11),
    (4500, 785, 25, ('Flatbar', 340, 12.7, 0, 0), 60, -110, -20, 0.03, 12),
]


@pytest.mark.parametrize('length, spacing, plate, stiffener, sx, sy, sy2, p, waves', VARYING)
def test_tripping_with_varying_stress_against_coupled_strips(length, spacing, plate, stiffener, sx, sy, sy2, p, waves):
    panel = s3(length, spacing, plate, stiffener, sx=sx, sy=sy, sy2=sy2, p=abs(p))
    panel = replace(panel, pressure_side='plate' if p >= 0 else 'stiffener')
    # one side only: the other one has its own row
    got = factor(panel, continuous_pressure_side='panel')
    expected = CoupledStrips(length, spacing, plate, stiffener, range(1, waves + 1)).factor(2.5 * got, sx, sy, sy2, p * spacing)
    assert 0.90 * expected <= got <= 1.05 * expected


def test_coupled_strips_without_varying_stress_are_the_strips():
    from strip_reference import tripping_factor
    panel = 3000, 760, 26, ('T-bar', 355, 12, 120, 15)
    assert CoupledStrips(*panel, range(1, 5)).factor(12, 130, steps=20) == pytest.approx(tripping_factor(*panel, 130, 130, waves=range(1, 5))[0], rel=1e-4)


def test_moments_of_the_beam_and_their_derivatives():
    '''The derivatives belong to the moment; hand values for a clamped and a hinged span.'''
    x = np.linspace(0.05, 0.95, 7)
    h = 1e-3
    for end in ('Cont', 'Sniped'):
        for sx in (150, 0, -150):
            panel = s3(3500, 700, 16, ('T-bar', 300, 11, 100, 14), sx=sx, sy=60, sy2=-90, p=0.1, end=end)
            sec = S.build_section_properties(panel)
            at = lambda where: S._stiffener_moment_field(panel, sec, 1.1, 1.0, where)
            moment, slope, curvature = at(x)
            assert slope * 3500 == pytest.approx((at(x + h)[0] - at(x - h)[0]) / 2 / h, rel=1e-4, abs=1e-5 * np.abs(slope).max() * 3500)
            assert curvature * 3500 ** 2 == pytest.approx((at(x + h)[0] - 2 * moment + at(x - h)[0]) / h ** 2, rel=1e-3)
            if end == 'Cont' and sx == 0:
                ends, middle = at(np.array([0.0, 0.5]))[0]
                assert (ends, middle) == pytest.approx((0.1 * 700 * 3500 ** 2 / 12, -0.1 * 700 * 3500 ** 2 / 24))
            if end == 'Sniped' and sx == 0:
                # the plate wants to be longer by nu sigma_y / E; the hinged ends release the moment of that
                released = [1.1 * NU * sy * 700 * 16 * sec.centroid_from_plate_midplane for sy in (60, -90)]
                assert at(np.array([0.0, 1.0]))[0] == pytest.approx(released)
                assert at(np.array([0.5]))[0][0] == pytest.approx(sum(released) / 2 - 0.1 * 700 * 3500 ** 2 / 8)


def random_varying(r, **extra):
    kind = r.choice(['Flatbar', 'T-bar', 'Angle', 'L-bulb'])
    height, web = r.uniform(150, 550), r.uniform(8, 14)
    stiffener = (kind, min(height, 25 * web), web, 0, 0) if kind == 'Flatbar' else (kind, height, web, r.uniform(80, 180), r.uniform(12, 25))
    sy = r.uniform(-100, 40)
    return s3(r.uniform(2000, 5000), r.uniform(500, 850), r.uniform(12, 30), stiffener, sx=r.uniform(40, 200), sy=sy,
              sy2=r.choice([sy, r.uniform(-100, 40)]), tau=r.choice([0, r.uniform(0, 50)]), p=r.uniform(0.01, 0.15), **extra)


def sniped_limit(panel):
    '''Load factor up to which the two properties below hold for a sniped stiffener.

    At the Euler load the moment of any pressure is infinite.  Beyond buckling of the plate, which carries 1 + A e^2 / I times the mean
    stress, its restraint is zero, not negative, and may come back where the stress is smaller.
    '''
    whole = section(panel)
    euler = math.pi ** 2 * E * whole.inertia / (whole.area * panel.length ** 2 * panel.axial_stress)
    plate = solve(panel).diagnostics['buckling']['elastic_global_coupling']['local_reference_factor']
    return min(0.99 * euler, plate / (1 + whole.area * whole.z ** 2 / whole.inertia))


def test_varying_stress_only_lowers_the_factor_and_vanishes_smoothly():
    '''The mean stress with one half-wave number is one possible mode.  With a vanishing pressure or difference of the ends its factor and
    the usage factor come back.'''
    r = random.Random(4)
    lowered = 0
    for number in range(40):
        panel = random_varying(r, end='Cont' if number % 4 else 'Sniped')
        even = replace(panel, transverse_stress_1=panel.mean_transverse_stress, transverse_stress_2=panel.mean_transverse_stress, pressure=0.0)
        limit = math.inf if number % 4 else sniped_limit(even)
        assert min(factor(panel), limit) <= factor(even) * (1 + 1e-9)
        lowered += factor(panel) < 0.98 * factor(even)
        almost = replace(even, transverse_stress_1=even.transverse_stress_1 + 1e-7, pressure=1e-9)
        assert min(factor(almost), limit) == pytest.approx(min(factor(even), limit), rel=1e-6)
        if number < 8:
            assert solve(almost).ultimate_usage_factor == pytest.approx(solve(even).ultimate_usage_factor, rel=1e-4)
        turned = replace(panel, transverse_stress_1=panel.transverse_stress_2, transverse_stress_2=panel.transverse_stress_1)
        assert factor(turned) == pytest.approx(factor(panel), rel=1e-6)
    assert lowered > 10


def test_varying_stress_lowers_the_factor_of_slender_sniped_webs():
    '''Same properties where the stiffener trips before the panel buckles: above, the sniped factors are all beyond that limit.'''
    r, compared = random.Random(3), 0
    for _ in range(60):
        web, mean, difference = r.uniform(8, 10), r.uniform(-60, 0), r.uniform(5, 40)
        panel = s3(r.uniform(1500, 2500), r.uniform(400, 550), r.uniform(20, 32), ('Flatbar', r.uniform(36, 42) * web, web, 0, 0),
                   sx=r.uniform(40, 150), sy=mean - difference, sy2=mean + difference, tau=r.choice([0, 30]), p=r.uniform(0.02, 0.25), end='Sniped')
        even = replace(panel, transverse_stress_1=mean, transverse_stress_2=mean, pressure=0.0)
        if factor(even) == math.inf or factor(even) >= sniped_limit(even):
            continue
        compared += 1
        assert 0.5 * factor(even) < factor(panel) < factor(even)
        almost = replace(even, transverse_stress_1=mean + 1e-7, pressure=1e-9)
        assert factor(almost) == pytest.approx(factor(even), rel=1e-6)
        turned = replace(panel, transverse_stress_1=panel.transverse_stress_2, transverse_stress_2=panel.transverse_stress_1)
        assert factor(turned) == pytest.approx(factor(panel), rel=1e-6)
    assert compared >= 4


def test_more_pressure_never_raises_the_factor():
    for stiffener in (('Flatbar', 280, 9, 0, 0), ('T-bar', 500, 10, 150, 14), ('Angle', 400, 10, 100, 14)):
        panel = s3(3200, 700, 20, stiffener, sx=100)
        values = [factor(replace(panel, pressure=p)) for p in (0, 0.02, 0.05, 0.1, 0.2, 0.4)]
        assert all(b <= a * (1 + 1e-9) for a, b in zip(values, values[1:]))
        assert values[-1] < 0.95 * values[0]


def test_stiffener_that_trips_under_the_pressure_alone_is_refused():
    '''Flat bar with a clamped root: 1.28 pi^2 E / (12 (1 - nu^2)) (t / h)^2 = 134 MPa; the pressure moment at the frame alone gives 290 MPa.
    In-plane loads cannot be scaled up from a stiffener that has failed already.'''
    panel = s3(3000, 600, 30, ('Flatbar', 310, 7.5, 0, 0), sx=1, p=0.0)
    sec = section(panel)
    pressure = 290 * sec.inertia / sec.top * 12 / 600 / 3000 ** 2
    panel = replace(panel, pressure=pressure)
    assert factor(panel) < 1e-6
    result = solve(panel)
    assert not result.valid and result.invalid_reason == 'pressure'


def test_design_usage_divides_the_stiffness_for_tripping():
    '''Accepted at 1 / gamma_M: the stiffener must not trip under gamma_M times all loads, pressure included.'''
    config = S.S3SolverConfig()
    for stiffener, p in ((('Flatbar', 300, 8, 0, 0), 0.05), (('Angle', 550, 8, 120, 14), 0.15)):
        panel = s3(3000, 600, 18, stiffener, fy=2000, sx=100, p=p)
        gamma = 1.15
        usage = S._usage_factors(solve(panel))
        design = S._design_yield_usage([('A', panel)], config, 1 / gamma, usage)
        needed = 1 / factor(replace(panel, pressure=gamma * p))
        assert needed > 1.0005 / factor(panel)
        assert min(design) >= needed * (1 - 1e-9)


# --- 3: stress of the initial twist --------------------------------------------------------------------------------

def test_usage_factor_does_not_jump_with_the_number_of_half_waves():
    '''One and six half-waves have the same critical stress at a flange width of 147.885 mm.  UF jumped from 0.930 to 1.065.'''
    usage = [solve(s3(3500, 700, 14, ('T-bar', 500, 9, width, 10), sx=230)).ultimate_usage_factor
             for width in (147.88, 147.884, 147.886, 147.89)]
    assert max(usage) / min(usage) < 1.0001


def test_envelope_of_the_wave_stresses():
    '''The rule of DNV-CG-0128 for every half-wave number, the largest at every section; the flange has the part of the initial movement
    that its shape over the height gives it.'''
    panel = s3(4500, 810, 45, ('T-bar', 330, 12, 100, 15), sx=220)
    torsion = S._stiffener_torsional_deformation_stress(panel, S.build_section_properties(panel), 220.0, S.S3SolverConfig())
    _, critical, share = S._tripping_stresses(panel, 220.0)
    waves = np.arange(1, len(critical) + 1)
    assert np.all((share > 0) & (share <= 1)) and share[int(np.argmin(critical))] == 1 and share[-1] < 0.5
    zf, k = 337.5, waves * math.pi / 4500
    expected = share * E * 50 * zf * 1e-4 * 4500 / waves / 330 * k ** 2 * 220 / (critical - 220)
    assert torsion['wave_stresses'] == pytest.approx(expected, rel=1e-9)
    x = np.linspace(0, 1, 101)
    crests = np.where(np.outer(waves, np.minimum(x, 1 - x)) < 0.5, np.sin(np.outer(waves, np.minimum(x, 1 - x)) * math.pi), 1)
    assert S._tripping_stress_envelope(torsion, x) == pytest.approx((expected[:, None] * crests).max(axis=0), rel=1e-9)
    assert torsion['stress'] == pytest.approx(expected.max())


@pytest.mark.parametrize('stiffener', [('T-bar', 330, 12, 100, 15), ('Angle', 300, 11, 90, 14), ('Flatbar', 220, 14, 0, 0)])
def test_warping_stress_of_the_coupled_half_waves(stiffener):
    '''Uniform stress: the hand formula of every half-wave number, a_0 / (critical / stress - 1) in curvature, with the critical stress of
    the plate at this load.  Varying stress: it grows without limit towards the coupled critical load, like 1 / (1 - l / l_cr).'''
    panel = s3(3000, 700, 30, stiffener, sx=100)
    model = S._CoupledTripping(panel)
    x = S._CONTINUOUS_STATIONS
    waves = np.arange(1, len(model.k) + 1)
    twist = E * 50 * 1e-4 * 3000 * np.ones(len(waves)) / waves
    _, critical, share = S._tripping_stresses(panel, 100.0)
    crest = share * twist * (waves * math.pi / 3000) ** 2 / (critical / 100 - 1)
    distance = np.minimum(x, 1 - x)
    shapes = np.where(np.outer(waves, distance) < 0.5, np.sin(np.outer(waves, distance) * math.pi), 1)
    assert model.warping_stress(1.0, 0.0, (0.0,), 1.0, twist)[0.0] == pytest.approx((crest[:, None] * shapes).max(axis=0), rel=0.05)

    panel = replace(panel, pressure=0.05, transverse_stress_2=-60.0)
    model = S._CoupledTripping(panel)
    limit = min(model.factor(50.0, (sign,), 1.0)[0] for sign in (1.0, 0.0))
    near = [model.warping_stress(limit * (1 - gap), 0.0, (1.0, 0.0), 1.0, twist)[1.0].max() * gap for gap in (1e-2, 1e-3)]
    assert near[0] == pytest.approx(near[1], rel=0.04) and near[0] > 0
    assert model.warping_stress(limit * 1.001, 0.0, (1.0, 0.0), 1.0, twist) is None


@pytest.mark.parametrize('seed', range(6))
def test_usage_factor_is_continuous(seed):
    '''One dimension or load changed by 3 % in 40 steps: no step more than 1 % away from the mean of its neighbours.'''
    r = random.Random(seed)
    panel = random_varying(r)
    while not solve(panel).valid:
        panel = random_varying(r)
    name = r.choice(['stiffener_height', 'web_thickness', 'plate_thickness', 'length', 'stiffener_spacing', 'axial_stress', 'pressure'])
    usage = np.array([solve(replace(panel, **{name: getattr(panel, name) * (1 + 0.03 * i / 40)})).ultimate_usage_factor for i in range(41)])
    assert np.max(np.abs(usage[1:-1] / (usage[:-2] + usage[2:]) * 2 - 1)) < 0.003


def test_twist_of_a_pressure_direction_acts_with_its_own_moment():
    '''Pressure on the plate side makes the flange twist more than on the stiffener side, where it is in tension at the frames.  The
    stress of the one may not be added to the moment of the other: the usage by hand of either direction, continuous_usage, is 1.'''
    from test_verification_stf import continuous_usage
    panel = s3(4000, 570, 10, ('T-bar', 500, 12, 120, 25), sx=30, sy=20, tau=-20, p=0.4)
    result = S.solve_s3_panel(panel)
    twist = result.diagnostics['final_yield_utilization']['torsional_deformation']['varying_stress']
    assert set(twist) == {1.0, -1.0}
    assert max(twist[1.0]) > 1.5 * max(twist[-1.0])
    assert continuous_usage(panel, result)[0] == pytest.approx(1, abs=0.004)


@pytest.mark.parametrize('alike', [False, True])
@pytest.mark.parametrize('waves', [1, 2, 4, 6, 9])
@pytest.mark.parametrize('axial', [0.0, 0.3])
def test_restraint_of_a_wide_plate_is_gone_when_the_first_half_waves_across_buckle(waves, alike, axial):
    '''Hinged strip, s = 4200, L = 1700: it buckles with n half-waves across at N_y (n pi / s)^2 + N_x k^2 = D (k^2 + (n pi / s)^2)^2.  For
    short half-waves along the span n is above 1.  Beyond the first of them the formula has poles, but the buckled plate holds nothing.'''
    d, s, k = 2.5e7, 4200.0, waves * math.pi / 1700
    q = (np.arange(1, 60) * math.pi / s) ** 2
    along = axial * 4 * d * (math.pi / s) ** 2
    critical = ((d * (k ** 2 + q) ** 2 - along * k ** 2) / q)[[n for n in range(59) if n == 0 or n % 2 == alike]].min()
    shares = np.linspace(0, 3, 301)
    held = np.array([S._plate_rotational_restraint(d, s, np.array([k]), along, share * critical, alike)[0] for share in shares])
    assert (held[shares > 1.001] == 0).all()
    assert (np.diff(held) <= 1e-9 * held[0]).all()
    # Before that: the edge moments M turn the edges by the sum of 4 M / s q_n / (D (k^2 + q_n)^2 - N_x k^2 - N_y q_n); plates on both sides.
    numbers = np.arange(2 if alike else 1, 400000, 2)
    q = (numbers * math.pi / s) ** 2
    rest = s ** 2 / math.pi ** 2 / 2 / (numbers[-1] + 1)
    for share in (0.0, 0.2, 0.5, 0.8, 0.95, 0.999):
        turned = 4 / s * (np.sum(q / (d * (k ** 2 + q) ** 2 - along * k ** 2 - share * critical * q)) + rest / d)
        got = S._plate_rotational_restraint(d, s, np.array([k]), along, share * critical, alike)[0]
        assert got == pytest.approx(2 / turned, rel=1e-4)


def wide_panel(rng):
    length = rng.uniform(1500, 5000)
    stiffener = rng.choice([('T-bar', rng.uniform(200, 500), 11, 120, 18), ('Angle', rng.uniform(150, 350), 11, 90, 15), ('Flatbar', rng.uniform(120, 200), 11, 0, 0)])
    return s3(length, rng.uniform(0.6, 2.5) * length, rng.uniform(10, 35), stiffener, sx=rng.uniform(-50, 200), sy=rng.uniform(-50, 100),
              sy2=rng.uniform(-50, 100), tau=rng.uniform(-150, 150), p=rng.choice([0, rng.uniform(0, 0.15)]))


@pytest.mark.parametrize('seed', range(20))
def test_factor_is_where_the_lowest_energy_first_becomes_zero(seed):
    '''Wide panels, scanned from zero load.  The search returned its lower bound, sometimes zero, when a step met the root.'''
    panel = wide_panel(random.Random(seed))
    model = S._CoupledTripping(panel)
    signs = S._tripping_pressure_signs(panel, S.S3SolverConfig())
    found = model.factor(20.0, signs, 1.0)
    energy = lambda load: min(model.lowest(load, sign, 1.0)[0] for sign in signs)
    if found is None:
        assert energy(20.0) > 0
    elif found[0] == 0:
        assert energy(0.0) <= 0
    else:
        assert abs(energy(found[0])) < 1e-6
        assert min(energy(share * found[0]) for share in np.linspace(0, 0.999, 60)) > 0


def test_uneven_transverse_stress_alone_does_not_trip_at_zero_load():
    '''PULS row 3024: refused, because the factor was found as zero.'''
    panel = s3(6700, 970, 14, ('Angle', 300, 11.5, 100, 16), sx=-20, sy=290, sy2=260, tau=270, end='Sniped')
    assert S.solve_s3_panel(panel).valid
