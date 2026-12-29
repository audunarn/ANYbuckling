'''A continuous stiffener whose flange yields under pressure passes moment on along the span.'''
import math
import pickle
import random
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import solve_bvp

from anybuckling.semianalytical import solver as S
from test_verification_sa import s3, solve

SIDES = {'plate': 1.0, 'stiffener': -1.0}


def usage(panel, **config):
    result = solve(panel, **config)
    assert result.valid, result.invalid_reason
    return result.ultimate_usage_factor


def one_side(panel, side, **config):
    return solve(replace(panel, pressure_side=side), continuous_pressure_side='panel', **config)


# --- finite elements -----------------------------------------------------------------------------------------------
# Usage factor of nonlinear shell models (2 spans x 2 bays, 8 elements over the spacing), pressure on the plate side
# and on the stiffener side.  Rows of the PULS sample.  The load was still rising where the runs ended: these are upper limits of the usage factor.

FINITE_ELEMENTS = {
    '3080': (((4000, 600, 17, ('L-bulb', 320, 13, 59, 34.45)), dict(fy=460, sx=-100, sy=0, tau=0, p=0.49)), 0.235, 0.244),
    '896': (((5900, 780, 23, ('Angle', 425, 12.5, 120, 26)), dict(fy=355, sx=-50, sy=-10, tau=20, p=0.28)), 0.174, 0.176),
    '148': (((3500, 550, 10, ('Angle', 250, 10.5, 90, 15)), dict(fy=390, sx=-30, sy=-80, tau=-90, p=0.35)), 0.462, 0.462),
    '460': (((3600, 500, 11, ('L-bulb', 240, 14, 54, 25.31)), dict(fy=355, sx=-40, sy=-20, tau=-30, p=0.34)), 0.182, 0.183),
    '940': (((4000, 730, 39, ('L-bulb', 250, 10, 58, 29.18)), dict(fy=390, sx=-300, sy=-250, tau=-80, p=0.23)), 0.803, 0.806),
    '1065': (((3900, 420, 26, ('L-bulb', 120, 7, 24, 12.48)), dict(fy=355, sx=-290, sy=-10, tau=120, p=0.05)), 0.982, 0.981),
    '1568': (((3100, 820, 24, ('L-bulb', 300, 11, 54, 32.08)), dict(fy=355, sx=-100, sy=90, tau=-10, p=0.44)), 0.537, 0.499),
    '98': (((5600, 660, 44, ('Angle', 350, 11.5, 120, 18)), dict(fy=355, sx=-240, sy=30, tau=10, p=0.12)), 0.720, 0.720),
    '649': (((5900, 660, 15, ('L-bulb', 500, 12, 110, 45.04)), dict(fy=315, sx=-100, sy=90, tau=-40, p=0.27)), 0.795, 0.743),
}


@pytest.mark.parametrize('name', FINITE_ELEMENTS)
def test_tension_with_pressure_follows_the_finite_elements(name):
    '''The flange yields at the frame at a fraction of the load that the panel carries.'''
    panel, plate_side, stiffener_side = FINITE_ELEMENTS[name]
    value = usage(s3(*panel[0], **panel[1]))
    highest = max(plate_side, stiffener_side)
    # Rows 148 and 460: the pressure takes 68 and 49 % of the plate strip, and the membrane action that the plate has is not credited.
    assert 0.95 * highest <= value <= {'148': 1.7, '460': 1.4}.get(name, 1.35) * highest


# Pressure on the plate side, flange at the frames in compression.  2139 and 'flat 2' reached a load maximum.
COMPRESSION = {
    '37': ((6600, 620, 36, ('Angle', 475, 11.5, 120, 25)), dict(fy=265, sx=90, sy=40, tau=160, p=0.23), 1.100),
    '92': ((4100, 870, 22, ('L-bulb', 370, 16, 69.5, 40.38)), dict(fy=355, sx=70, sy=-100, tau=-20, p=0.35), 0.409),
    '431': ((4700, 690, 24, ('L-bulb', 250, 16, 100, 23.68)), dict(fy=460, sx=30, sy=-100, tau=100, p=0.29), 0.394),
    '496': ((6600, 940, 21, ('Angle', 150, 10, 90, 10)), dict(fy=390, sx=80, sy=-100, tau=-70, p=0.02), 1.212),
    '2139': ((5400, 650, 17, ('Angle', 460, 12, 120, 35)), dict(fy=315, sx=210, sy=50, tau=260, p=0.43), 1.891),
    'flat 2': ((3600, 500, 19, ('Flatbar', 308, 18, 0, 0)), dict(fy=235, sx=100, sy=40, tau=40, p=0.153), 0.537),
    'flat 13': ((2700, 550, 21, ('Flatbar', 176, 10, 0, 0)), dict(fy=315, sx=70, tau=40, p=0.089), 0.343),
}


@pytest.mark.parametrize('name', COMPRESSION)
def test_flange_in_compression_at_the_frame_is_not_loosened_beyond_the_finite_elements(name):
    args, stresses, reference = COMPRESSION[name]
    panel = s3(*args, **stresses)
    result = one_side(panel, 'plate')
    assert result.diagnostics['final_yield_utilization']['plastic_moments']['plate']['at_frames']
    assert 0.95 * reference <= result.ultimate_usage_factor <= 1.8 * reference


def test_no_step_where_the_flange_buckles_at_yield():
    '''The outstand holds its buckling stress.  A condition 'yields before it buckles' would be a step of 16 % here.'''
    def capacity(thickness):
        panel = s3(4700, 690, 24, ('T-bar', 300, 16, 200, thickness), fy=355, sx=30, p=0.06)
        result = one_side(panel, 'plate')
        assert result.diagnostics['final_yield_utilization']['plastic_moments']
        return S._flange_outstand_critical_stress(panel), result.ultimate_usage_factor

    (low, below), (high, above) = capacity(6.63), capacity(6.65)
    assert low < 355.0 < high
    assert below == pytest.approx(above, rel=0.01)


def test_slender_flange_in_compression_is_safe_against_the_finite_elements():
    '''Outstand buckling at 36 % of yield; shell model: load maximum at a usage factor of 0.264.'''
    panel = s3(3000, 600, 16, ('Angle', 250, 12, 150, 6), fy=355, sx=80, p=0.12)
    assert S._flange_outstand_critical_stress(panel) < 0.4 * 355
    result = one_side(panel, 'plate')
    assert result.diagnostics['final_yield_utilization']['plastic_moments']
    assert 0.95 * 0.264 <= result.ultimate_usage_factor < 3.0


def test_plate_that_does_not_carry_the_pressure_keeps_the_elastic_moments(monkeypatch):
    '''Row 3475: 1.14 of the plastic strip load, and the finite elements collapse at a usage factor of 1.73.'''
    panel = s3(4100, 680, 13, ('L-bulb', 450, 14, 98, 23.68), fy=235, sx=-20, sy=60, tau=70, p=0.39)
    value = usage(panel)
    assert value > 1.0
    monkeypatch.setattr(S, 'ELASTIC_MOMENTS_UP_TO', math.inf)
    assert value == usage(panel)


def test_plate_strip_under_pressure_and_membrane_stress():
    '''Rectangle at full yield: the outer part 1 - n carries the bending 1 - n^2, the middle n the stress across the strip.'''
    # so long a span that the ends, where a frame takes a part of the pressure, do not count
    panel = s3(3e7, 600, 12, ('Flatbar', 200, 14, 0, 0), fy=300, sy=120, p=0.0)
    whole = S.build_section_properties(panel)
    # no axial stress in the plate: nu sigma_y of the plate alone would be shared with the bar
    panel = replace(panel, axial_stress=-S._transverse_strain_shares(panel, whole)[1] * 120)
    for n in (0.2, 0.7, 0.95):
        stress = np.where(np.abs(np.linspace(-1, 1, 20001)) <= n, 1.0, np.sign(np.linspace(-1, 1, 20001)))
        moment = 300 * 12 ** 2 / 4 * np.mean(stress * np.linspace(-1, 1, 20001)) * 2
        loaded = replace(panel, pressure=16 * moment / 600 ** 2)      # clamped strip with three hinges
        assert S._plate_ratio_under_pressure(loaded, n * 300 / 120) == pytest.approx(1.0, rel=1e-3)
    assert S._plate_ratio_under_pressure(replace(panel, pressure=16 * 300 * 36.01 / 600 ** 2), 0.1) == math.inf


def test_pressure_alone_is_still_judged_with_the_elastic_moments():
    '''The flange yields at the frame, twisted, from the pressure alone: refused as before.'''
    panel = s3(5600, 560, 15, ('L-bulb', 220, 11, 45, 23), fy=315, sx=-60, sy=-20, tau=20, p=0.11)
    result = solve(panel)
    assert not result.valid and result.invalid_reason == 'pressure'
    assert result.diagnostics['yield_utilization']['plastic_moments'] == {}


# --- equilibrium ---------------------------------------------------------------------------------------------------

def yielding_panels(count, side, seed=5):
    '''Random panels in which moment has moved at the capacity.'''
    draw = random.Random(seed)
    found = []
    while len(found) < count:
        stiffener = draw.choice([('T-bar', 350, 12, 120, 16), ('Angle', 300, 11, 90, 15), ('L-bulb', 280, 11, 45, 26), ('Flatbar', 180, 14, 0, 0)])
        panel = s3(draw.uniform(2500, 5000), draw.uniform(550, 850), draw.uniform(12, 26), stiffener, sx=draw.choice([-160, -90, -40, 40]),
                   sy=draw.choice([0, 0, -40, 30]), tau=draw.choice([0, 40]))
        limit = S.s3_pressure_capacity_limits(panel, S.build_section_properties(panel))['minimum']
        panel = replace(panel, pressure=draw.uniform(0.5, 0.95) * limit, pressure_side=side)
        result = solve(panel, continuous_pressure_side='panel')
        if result.valid and result.diagnostics['final_yield_utilization']['plastic_moments']:
            found.append((panel, result))
    return found


def moments_of_the_span(panel, load, plastic, side):
    '''Moments from the deflection, EI d4w +  N d2w = q with w = 0 at the frames, half a span.

    Nothing is taken from the solver but the moment at the frame.
    '''
    section = S.build_section_properties(panel)
    bending = panel.elastic_modulus * section.inertia_x
    force = load * panel.axial_stress * section.area
    pressure = SIDES[side] * panel.pressure * panel.stiffener_spacing     # towards the flange
    half = 0.5 * panel.length
    end = float(S._stiffener_moment_field(panel, section, load, SIDES[side], np.zeros(1), plastic)[0][0])
    size = panel.pressure * panel.stiffener_spacing * panel.length ** 2
    # w towards the flange stretches it at midspan and M positive compresses it: w'' = M / EI.
    # y = w / L, w', M / size, V L / size with the transverse force V = M' + N w', V' = pressure.
    def slopes(x, y):
        slope = y[1]
        shear = y[3] * size / panel.length
        return np.array([slope / panel.length, y[2] * size / bending, (shear - force * slope) / size, np.full_like(x, pressure * panel.length / size)])

    def ends(left, right):
        conditions = [left[0], left[2] - end / size, right[3]]
        # Hinges at the frames: smooth at midspan.  Hinge at midspan: no rotation at the frames.
        conditions.append(right[1] if plastic.at_frames else left[1])
        return np.array(conditions)

    grid = np.linspace(0.0, half, 201)
    solution = solve_bvp(slopes, ends, grid, np.zeros((4, len(grid))), tol=1e-9, max_nodes=100000)
    assert solution.success
    return lambda x: solution.sol(np.minimum(x, 1.0 - x) * panel.length)[2] * size


@pytest.mark.parametrize('side', SIDES)
def test_moved_moments_are_in_equilibrium_and_nothing_is_above_yield(side):
    '''Lower bound theorem: moments of the deflected span carry pressure and axial force, stresses within the limits.'''
    for panel, result in yielding_panels(12, side):
        load = 1.0 / result.ultimate_usage_factor
        state = result.diagnostics['final_yield_utilization']
        plastic = S._PlasticMoment(**state['plastic_moments'][side])
        # On the plate side the flange yields at midspan in tension, or at the frame in compression, which is then relieved.
        assert (plastic.end > 0.0 and plastic.at_frames == (side == 'stiffener')) or (side == 'plate' and plastic.end < 0.0 and plastic.at_frames)
        x = np.linspace(0.0, 1.0, 41)
        section = S.build_section_properties(panel)
        moments = S._stiffener_moment_field(panel, section, load, SIDES[side], x, plastic)[0]
        size = panel.pressure * panel.stiffener_spacing * panel.length ** 2 / 8.0
        assert moments == pytest.approx(moments_of_the_span(panel, load, plastic, side)(x), abs=1e-4 * size)
        # stresses by hand; the bow and the twist only add to them
        force = state['effective_axial_stress']['force_stress']
        axial = force - 0.3 * load * panel.transverse_stress_1 * section.plate_area / section.area
        flange = axial + moments / section.top_section_modulus
        assert np.max(np.abs(flange)) <= panel.yield_stress_stiffener * (1 + 1e-6)
        plate = force + 0.3 * load * panel.transverse_stress_1 * section.stiffener_area / section.area - moments / section.attached_plate_section_modulus
        assert np.max(np.abs(plate)) <= panel.yield_stress_plate * (1 + 1e-6)


def test_without_axial_force_the_static_moment_is_complete():
    '''p s L^2 / 8 between frame and midspan, whatever the end moment.'''
    panel = replace(s3(3200, 700, 16, ('T-bar', 350, 12, 120, 16)), pressure=0.2)
    section = S.build_section_properties(panel)
    whole = 0.2 * 700 * 3200 ** 2 / 8
    for sign in (1.0, -1.0):
        for plastic in (None, S._PlasticMoment(0.3 * whole, True), S._PlasticMoment(0.2 * whole, False)):
            frame, midspan = S._stiffener_moment_field(panel, section, 1.0, sign, np.array([0.0, 0.5]), plastic)[0]
            assert sign * (frame - midspan) == pytest.approx(whole, rel=1e-12)


def test_slope_and_curvature_of_the_added_moments():
    '''Finite differences of the moment, and the force at the kink closes the balance of the slopes.'''
    x, step = np.linspace(0.02, 0.48, 24), 1e-6
    for stress in (-200.0, -20.0, 0.0, 30.0, 90.0):
        panel = s3(4500, 700, 16, ('T-bar', 300, 12, 100, 16), sx=stress, end='Cont')
        section = S.build_section_properties(panel)
        parameter = S._moment_growth_parameter(panel, section, 1.0)
        for at_frames in (True, False):
            plastic = S._PlasticMoment(1.0e8, at_frames)
            moment, slope, curvature = (
                a - b for a, b in zip(S._stiffener_moment_field(panel, section, 1.0, 1.0, x, plastic), S._stiffener_moment_field(panel, section, 1.0, 1.0, x)))
            up, down = (plastic.end * plastic.shape(parameter, x + d)[0] for d in (step, -step))
            assert slope == pytest.approx((up - down) / (2 * step * panel.length), abs=1e-3)
            force = panel.axial_stress * section.area
            assert curvature == pytest.approx(-force / (panel.elastic_modulus * section.inertia_x) * moment, abs=1e-9 * 1e8)
            assert plastic.kink(parameter) == pytest.approx(0.0 if at_frames else -2 * plastic.shape(parameter, np.array([0.5]))[1][0])


def test_least_of_the_largest_line():
    draw = np.random.default_rng(3)
    for _ in range(300):
        values, slopes = draw.uniform(0, 1, 12), draw.uniform(-1, 1, 12)
        slopes[np.argmax(values)] = -draw.uniform(0.05, 1)
        floor = draw.choice([0.0, 0.7])
        found = S._least_largest(values, slopes, floor)
        trials = np.linspace(0, 60, 600001)
        largest = np.max(values[:, None] + slopes[:, None] * trials, axis=0)
        least = max(float(np.min(largest)), floor)
        assert found >= 0.0
        assert float(np.max(values + slopes * found)) == pytest.approx(least, abs=2e-4) or np.max(values) <= floor


# --- no steps, never stricter --------------------------------------------------------------------------------------

@pytest.mark.parametrize('side', ['plate', 'stiffener', 'both'])
@pytest.mark.parametrize('name', ['pressure', 'axial_stress', 'length'])
def test_no_step_where_moments_start_to_move(side, name):
    # Axial stress from tension to compression: the flange at the frame yields in either.
    base = s3(4000, 700, 17, ('T-bar', 330, 12, 110, 16), sx=-110, sy=10, tau=20, p=0.18, fy=355)
    middle = {'pressure': 0.18, 'axial_stress': 0.0, 'length': 4000.0}[name]
    width = {'pressure': 0.10, 'axial_stress': 150.0, 'length': 1200.0}[name]
    config = {} if side == 'both' else {'continuous_pressure_side': 'panel'}
    base = base if side == 'both' else replace(base, pressure_side=side)

    def capacity(value):
        result = solve(replace(base, **{name: value}), **config)
        assert result.valid
        return 1.0 / result.ultimate_usage_factor, bool(result.diagnostics['final_yield_utilization']['plastic_moments'])

    values = np.linspace(middle - width, middle + width, 41)
    found = [capacity(value) for value in values]
    assert any(moved for _, moved in found)
    for low, high, left, right in zip(values, values[1:], found, found[1:]):
        # A change that does not shrink with the interval is a step.
        for _ in range(12):
            if abs(math.log(right[0] / left[0])) < 0.01:
                break
            centre = 0.5 * (low + high)
            between = capacity(centre)
            if abs(math.log(between[0] / left[0])) > abs(math.log(right[0] / between[0])):
                high, right = centre, between
            else:
                low, left = centre, between
        assert abs(math.log(right[0] / left[0])) < 0.01, (name, low, high, left, right)


def test_never_stricter_than_the_elastic_moments(monkeypatch):
    draw, moved = random.Random(11), 0
    for _ in range(40):
        stiffener = draw.choice([('T-bar', 350, 12, 120, 16), ('Angle', 300, 11, 90, 15), ('L-bulb', 280, 11, 45, 26), ('Flatbar', 180, 14, 0, 0)])
        panel = s3(draw.uniform(2500, 5000), draw.uniform(550, 850), draw.uniform(12, 26), stiffener, sx=draw.uniform(-200, 120),
                   sy=draw.choice([0, -40, 30]), tau=draw.choice([0, 40]), p=draw.uniform(0.02, 0.2))
        new = solve(panel)
        with monkeypatch.context() as patch:
            patch.setattr(S, 'ELASTIC_MOMENTS_UP_TO', math.inf)
            old = solve(panel)
        if old.valid:
            assert new.ultimate_usage_factor <= old.ultimate_usage_factor * (1 + 1e-7)
            # the plate does not carry more than its yield stress
            mises = math.sqrt(panel.axial_stress ** 2 - panel.axial_stress * panel.transverse_stress_1 + panel.transverse_stress_1 ** 2 + 3 * panel.shear_stress ** 2)
            assert new.ultimate_usage_factor >= 0.95 * mises / panel.yield_stress_plate
            moved += new.ultimate_usage_factor < 0.99 * old.ultimate_usage_factor
    assert moved >= 5


def test_the_share_of_the_elastic_moments_does_not_change_the_capacity(monkeypatch):
    panel = s3(4000, 600, 17, ('L-bulb', 320, 13, 59, 34.4), sx=-100, p=0.49, fy=460)
    reference = usage(panel)
    for share in (0.5, 0.99):
        monkeypatch.setattr(S, 'ELASTIC_MOMENTS_UP_TO', share)
        assert usage(panel) == pytest.approx(reference, rel=1e-8)


# --- what does not move --------------------------------------------------------------------------------------------

def test_no_pressure_and_sniped_stiffeners_keep_the_elastic_moments():
    for panel in (s3(4000, 700, 15, ('T-bar', 300, 12, 100, 15), sx=-150, sy=20), s3(3000, 700, 15, ('T-bar', 300, 12, 100, 15), sx=-100, p=0.03, end='Sniped')):
        assert solve(panel).diagnostics['final_yield_utilization']['plastic_moments'] == {}


def test_result_can_be_sent_to_another_process():
    '''Results are pickled by applications that solve in a worker process.'''
    args, _, _ = FINITE_ELEMENTS['3080']
    result = solve(s3(*args[0], **args[1]))
    copy = pickle.loads(pickle.dumps(result))
    assert copy.ultimate_usage_factor == result.ultimate_usage_factor
    assert copy.diagnostics['final_yield_utilization']['plastic_moments'] == result.diagnostics['final_yield_utilization']['plastic_moments']
