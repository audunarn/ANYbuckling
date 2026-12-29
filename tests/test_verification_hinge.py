'''A continuous stiffener whose flange yields in tension passes moment on along the span.'''
import math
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
    assert 0.95 * highest <= value <= 1.35 * highest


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
        assert plastic.end > 0.0 and plastic.at_frames == (side == 'stiffener')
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
