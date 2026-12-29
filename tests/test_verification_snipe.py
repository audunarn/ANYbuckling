'''
Plate of panels with sniped stiffeners (verification of 2026-12-28).

The axial force enters at the plate and its moment stays over the whole span,
so the plate carries more than the mean stress and buckles earlier.  Expected
values come from finite element models, equilibrium, energy or invariance --
never from the output of the solver under test.  MPa, mm, compression positive.
'''
import math
import random
from dataclasses import replace

import numpy as np
import pytest

from anybuckling.semianalytical import solver as S
from test_verification_sa import E, NU, s3, scale_loads, scale_size, section, solve, u3

# Rows of the PULS sample.
BULB_3037 = (3000, 780, 10, ('L-bulb', 400, 16, 74, 43.9366523922706), 355)
TEE_3503 = (2400, 870, 12, ('T-bar', 665, 12, 160, 40), 315)
BULB_1790 = (5400, 950, 19, ('L-bulb', 430, 15, 77.5, 47.4948885874836), 420)
TEE_559 = (4200, 680, 38, ('T-bar', 490, 12, 125, 40), 355)
TEE_673 = (4100, 520, 17, ('T-bar', 600, 12, 150, 25), 355)
ANGLE_3039 = (4200, 590, 18, ('Angle', 535, 12, 150, 35), 420)
TEE_5555 = (3400, 510, 21, ('T-bar', 650, 12, 200, 25), 390)


def sniped(shape, **loads):
    length, spacing, plate, stiffener, fy = shape
    return s3(length, spacing, plate, stiffener, fy=fy, end='Sniped', **loads)


def usage(panel, **config):
    result = solve(panel, **config)
    assert result.valid, result.invalid_reason
    return result.ultimate_usage_factor


def plate_model(panel, column_force=math.inf, **config):
    config = S.S3SolverConfig(**config)
    whole = S.build_section_properties(panel)
    modes = S.build_ritz_modes(panel, whole, config, plate_imperfection=())
    return S._SnipedPlate(panel, whole, modes, column_force, config), S._build_ritz_runtime(panel, modes, config)


# --- finite elements ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize('shape,loads,expected', [
    (BULB_3037, dict(sx=100, sy=10, tau=10), 0.813),
    (TEE_3503, dict(sx=90, sy=10, tau=10), 0.893),
    (BULB_1790, dict(sx=280, sy=-20, tau=-20), 1.267),
])
def test_slender_plate_is_not_below_the_finite_element_maximum_load(shape, loads, expected):
    '''Usage factor at the maximum load; nonlinear shell models, two spans and two bays, imperfections of the rules.'''
    panel = sniped(shape, **loads)
    for convention in ('puls', 'mechanical'):
        value = usage(panel, sniped_stress_convention=convention)
        # and not above them by more than README.md states for sniped stiffeners
        assert 0.95 * expected <= value <= {'puls': 1.75, 'mechanical': 1.42}[convention] * expected
    assert solve(panel).diagnostics['collapse_state'] == 'sniped-plate'


@pytest.mark.parametrize('shape,stiffener_yield,loads,expected,lowest', [
    # yield of the stiffener under the load that the plate sheds
    ((2000, 800, 12, ('T-bar', 400, 14, 140, 22), 355), 235, dict(sx=122), 0.795, 0.95),
    ((1150, 750, 8, ('T-bar', 387.5, 11, 138.5, 17.5), 355), 235, dict(sx=100), 0.971, 0.95),
    # 7 % below: the plate alone (s/t 39) gets 0.857 of yield, and 0.816 with finite elements; not from the snipe
    ((1000, 650, 16.5, ('Angle', 339, 8.5, 99.5, 16.5), 355), 355, dict(sx=100), 0.459, 0.92),
    # shear between the plate and the end of the stiffener
    ((1800, 700, 16, ('T-bar', 400, 18, 150, 25), 355), 355, dict(sx=162, sy=10, tau=20), 0.975, 0.95),
    ((2000, 750, 15, ('Flatbar', 435.5, 27, 0, 0), 355), 355, dict(sx=100, sy=14, tau=33), 0.637, 0.95),
    ((2350, 700, 17, ('Angle', 398, 12, 132, 22), 355), 355, dict(sx=100, sy=6, tau=39), 0.514, 0.95),
    # short bays with heavy stiffeners
    ((1200, 800, 10, ('T-bar', 450, 18, 150, 25), 355), 355, dict(sx=100), 0.916, 0.95),
    ((950, 900, 10, ('Flatbar', 479, 30, 0, 0), 355), 355, dict(sx=100), 0.962, 0.95),
    ((650, 650, 8, ('Angle', 388.5, 12, 112, 18.5), 355), 355, dict(sx=100), 0.856, 0.95),
])
def test_effects_left_out_do_not_make_the_result_unsafe(shape, stiffener_yield, loads, expected, lowest):
    '''Usage factor at the maximum load of nonlinear shell models, 12 or 16 elements over the spacing.'''
    panel = replace(sniped(shape, **loads), yield_stress_stiffener=stiffener_yield)
    for convention in ('puls', 'mechanical'):
        assert lowest * expected <= usage(panel, sniped_stress_convention=convention) <= 1.25 * expected


@pytest.mark.parametrize('shape,loads,before,finite_elements', [
    # values of 9fd9f04, and those of the finite element models at the maximum load
    (TEE_559, dict(sx=250, sy=80, tau=50), 0.967, 0.921),
    (TEE_673, dict(sx=60, sy=50, tau=-50), 0.653, 0.439),
    (ANGLE_3039, dict(sx=90, tau=10), 0.458, 0.445),
    (TEE_5555, dict(sx=80, sy=60, sy2=10, tau=-40), 0.577, 0.450),
])
def test_compact_plates_keep_their_usage_factor(shape, loads, before, finite_elements):
    panel = sniped(shape, **loads)
    assert usage(panel, sniped_stress_convention='puls') == pytest.approx(before, rel=0.02)
    assert 0.95 * finite_elements <= usage(panel, sniped_stress_convention='mechanical') <= 1.02 * before


@pytest.mark.parametrize('shape,first,middle', [(BULB_3037, 1.843, 1.782), (TEE_3503, 2.035, 1.92), (TEE_673, 1.965, 1.802)])
def test_plate_stress_of_a_linear_shell_model(shape, first, middle):
    '''Mean plate stress / sigma_x half a spacing from the frame and at midspan; stiffeners end 20 mm from the frame.'''
    panel = sniped(shape, sx=1.0)
    model, _ = plate_model(panel)
    whole = section(panel)
    bow = 0.001 * panel.length * whole.area * whole.z / whole.inertia
    highest = max(first + bow * math.sin(0.5 * math.pi * panel.width / panel.length), middle + bow)
    assert model.stress(1.0) == pytest.approx(highest, rel=0.025)
    assert whole.area / (whole.plate + model.bar_area) == pytest.approx(middle, rel=0.01)
    assert whole.area / (whole.plate + model.transfer * model.bar_area) == pytest.approx(first, rel=0.025)


# --- tripping of a stiffener whose flange is in tension ------------------------------------------------------------

# panels 8 and 13 of the finite element series: s/t 75 and 118
TEE_8 = (2400, 600, 8, ('T-bar', 262.5, 7.5, 74.5, 9.5), 390)
TEE_13 = (2800, 650, 5.5, ('T-bar', 251, 7, 71, 9), 355)


@pytest.mark.parametrize('shape,loads,expected,highest', [
    # 1.20 and 1.45 before the bending of the buckles was counted in the plate, whose check governs here
    (TEE_8, dict(sx=100, sy=10, tau=20), 0.590, 1.25),
    (TEE_13, dict(sx=100, tau=30, p=0.0305), 0.856, 1.55),
])
def test_flange_in_tension_does_not_trip(shape, loads, expected, highest):
    '''The axial force enters at the plate and bends the flange into tension.

    The finite element flange has less than half of the yield stress at the maximum load; the check of the initial
    twist had the mean stress in it and gave 1.23 and 1.42 (with the PULS factor 1.47 and 1.73) times the finite
    element usage factor.
    '''
    result = solve(sniped(shape, **loads), sniped_stress_convention='mechanical')
    assert 0.95 * expected <= result.ultimate_usage_factor <= highest * expected
    yields = result.diagnostics['final_yield_utilization']
    assert yields is None or not yields.get('torsional_deformation_stress') or yields['torsional_deformation_stress'] < 40


def relief(panel, load, **changes):
    panel = replace(panel, **changes)
    whole = S.build_section_properties(panel)
    euler = math.pi ** 2 * E * whole.inertia_x / panel.length ** 2
    return S._sniped_tripping_relief(panel, whole, whole, load, euler), euler


@pytest.mark.parametrize('stiffener', [('Flatbar', 200, 12, 0, 0), ('T-bar', 300, 10, 120, 16), ('Angle', 300, 10, 120, 16)])
def test_stress_that_drives_tripping_is_the_mean_over_the_height_with_the_square_of_the_movement(stiffener):
    panel = sniped((3000, 800, 12, stiffener, 355), sx=80, p=0.005)
    whole = section(panel)
    _, hw, tw, bf, tf = stiffener
    heights = 6 + (np.arange(20000) + 0.5) * hw / 20000
    parts = [(heights, np.full(20000, hw * tw / 20000)), (np.array([6 + hw + tf / 2]), np.array([bf * tf]))]
    for side, pressure in (('plate', 0.0), ('stiffener', 0.005), ('both', 0.005)):
        value, euler = relief(panel, 1.3, pressure_side=side)
        force = 1.3 * 80 * whole.area
        r = force / euler
        u = math.pi / 2 * math.sqrt(r)
        moment = force * whole.z - force * 3.0 / (1 - r)
        moment -= pressure * 800 * 3000 ** 2 / 8 * 2 * (1 / math.cos(u) - 1) / u ** 2
        top = sum(np.sum(a * z ** 2 * (-moment * (z - whole.z) / whole.inertia)) for z, a in parts)
        mean = top / sum(np.sum(a * z ** 2) for z, a in parts)
        assert mean < 0 and value == pytest.approx(mean, rel=1e-4)


def test_moments_that_compress_the_flange_give_no_relief():
    panel = sniped((3000, 800, 12, ('T-bar', 300, 10, 120, 16), 355), sx=-80)
    assert relief(panel, 1.0)[0] == 0 > relief(panel, 1.0, axial_stress=80.0)[0]
    assert relief(panel, 1.0, axial_stress=5.0, pressure=0.05, pressure_side='stiffener')[0] == 0
    # a deflection without end: the yield check refuses, no relief here
    assert relief(panel, 1e6, axial_stress=80.0)[0] == 0


# --- the stiffener as a bar --------------------------------------------------------------------------------------

@pytest.mark.parametrize('stiffener', [('Flatbar', 200, 12, 0, 0), ('T-bar', 300, 10, 120, 16), ('Angle', 300, 10, 120, 16)])
def test_bar_area_is_that_of_a_bar_pulled_at_its_root(stiffener):
    _, hw, tw, bf, tf = stiffener
    panel = sniped((3000, 800, 12, stiffener, 355), sx=100)
    parts = [(hw * tw, 6 + hw / 2, hw)] + ([(bf * tf, 6 + hw + tf / 2, tf)] if bf else [])
    area = sum(a for a, _, _ in parts)
    d = sum(a * z for a, z, _ in parts) / area
    # the plate bends with the stiffener: its own inertia about its mid-plane is added
    inertia = 800 * 12 ** 3 / 12 + sum(a * h * h / 12 + a * (z - d) ** 2 for a, z, h in parts)
    bar, length = S._sniped_plate_bar(panel, S.build_section_properties(panel))
    assert bar == pytest.approx(area / (1 + area * d * d / inertia), rel=1e-9)
    assert 0 < length < panel.width


def test_flat_bar_on_a_thin_plate_counts_a_quarter_and_transfers_over_the_closed_length():
    '''Web shear of a flat bar pulled at its root: 1 - 4 y + 3 y^2, mean square 2/15.'''
    s, t, h, tw = 800.0, 0.001, 200.0, 12.0
    panel = sniped((3000, s, t, ('Flatbar', h, tw, 0, 0), 355), sx=1)
    bar, length = S._sniped_plate_bar(panel, S.build_section_properties(panel))
    assert bar == pytest.approx(h * tw / 4, rel=1e-4)
    compliance = s / (12 * t) + h / tw * 2 / 15
    assert length ** 2 == pytest.approx(2 * (1 + NU) * compliance / (1 / (s * t) + 1 / bar), rel=1e-4)


def random_state(seed):
    panel = sniped((2000, 800, 10, ('T-bar', 300, 10, 120, 16), 355), sx=100)
    config = S.S3SolverConfig()
    modes = [m for m in S.build_ritz_modes(panel, S.build_section_properties(panel), config, plate_imperfection=())
             if m.family == 'local']
    field = S._build_ritz_runtime(panel, modes, config).membrane
    return panel, modes, field, np.random.default_rng(seed).normal(size=len(modes)) * 3


def test_edge_bar_takes_what_the_plate_loses_at_equal_edge_strain():
    panel, modes, field, w = random_state(1)
    plate_area, bar_area = 8000.0, 1500.0
    with_bar = S._with_edge_bar(field, modes, panel.length, plate_area, bar_area)
    shortening = sum(m.kx ** 2 * a * a for m, a in zip(modes, w)) / 8
    before, after = S._membrane_amplitudes(field, w), S._membrane_amplitudes(with_bar, w)
    # The mean stress of the plate changes by the uniform part, the edge strain by the mean of both edges.
    x, y, shear = (new - old for new, old in zip(S._membrane_stress_components(with_bar, after),
                                                 S._membrane_stress_components(field, before)))
    assert np.ptp(x) < 1e-9 * abs(x[0]) and not y.any() and not shear.any()
    edge = float(np.mean(with_bar.edge_mean_axial_factors @ after))
    assert float(np.mean(field.edge_mean_axial_factors @ before)) == pytest.approx(E * shortening, rel=1e-9)
    assert plate_area * x[0] + bar_area * edge == pytest.approx(0, abs=1e-9 * plate_area * abs(x[0]))


def test_force_of_the_edge_bar_is_the_gradient_of_its_energy():
    panel, modes, field, w = random_state(2)
    plate_area, bar_area = 8000.0, 1500.0
    with_bar = S._with_edge_bar(field, modes, panel.length, plate_area, bar_area)

    def energy(q):
        g = sum(m.kx ** 2 * a * a for m, a in zip(modes, q)) / 8
        return 0.5 * E * panel.length * g * g * plate_area * bar_area / (plate_area + bar_area)

    force = S._membrane_state_python(with_bar, w)[1] - S._membrane_state_python(field, w)[1]
    scale = np.abs(force).max()
    for i in range(0, len(w), 5):
        step = np.zeros(len(w))
        step[i] = 1e-4
        assert force[i] == pytest.approx((energy(w + step) - energy(w - step)) / 2e-4, abs=1e-6 * scale)


# --- stresses that are included -----------------------------------------------------------------------------------

def test_plate_stress_counts_pressure_bow_and_transverse_stress():
    shape = (3000, 800, 12, ('T-bar', 300, 10, 120, 16), 355)
    panel = sniped(shape, sx=50, sy=20, sy2=60, p=0.05)
    whole = section(panel)
    force = 1.4 * 50 * whole.area
    euler = math.pi ** 2 * E * whole.inertia / 3000 ** 2
    u = math.pi / 2 * math.sqrt(force / euler)
    load = 0.05 * 800
    # exact hinged beam-column: end moments N e, uniform load; bow L / 1000
    moment = (force * whole.z / math.cos(u) + load * (1 / math.cos(u) - 1) * euler * 3000 ** 2 / math.pi ** 2 / force
              + force * 3.0 / (1 - force / euler))
    model, _ = plate_model(panel, euler)
    bar = whole.area / (1 + whole.area * whole.z ** 2 / whole.inertia) - whole.plate
    expected = 1.4 * 50 + moment * whole.z / whole.inertia + NU * 1.4 * 60 * bar / (whole.plate + bar)
    assert model.stress(1.4) == pytest.approx(expected, rel=1e-6)
    # pressure on the other side does not relieve
    other, _ = plate_model(replace(panel, pressure_side='stiffener'), euler)
    without, _ = plate_model(replace(panel, pressure=0.0), euler)
    assert other.stress(1.4) == without.stress(1.4)
    both, _ = plate_model(replace(panel, pressure_side='both'), euler)
    assert both.stress(1.4) == model.stress(1.4)
    assert model.stress(1.4) == plate_model(replace(panel, transverse_stress_1=60, transverse_stress_2=20), euler)[0].stress(1.4)


# --- the failure load ---------------------------------------------------------------------------------------------

def random_sniped(r):
    fy = r.choice((235, 355, 420))
    t = r.uniform(8, 25)
    s = t * r.uniform(20, 110)
    length = s * r.uniform(0.8, 5)
    hw = r.uniform(0.2, 0.7) * s
    tw = hw / r.uniform(12, 50)
    kind = r.choice(('Flatbar', 'T-bar', 'Angle'))
    if kind == 'Flatbar':
        hw, tw, bf, tf = min(hw, 0.4 * s), hw / r.uniform(8, 18), 0, 0
    else:
        bf, tf = hw * r.uniform(0.25, 0.5), tw * r.uniform(1, 2.5)
    loads = dict(sx=r.uniform(20, 200))
    if r.random() < 0.5:
        loads['sy'] = r.uniform(-60, 60)
    if r.random() < 0.3:
        loads['sy2'] = r.uniform(-60, 60)
    if r.random() < 0.5:
        loads['tau'] = r.uniform(-80, 80)
    if r.random() < 0.5:
        loads['p'] = r.uniform(0, 1.0) * fy * (t / s) ** 2
    return sniped((length, s, t, (kind, hw, tw, bf, tf), fy), **loads)


def test_failure_load_is_where_the_plate_just_carries_its_stresses():
    '''Bisection with load paths of its own against the search, and the quick bound against the load path.'''
    r = random.Random(5)
    found = held = 0
    while found < 6 or held < 6:
        panel = random_sniped(r)
        whole = S.build_section_properties(panel)
        euler = math.pi ** 2 * E * whole.inertia_x / panel.length ** 2
        model, runtime = plate_model(panel, euler)
        upper = 0.95 * min(euler / (panel.axial_stress * whole.area), 3.0)
        load = S._sniped_plate_capacity(model, upper, runtime)
        if load is None:
            continue
        if load == upper:
            held += 1
            assert model.capacity(upper, upper) >= upper * (1 - 1e-6)
            continue
        found += 1
        assert model.capacity(load * 0.999) > load * 0.999
        assert model.capacity(load * 1.001) < load * 1.001


@pytest.mark.parametrize('loads', [dict(tau=50, p=0.074), dict(sy=-49, tau=-78, p=0.074), dict(sx=1, tau=50, p=0.074)])
def test_pressure_without_axial_force_has_a_value(loads):
    '''The stress from the pressure is constant: the plate fails a little earlier, the panel is not refused.'''
    shape = (2200, 800, 17, ('L-bulb', 350, 14, 60, 38), 315)
    for convention in ('mechanical', 'puls'):
        with_side, other = (
            solve(replace(sniped(shape, **loads), pressure_side=side), sniped_stress_convention=convention)
            for side in ('plate', 'stiffener')
        )
        assert with_side.valid and other.valid
        assert other.ultimate_usage_factor <= with_side.ultimate_usage_factor <= 1.1 * other.ultimate_usage_factor


def test_loads_scale_the_usage_factor_and_dimensions_do_not_change_it():
    for shape in (BULB_3037, TEE_3503, (2500, 900, 11, ('Flatbar', 250, 18, 0, 0), 355)):
        panel = sniped(shape, sx=90, sy=10, sy2=25, tau=20)
        value = usage(panel)
        assert usage(scale_loads(panel, 2.5)) == pytest.approx(2.5 * value, rel=1e-3)
        assert usage(scale_size(panel, 0.37)) == pytest.approx(value, rel=1e-3)
        assert usage(replace(panel, transverse_stress_1=25, transverse_stress_2=10)) == pytest.approx(value, rel=1e-3)


@pytest.mark.parametrize('name,low,high,loads', [
    ('plate_thickness', 9.0, 24.0, dict(sx=100, sy=10, tau=10)),
    ('stiffener_height', 150.0, 420.0, dict(sx=100, sy=10, tau=10)),
    ('axial_stress', -40.0, 160.0, dict(sy=20, tau=30)),
    ('pressure', 0.0, 0.06, dict(sx=100, sy=10)),
    ('transverse_stress_2', -60.0, 60.0, dict(sx=100, sy=10)),
    ('shear_stress', 0.0, 90.0, dict(sx=100)),
])
@pytest.mark.parametrize('convention', ['mechanical', 'puls'])
def test_usage_factor_does_not_jump(name, low, high, loads, convention):
    '''A change of 0.02 % of the range never changes the usage factor by more than 0.5 %.

    One known step: between 51.25 and 51.27 MPa of uneven transverse stress the plate fails on another
    load path, and the usage factor rises from 0.6613 to 0.6719.
    '''
    def usage(panel):
        return S.solve_s3_panel(panel, S.S3SolverConfig(sniped_stress_convention=convention)).ultimate_usage_factor

    base = sniped((2000, 800, 12, ('T-bar', 300, 12, 100, 16), 355), **loads)
    grid = np.linspace(low, high, 25)
    values = [usage(replace(base, **{name: float(v)})) for v in grid]
    # bisect the steepest intervals: a jump stays, a slope vanishes
    steps = sorted(range(24), key=lambda i: -abs(values[i + 1] - values[i]))[:4]
    for i in steps:
        (a, fa), (b, fb) = (grid[i], values[i]), (grid[i + 1], values[i + 1])
        while b - a > 2e-4 * (high - low):
            m = 0.5 * (a + b)
            fm = usage(replace(base, **{name: float(m)}))
            if abs(fm - fa) > abs(fb - fm):
                b, fb = m, fm
            else:
                a, fa = m, fm
        known = (name, convention) == ('transverse_stress_2', 'mechanical') and 51.2 < a < b < 51.3
        assert abs(fb - fa) <= (0.017 if known else 5e-3) * max(fa, fb), (name, a, fa, fb)


def test_more_load_never_lowers_the_usage_factor():
    base = sniped((2000, 800, 10, ('T-bar', 300, 12, 100, 16), 355), sx=60, sy=10, tau=10)
    for name, values in (('axial_stress', (60, 80, 110, 150)), ('pressure', (0, 0.02, 0.04, 0.05)),
                         ('shear_stress', (10, 30, 60, 90))):
        factors = [usage(replace(base, **{name: v})) for v in values]
        assert all(b >= a * (1 - 1e-3) for a, b in zip(factors, factors[1:])), (name, factors)


# --- scope and failure --------------------------------------------------------------------------------------------

def test_only_sniped_panels_enter_the_check(monkeypatch):
    def refuse(*_):
        raise AssertionError('entered')

    monkeypatch.setattr(S, '_with_sniped_plate_limit', refuse)
    length, spacing, plate, stiffener, fy = BULB_3037
    solve(s3(length, spacing, plate, stiffener, fy=fy, sx=100))
    solve(u3(1600, 800, 12, sx=100))
    with pytest.raises(AssertionError):
        solve(sniped(BULB_3037, sx=100))


def test_without_a_value_the_panel_is_refused(monkeypatch):
    panel = sniped(BULB_3037, sx=100, sy=10, tau=10)
    for name, value in (('capacity', None), ('capacity', 0.0), ('capacity', math.nan)):
        with monkeypatch.context() as patch:
            patch.setattr(S._SnipedPlate, name, lambda *_, value=value: value)
            result = solve(panel)
        assert not result.valid and result.ultimate_usage_factor is None
        assert result.diagnostics['stage'] == 'sniped-plate'
    with monkeypatch.context() as patch:
        patch.setattr(S, '_sniped_plate_stress', lambda *_: math.nan)
        assert not solve(panel).valid


TEE_NAN = (2000, 800, 12, ('T-bar', 300, 12, 100, 16), 355)


def spoiled(original, which, seen):
    '''The function with NaN as its result where which(count, arguments) says so.'''
    def call(*args, **kwargs):
        value = original(*args, **kwargs)
        seen.append(1)
        if not which(len(seen), args):
            return value
        seen.append('used')
        if isinstance(value, dict):
            return {**value, 'stress': math.nan}
        return np.full_like(value, math.nan) if isinstance(value, np.ndarray) else math.nan
    return call


def only_plate(_, args):
    '''_plate_yield_ratio(panel, modes, amplitudes, load, ...) of the plate alone, under load.'''
    return args[3] > 0 and all(mode.family == 'local' for mode in args[1])


@pytest.mark.parametrize('name,which', [
    ('_plate_yield_ratio', only_plate),
    ('_plate_yield_ratio', lambda count, args: args[3] > 0),
    ('_plate_yield_ratio', lambda count, args: count == 4),
    ('_max_von_mises_ratio', lambda count, args: count == 6),
    ('_stiffener_torsional_deformation_stress', lambda count, args: count == 3),
    ('_sniped_tripping_relief', lambda count, args: count == 5),
])
def test_value_that_is_not_a_number_refuses_the_panel(monkeypatch, name, which):
    panel = sniped(TEE_NAN, sx=160)
    assert solve(panel).valid
    seen = []
    monkeypatch.setattr(S, name, spoiled(getattr(S, name), which, seen))
    result = solve(panel)
    assert 'used' in seen
    assert not result.valid and result.ultimate_usage_factor is None and result.invalid_reason == 'non-convergence'


@pytest.mark.parametrize('panel', [
    s3(2000, 800, 12, ('T-bar', 300, 12, 100, 16), sx=120, sy=10), u3(1600, 800, 12, sx=100, tau=20)])
def test_value_that_is_not_a_number_refuses_other_panels_too(monkeypatch, panel):
    assert solve(panel).valid
    for name in ('_plate_yield_ratio', '_stiffener_torsional_deformation_stress')[:1 if isinstance(panel, S.U3PanelInput) else 2]:
        with monkeypatch.context() as patch:
            seen = []
            patch.setattr(S, name, spoiled(getattr(S, name), lambda count, args: count == 4, seen))
            assert not solve(panel).valid
            assert 'used' in seen


@pytest.mark.parametrize('place', [0, 7, 40, -1])
def test_one_stress_that_is_not_a_number_is_not_dropped(place):
    stresses = np.linspace(10.0, 300.0, 81)
    for position in range(3):
        parts = [stresses.copy(), 0.1 * stresses, 0.2 * stresses]
        parts[position][place] = math.nan
        assert math.isnan(S._max_von_mises_ratio(*parts, 355.0))
    assert S._largest_ratio(1.0, 2.0, math.inf) == math.inf
    assert math.isnan(S._largest_ratio(1.0, math.nan, 2.0)) and math.isnan(S._largest_ratio(math.nan, 2.0))


def test_inputs_too_large_to_calculate_with_are_refused():
    for name, value in (('axial_stress', 1e155), ('transverse_stress_1', -1e200), ('shear_stress', 1e300)):
        for panel in (sniped(TEE_NAN, sx=100), s3(2000, 800, 12, ('T-bar', 300, 12, 100, 16), sx=100)):
            result = solve(replace(panel, **{name: value}))
            assert not result.valid and result.invalid_reason == 'non-finite-input'
    result = solve(replace(u3(1600, 800, 12, sx=100), axial_stress_1=1e155))
    assert not result.valid and result.invalid_reason == 'non-finite-input'


def test_diagnostics_belong_to_the_governing_check():
    result = solve(sniped(TEE_3503, sx=90, sy=10, tau=10))
    info = result.diagnostics
    capacity = 1 / result.ultimate_usage_factor
    for name in ('capacity_factor', 'raw_capacity_factor', 'yield_capacity_factor'):
        assert info[name] == pytest.approx(capacity, rel=1e-12)
        assert info['stiffened_panel_path'][name] > 1.2 * capacity
    assert info['buckling_strength']['raw_ultimate_usage_factor'] == pytest.approx(result.ultimate_usage_factor, rel=1e-12)
    assert info['final_yield_utilization']['plate'] == info['final_yield_utilization']['max'] == pytest.approx(1)
    assert info['final_yield_utilization']['stiffener'] is None
    assert info['stiffened_panel_path']['collapse_state'] == 'major-yield'
    # not governed by the plate: as before
    other = solve(sniped(ANGLE_3039, sx=90, tau=10)).diagnostics
    assert not other['sniped_plate']['governs'] and 'stiffened_panel_path' not in other


@pytest.mark.parametrize('thickness,loads', [(11, dict(sx=150, p=0.06)), (12, dict(sx=100, tau=18)), (9, dict(sx=60, p=0.03))])
@pytest.mark.parametrize('config', [dict(), dict(include_pressure_dominated_yield_in_buckling_strength=False),
                                    dict(include_solver_diagnostics=False)])
def test_confidence_is_that_of_the_final_result(thickness, loads, config):
    length, spacing, _, stiffener, fy = TEE_NAN
    panel = sniped((length, spacing, thickness, stiffener, fy), **loads)
    result = solve(panel, **config)
    assert result.valid and result.diagnostics['sniped_plate']['governs']
    again = S._attach_reliability(result, panel, S.S3SolverConfig(**config), 'S3', S.solve_s3_panel, [])
    assert (result.confidence, result.confidence_reasons) == (again.confidence, again.confidence_reasons)
    assert result.buckling_usage_factor >= result.ultimate_usage_factor or result.confidence == 'low'


def test_diagnostics_and_convergence_check_use_the_limit():
    panel = sniped(TEE_3503, sx=90, sy=10, tau=10)
    result = solve(panel)
    info, strength = result.diagnostics['sniped_plate'], result.diagnostics['buckling_strength']
    assert info['governs'] and info['capacity_factor'] == result.diagnostics['capacity_factor']
    assert strength['ultimate_usage_factor'] == result.ultimate_usage_factor == 1 / info['capacity_factor']
    assert result.buckling_usage_factor >= result.ultimate_usage_factor
    checked = solve(panel, check_mode_convergence=True)
    assert checked.ultimate_usage_factor == result.ultimate_usage_factor
    assert checked.diagnostics['mode_convergence']['max_relative_drift'] < 0.05
