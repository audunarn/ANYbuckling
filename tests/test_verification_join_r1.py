'''
Panels under pressure and panels with sniped stiffeners: first review round of the joined branch (2026-12-29).

Expected values come from nonlinear finite element models, statics or
invariance, not from the output of the solver under test.  MPa, mm, compression positive.
'''
import math
import random
from dataclasses import replace

import numpy as np
import pytest

from anybuckling.semianalytical import solver as S
from test_verification_hinge import one_side, usage
from test_verification_sa import s3, scale_loads, section, solve
from test_verification_snipe import TEE_673, plate_model, sniped
from test_verification_trip_r1 import factor


# --- 1: the plate between the stiffeners carries the pressure ------------------------------------------------------

def bent(share, along, shear, fy, t):
    """Moment and mean transverse stress of a section, from stresses at yield; share: part with the higher transverse stress."""
    z = (np.arange(4000) + 0.5) / 4000 * t - 0.5 * t
    root = math.sqrt(fy ** 2 - 3 * shear ** 2 - 0.75 * along ** 2)
    transverse = np.where(z < (share - 0.5) * t, 0.5 * along + root, 0.5 * along - root)
    assert np.sqrt(along ** 2 - along * transverse + transverse ** 2 + 3 * shear ** 2) == pytest.approx(fy)
    return abs(np.mean(transverse * z)) * t, np.mean(transverse)


def carried(along, transverse, shear, p, fy, t, spacing, length, count=600):
    """Whether strips across the spacing, clamped at the stiffeners, carry the pressure and the transverse stress."""
    if along ** 2 - along * transverse + transverse ** 2 + 3 * shear ** 2 >= fy ** 2:
        return False
    sections = [bent(share, along, shear, fy, t) for share in np.linspace(0, 1, 201)]
    x = (np.arange(count) + 0.5) / count * 0.5 * length
    highest = []
    for loaded in np.minimum(x, 0.5 * spacing):         # the rest of the load is nearer to a frame
        carrying = [mean for moment, mean in sections if 2 * moment >= 0.5 * p * loaded ** 2]
        # tension: hangs between the stiffeners and takes no compression
        highest.append(max(carrying + ([0.0] if min(mean for _, mean in sections) <= 0 else [-math.inf])))
    return np.mean(highest) >= transverse


@pytest.mark.parametrize('loads', [
    dict(sx=0, sy=0, tau=100, p=0.5), dict(sx=-188, sy=0, tau=50, p=0.35), dict(sx=100, sy=60, tau=-30, p=0.5),
    dict(sx=-60, sy=-80, tau=20, p=0.6), dict(sx=60, sy=40, tau=80, p=1.1), dict(sx=0, sy=90, tau=0, p=0.3),
])
def test_strips_across_the_spacing_are_in_equilibrium_below_yield(loads):
    """Same statics with the stresses integrated over the thickness."""
    panel = s3(3000, 700, 14, ('T-bar', 400, 12, 120, 20), fy=300, **loads)
    whole = section(panel)
    # the bar follows the shortening of the plate, but not its widening
    share = (1 - whole.plate / whole.area) * 0.3
    found = S._plate_factor_under_pressure(panel)

    def carries(k):
        return carried(k * (loads['sx'] + share * loads['sy']), k * loads['sy'], k * loads['tau'], loads['p'], 300, 14, 700, 3000)

    assert carries(0.97 * found) and not carries(1.03 * found)


def test_plate_without_in_plane_stress_or_pressure():
    """Pressure up to 4 fy (t / s)^2 leaves the plate a transverse stress; with no pressure the plate yields by von Mises."""
    panel = s3(3000, 700, 14, ('T-bar', 400, 12, 120, 20), fy=300, sx=90, sy=0, tau=70)
    assert S._plate_factor_under_pressure(panel) == pytest.approx(300 / math.sqrt(90 ** 2 + 3 * 70 ** 2))
    assert S._plate_factor_under_pressure(replace(panel, pressure=1e-9)) == pytest.approx(S._plate_factor_under_pressure(panel), rel=1e-6)
    strip = 4 * 300 * (14 / 700) ** 2
    only = replace(panel, axial_stress=0.0, shear_stress=1.0)
    # 1 - 3 (tau / fy)^2 = m^2 for a strip that carries all of it in bending
    assert S._plate_factor_under_pressure(replace(only, pressure=0.6 * strip)) >= 300 * math.sqrt((1 - 0.36) / 3)


# Pressure on the plate side; usage factor at the load maximum.  A run that ends with a rising load gives an upper
# limit only and does not show that a panel fails: no such panel here.
PLATE_SIDE = {
    '1240': (((3900, 650, 16, ('L-bulb', 340, 15, 64, 36.82)), dict(fy=265, sx=-30, sy=50, tau=-100, p=0.38)), 0.805),
    '74': (((4200, 670, 12, ('T-bar', 660, 12, 200, 30)), dict(fy=355, sx=90, sy=60, tau=-100, p=0.42)), 1.330),
    '3475': (((4100, 680, 13, ('L-bulb', 450, 14, 98, 23.68)), dict(fy=235, sx=-20, sy=60, tau=70, p=0.39)), 1.725),
    '828': (((2300, 660, 12, ('Angle', 350, 11.5, 120, 18)), dict(fy=235, sx=0, sy=70, tau=10, p=0.4)), 1.505),
    '4833': (((4700, 830, 17, ('Angle', 775, 14, 200, 30)), dict(fy=235, sx=10, sy=70, tau=-20, p=0.45)), 1.647),
}


@pytest.mark.parametrize('name', PLATE_SIDE)
def test_plate_that_fails_under_the_pressure_is_found_in_every_state(name):
    """The stiffener stays elastic, or no moment moves: the plate was not asked for the pressure."""
    (shape, loads), expected = PLATE_SIDE[name]
    panel = s3(*shape, **loads)
    for result in (solve(panel), one_side(panel, 'plate')):
        value = result.ultimate_usage_factor
        assert value >= 0.95 * expected or (expected > 1.05 and value > 1.0)
        # 36 % above the finite elements is the most that README.md states
        assert value <= 1.37 * expected


@pytest.mark.parametrize('shape,loads,expected', [
    # blind 5: uniform stress along the strip leaves more bending than a full von Mises block; still rising at 1 / 0.916
    ((3829, 895, 23, ('L-bulb', 392, 13.3, 53, 23.5)), dict(fy=235, sx=-188, tau=50, p=0.201), 0.916),
    # 5862: 2.5 times the strip load and it reaches its load maximum at a usage factor of 0.491
    ((2000, 880, 10, ('Angle', 300, 10.5, 100, 15)), dict(fy=315, sx=60, sy=10, tau=-20, p=0.41), 0.491),
    # 4013 and 3728: still rising
    ((4300, 820, 11, ('T-bar', 500, 14, 200, 50)), dict(fy=355, sx=60, sy=-10, tau=100, p=0.39), 0.625),
    ((3500, 810, 12, ('Angle', 450, 11.5, 120, 25)), dict(fy=265, sx=-80, sy=-20, tau=80, p=0.42), 0.641),
])
def test_plate_check_does_not_refuse_what_the_finite_elements_carry(shape, loads, expected):
    panel = s3(*shape, **loads)
    assert 1 / S._plate_factor_under_pressure(panel) <= 1.0
    assert 0.95 * expected <= usage(panel) <= 1.0


def test_no_step_where_the_plate_starts_to_govern():
    panel = s3(3900, 650, 16, ('L-bulb', 340, 15, 64, 36.82), fy=265, sx=-30, sy=50, tau=-100)
    values, states = [], set()
    for p in np.linspace(0.0, 0.38, 39):
        result = one_side(replace(panel, pressure=p), 'plate')
        values.append(result.ultimate_usage_factor)
        states.add(result.diagnostics['collapse_state'])
    assert 'plate-under-pressure' in states and len(states) > 1
    assert max(abs(np.diff(values))) < 0.03


def test_plate_check_is_absent_without_pressure_and_for_sniped_stiffeners():
    panel = s3(3900, 650, 16, ('L-bulb', 340, 15, 64, 36.82), fy=265, sx=30, sy=50, tau=-100)
    assert solve(panel).diagnostics['plate_under_pressure'] is None
    assert solve(replace(panel, pressure=0.05, stiffener_boundary='Sniped')).diagnostics['plate_under_pressure'] is None


# --- 2: sniped stiffeners with the applied stresses ----------------------------------------------------------------

ANGLE_3115 = (4800, 730, 19, ('Angle', 635, 12, 200, 35), 390)


@pytest.mark.parametrize('shape,loads,scale,expected', [
    (ANGLE_3115, dict(sx=190, sy=80, tau=70), 0.96, 1.134),
    (TEE_673, dict(sx=60, sy=50, tau=-50), 2.35, 0.439),
])
def test_applied_stresses_do_not_pass_a_panel_that_collapses(shape, loads, scale, expected):
    """Load maxima of shell models; the bending of the buckles takes a part of the plate section."""
    panel = scale_loads(sniped(shape, **loads), scale)
    value = usage(panel, sniped_stress_convention='mechanical')
    assert 0.95 * scale * expected <= value <= 1.05 * scale * expected


def test_section_of_the_buckled_plate():
    """One buckle: moments of the deflection by finite differences, Ilyushin's condition at the points of the grid.

    Bending and twist share the load of the deflection as is best for the plate (test_verification_join_r2).
    """
    panel = sniped(ANGLE_3115, sx=190, sy=80, tau=70)
    model, runtime = plate_model(panel, sniped_stress_convention='mechanical')
    modes = model.modes if hasattr(model, 'modes') else S.build_ritz_modes(panel, S.build_section_properties(panel), S.S3SolverConfig())
    config = S.S3SolverConfig(sniped_stress_convention='mechanical')
    runtime = S._build_ritz_runtime(panel, modes, config)
    amplitudes = np.zeros(len(modes))
    amplitudes[len(modes) // 2] = 6.0
    mode = modes[len(modes) // 2]
    field = S._plate_membrane_field(panel, modes, config, runtime)
    x, y, h = field.grid_x_fractions * panel.length, field.grid_y_fractions * panel.width, 0.05

    def w(a, b):
        return 6.0 * np.sin(mode.kx * a) * np.sin(mode.ky * b)

    wxx = (w(x + h, y) - 2 * w(x, y) + w(x - h, y)) / h ** 2
    wyy = (w(x, y + h) - 2 * w(x, y) + w(x, y - h)) / h ** 2
    wxy = (w(x + h, y + h) - w(x + h, y - h) - w(x - h, y + h) + w(x - h, y - h)) / 4 / h ** 2
    t, fy = 19.0, 390.0
    stiffness = 210000 * t ** 3 / 12 / (1 - 0.3 ** 2)
    # No load and little membrane stress: bending alone.
    found = S._plate_section_ratio(replace(panel, axial_stress=0.0, transverse_stress_1=0.0, transverse_stress_2=0.0, shear_stress=0.0),
                                   modes, amplitudes, 1.0, config, runtime)
    second = S._membrane_stress_components(field, S._membrane_amplitudes(field, amplitudes + [q.imperfection for q in modes]))
    n = np.array(second) / fy
    ratios = []
    for share in np.linspace(0, 1, 10001):
        m = np.array([-(wxx + share * wyy), -(wyy + share * wxx), -(1 - share) * wxy]) * stiffness / (fy * t ** 2 / 4)
        full = n[0] ** 2 - n[0] * n[1] + n[1] ** 2 + 3 * n[2] ** 2 + m[0] ** 2 - m[0] * m[1] + m[1] ** 2 + 3 * m[2] ** 2 + abs(
            n[0] * m[0] + n[1] * m[1] - 0.5 * (n[0] * m[1] + n[1] * m[0]) + 3 * n[2] * m[2]) / math.sqrt(3)
        ratios.append(math.sqrt(full.max()))
    assert found == pytest.approx(min(ratios), rel=1e-4)


# --- 3: one state for yield and tripping ---------------------------------------------------------------------------

def test_yield_and_tripping_use_the_same_moments(monkeypatch):
    """Row 655: the moments of the span grew by N / 29.6 MN for yield and by N / 50.7 MN for tripping."""
    panel = s3(5700, 760, 16, ('T-bar', 425, 15, 180, 25), fy=355, sx=90, sy=-20, tau=-10, p=0.19)
    moved, tripping = [], {}
    move, field = S._move_moments, S._stiffener_moment_field

    def spy_move(*args):
        result = move(*args)
        moved.append((args, result))
        return result

    def spy_field(panel, section, load, side, x, plastic=None, *rest):
        if plastic is not None:
            tripping[plastic] = field(panel, section, load, side, np.array([0.0, 0.5]), plastic, *rest)[0]
        return field(panel, section, load, side, x, plastic, *rest)

    monkeypatch.setattr(S, '_move_moments', spy_move)
    monkeypatch.setattr(S, '_stiffener_moment_field', spy_field)
    S._coupled_tripping.cache_clear()
    one_side(panel, 'plate')
    S._coupled_tripping.cache_clear()
    compared = 0
    for _, (moment, _, plastics) in moved:
        if 'plate' in plastics:
            # the last two rows: bow added and subtracted
            at = [int(np.argmin(abs(S._CONTINUOUS_STATIONS - place))) for place in (0.0, 0.5)]
            assert 0.5 * (moment[-1] + moment[-2])[at] == pytest.approx(tripping[plastics['plate']], rel=1e-6)
            compared += 1
    assert compared


# --- 4: a ratio that is not a number never removes a check ----------------------------------------------------------

@pytest.mark.parametrize('bad', [math.nan, -math.inf, -1.0])
@pytest.mark.parametrize('convention', ['puls', 'mechanical'])
def test_sniped_plate_with_a_ratio_that_is_none(monkeypatch, bad, convention):
    panel = s3(2000, 800, 12, ('T-bar', 300, 12, 100, 16), end='Sniped', sx=160)
    normal = solve(panel, sniped_stress_convention=convention)
    name = '_plate_yield_ratio' if convention == 'puls' else '_plate_section_ratio'
    ratio, hits = getattr(S, name), []

    def broken(panel, modes, amplitudes, load, config, runtime):
        if load > 0 and all(mode.family == 'local' for mode in modes if mode.imperfection):
            hits.append(load)
            return bad
        return ratio(panel, modes, amplitudes, load, config, runtime)

    monkeypatch.setattr(S, name, broken)
    result = solve(panel, sniped_stress_convention=convention)
    assert hits
    assert not result.valid or result.ultimate_usage_factor == pytest.approx(normal.ultimate_usage_factor, rel=1e-6)


def test_length_of_the_force_transfer_that_is_not_a_number(monkeypatch):
    """It was taken as a transfer over no length: a stiffener that carries its full share from the end on."""
    panel = s3(2000, 800, 12, ('T-bar', 300, 12, 100, 16), end='Sniped', sx=160)
    assert solve(panel).valid
    bar = S._sniped_plate_bar
    monkeypatch.setattr(S, '_sniped_plate_bar', lambda *args: (bar(*args)[0], math.nan))
    assert not solve(panel).valid


@pytest.mark.parametrize('bad', [math.nan, -math.inf, -1.0])
def test_plate_under_pressure_that_is_not_a_number(monkeypatch, bad):
    panel = s3(3900, 650, 16, ('L-bulb', 340, 15, 64, 36.82), fy=265, sx=-39, sy=65, tau=-130, p=0.38)
    monkeypatch.setattr(S, '_plate_ratio_under_pressure', lambda *args: bad)
    assert not solve(panel).valid
    monkeypatch.undo()
    monkeypatch.setattr(S, '_plate_factor_under_pressure', lambda *args, **kwargs: bad)
    assert not solve(panel).valid
    assert not one_side(panel, 'plate').valid


# --- 5, 6: narrow range of tripping, twist of the moved state -------------------------------------------------------

def test_narrow_range_in_which_the_stiffener_trips():
    """Stable at 0.9644 and at 0.9654, unstable between 0.96447615 and 0.96534207 (roots bracketed one by one)."""
    panel = s3(1800, 700, 12, ('Flatbar', 400, 8, 0, 0), sx=-18, sy=81, sy2=76, tau=63, p=0.4313)
    assert factor(panel) == pytest.approx(0.96447615, rel=1e-6)


def test_reported_twist_is_that_of_the_moments_that_are_left():
    """Row 3080."""
    panel = s3(4000, 600, 17, ('L-bulb', 320, 13, 59, 34.45), fy=460, sx=-100, p=0.49)
    final = solve(panel).diagnostics['final_yield_utilization']
    twist = final['torsional_deformation']
    assert final['plastic_moments']
    assert twist['stress'] == pytest.approx(max(max(values) for values in twist['varying_stress'].values()))


# --- 8: pressure above the plastic capacity of the plate ----------------------------------------------------------

@pytest.mark.parametrize('end, ratio, marked', [
    ('Cont', 0.99, False), ('Cont', 1.0, False), ('Cont', 1.01, True), ('Cont', 1.6, True), ('Sniped', 1.01, False),
])
def test_pressure_above_the_plastic_capacity_of_the_plate_is_marked(end, ratio, marked):
    """Above 4 fy (t / s)^2 the plate only hangs between the stiffeners: low confidence, and the usage factor stays."""
    panel = s3(3000, 700, 14, ('T-bar', 400, 12, 120, 20), fy=300, sx=60, sy=0, p=ratio * 4 * 300 * (14 / 700) ** 2)
    panel = replace(panel, stiffener_boundary=end)
    reasons = S._slender_plate_downgrades(panel)
    assert ('pressure-above-plastic-capacity-of-plate:collapse-may-be-far-unconservative' in reasons) == marked


def test_marked_pressure_reaches_the_result():
    panel = s3(3000, 700, 14, ('T-bar', 400, 12, 120, 20), fy=300, sx=60, sy=0, p=1.05 * 4 * 300 * (14 / 700) ** 2)
    result = solve(panel)
    assert result.valid and result.confidence == 'low'
    assert any('pressure-above-plastic-capacity-of-plate' in reason for reason in result.confidence_reasons)
