'''
Tripping of the stiffener (S3), third round of 2026-12-29: roots of the factor, number of half-waves, envelope of the twist, tension,
and the cache and ratios of the optimiser path.

Expected values: hand formulas, series, bounds, limits and finite element results; never the output of the solver.  MPa, mm, compression
positive.
'''
import math
import random
from dataclasses import fields, replace

import numpy as np
import pytest

from anybuckling.semianalytical import solver as S
from test_verification_sa import optimiser_panel, s3, solve, u3

E, NU = 210000.0, 0.3


def factor(panel, **config):
    found = S._stiffener_torsional_buckling(panel, S.S3SolverConfig(**config))
    return math.inf if found is None else found['factor']


def flat(height, web):
    return 'Flatbar', height, web, 0, 0


# --- roots of the factor ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize('sx', [1, -1, -20])
def test_pressure_that_alone_makes_the_stiffener_trip_is_refused_with_tension_too(sx):
    '''Trial shapes with a rigid root give 0.1959 MPa, an upper bound of the critical pressure; tension of the in-plane loads stabilises
    only above it.  UF 0.016 was accepted.  A pressure of 0.75 of the bound is no reason to refuse.'''
    panel = s3(3000, 600, 18, flat(350, 8), sx=sx, p=1.15 * 0.185)
    assert factor(panel) < 1e-6
    result = S.solve_s3_panel(panel)
    assert not result.valid and result.invalid_reason == 'pressure'
    assert S.solve_s3_panel(replace(panel, pressure=0.75 * 0.1959)).valid


def test_design_pressure_that_makes_the_stiffener_trip_is_no_pass():
    '''Under the pressure itself, 0.185 MPa, the stiffener is stable; under 1.15 times the pressure it is not.'''
    vector = S.predict_anystructure_uf_batch([(continuous_structure(-1, (350, 8), 18, 600, 3000), 185.0)])[0]
    assert not (vector[2] == 1 and vector[1] <= vector[3])


def test_lower_of_two_close_roots_is_found():
    '''Trial shapes with a rigid root: unstable between 0.8685 and 1.4922, stable below and above.  Nothing was found.'''
    panel = s3(1800, 700, 12, flat(400, 8), sx=-18, sy=81, sy2=76, tau=63, p=0.517)
    assert factor(panel) == pytest.approx(0.8685, rel=0.01)
    assert solve(panel).ultimate_usage_factor > 1 / 0.8685 * 0.99


def any_panel(rng):
    '''Low axial stress and high pressure included; slender flat bars trip by pressure most easily.'''
    kind, web, height = rng.choice(['Flatbar', 'T-bar', 'Angle', 'L-bulb']), rng.uniform(6, 13), rng.uniform(150, 600)
    stiffener = (kind, min(height, 45 * web), web, 0, 0) if kind == 'Flatbar' else (kind, height, web, rng.uniform(40, 160), rng.uniform(10, 25))
    sy = rng.choice([0, rng.uniform(-150, 100)])
    return s3(rng.uniform(1200, 5000), rng.uniform(500, 900), rng.uniform(10, 30), stiffener, sx=rng.choice([rng.uniform(-30, 30), rng.uniform(-200, 200)]),
              sy=sy, sy2=rng.choice([sy, rng.uniform(-150, 100)]), tau=rng.choice([0, rng.uniform(0, 100)]), p=rng.choice([rng.uniform(0, 0.1), rng.uniform(0.1, 0.8)]),
              end=rng.choice(['Cont', 'Cont', 'Sniped']))


@pytest.mark.parametrize('seed', range(24))
def test_no_load_below_the_factor_is_unstable(seed):
    '''Scan with 250 load factors, eigenvalues of the same matrices.'''
    rng = random.Random(seed)
    for _ in range(4):
        panel = any_panel(rng)
        model = S._CoupledTripping(panel)
        signs = S._tripping_pressure_signs(panel, S.S3SolverConfig())
        found = model.factor(6.0, signs, 1.0)
        lowest = lambda load: min(model.lowest(load, sign, 1.0)[0] for sign in signs)
        end = 6.0 if found is None else found[0]
        assert all(lowest(load) > 0 for load in np.linspace(0, end, 250, endpoint=False) if load < end * (1 - 1e-6)) or end == 0
        if found is not None:
            assert lowest(end * (1 + 1e-6)) <= 1e-9


# --- number of half-waves --------------------------------------------------------------------------------------------

@pytest.mark.parametrize('length, web, pressure', [(1200, 6, 0.625), (1200.0001, 6, 0.625), (1600, 7, 0.5), (1600.0001, 7, 0.5)])
def test_short_panel_that_trips_in_many_half_waves_is_refused(length, web, pressure):
    '''Trial shapes with a rigid root and 12, 24 and 40 half-waves: 0.583, 0.582, 0.582 MPa for the web of 6 mm.  With six half-waves the
    panel passed with 0.196; 0.0001 mm more length gave seven and the refusal.'''
    result = S.solve_s3_panel(s3(length, 700, 24, flat(300, web), sx=1, p=pressure))
    assert not result.valid and result.invalid_reason == 'pressure'


@pytest.mark.parametrize('seed', range(16))
def test_more_half_waves_do_not_change_the_factor(seed, monkeypatch):
    rng = random.Random(100 + seed)
    panel = replace(any_panel(rng), axial_stress=rng.uniform(20, 200), pressure=rng.uniform(0.01, 0.2), shear_stress=0.0)
    got = factor(panel)
    monkeypatch.setattr(S, 'COUPLED_HALF_WAVES', 9.0)
    S._coupled_tripping.cache_clear()
    more = factor(panel)
    S._coupled_tripping.cache_clear()
    assert more == pytest.approx(got, rel=0.005, abs=1e-9)


@pytest.mark.parametrize('stiffener, pressure', [(flat(300, 8), 0.1), (flat(250, 9), 0.15), (('Angle', 400, 10, 100, 14), 0.1)])
def test_no_step_where_the_number_of_half_waves_changes(stiffener, pressure):
    height = stiffener[1]
    for number in (6, 8, 11, 16):
        around = [s3(number * height / 3 * (1 + gap), 600, 18, stiffener, sx=100, p=pressure) for gap in (-1e-7, 1e-7)]
        assert len({len(S._CoupledTripping(panel).all_waves) for panel in around}) == 2
        assert factor(around[0]) == pytest.approx(factor(around[1]), rel=0.002)
        assert solve(around[0]).ultimate_usage_factor == pytest.approx(solve(around[1]).ultimate_usage_factor, rel=0.002)


@pytest.mark.parametrize('stiffener, length, sx', [(('Angle', 800, 13.5, 100, 9), 4800, 200), (('Angle', 180, 10, 170, 8.5), 5300, 90),
                                                   (('T-bar', 200, 13, 190, 8.5), 4500, 60), (('T-bar', 450, 11, 120, 14), 4000, 150)])
def test_short_half_waves_do_not_bring_local_buckling(stiffener, length, sx):
    '''With a uniform stress local buckling of web and flange is not tripping.  A vanishing gradient adds shorter half-waves to the mode,
    and those must not buckle on their own: the factor fell by up to 31 %.'''
    for end in ('Cont', 'Sniped'):
        even = s3(length, 700, 16, stiffener, sx=sx, end=end)
        assert factor(replace(even, transverse_stress_2=1e-6)) == pytest.approx(factor(even), rel=1e-5)


# --- stress of the twist ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize('panel, load', [
    (s3(3000, 600, 18, flat(300, 8), sx=3.4, p=0.18), 1.0),
    (s3(3000, 600, 18, flat(300, 8), sx=120, p=0.108), 0.6),
    (s3(3500, 700, 16, ('T-bar', 450, 10, 130, 15), sx=150, sy=-60, sy2=40, p=0.1), 1.0),
    (s3(3000, 650, 16, ('Angle', 350, 10, 90, 14), sx=80, sy=60, sy2=-90, p=0.12, end='Sniped'), 1.0)])
def test_envelope_of_the_twist_is_not_below_the_twist(panel, load):
    '''(E + C - G) a = G a_0 solved for every imperfect half-wave number, the stress at every station: 69.9 MPa where the envelope had 66.1.
    Compression all along the span, so the whole of G drives.  The envelope is nowhere above the envelope of all half-waves.'''
    model, x = S._CoupledTripping(panel), S._CONTINUOUS_STATIONS
    signs = S._tripping_pressure_signs(panel, S.S3SolverConfig())
    crests = 1000 / np.arange(1, len(model.waves) + 1)
    found = model.warping_stress(load, 0.0, signs, 1.0, crests)
    higher = 0
    for sign in signs:
        actual, bound = np.zeros(len(x)), np.zeros(len(x))
        for part in model.state(load, sign).parts:
            block, stiffness, work, share = part[0], part[1], part[2], part[-1]
            for column, wave in enumerate(block):
                if wave < len(model.waves):
                    shape = np.linalg.solve(stiffness - work, work[:, column]) * crests[wave] * share[column]
                    phase = np.outer(x, model.all_waves[block]) * math.pi
                    curvature = shape * model.all_k[block] ** 2
                    actual = np.maximum(actual, np.abs(np.sin(phase) @ curvature))
                    bound = np.maximum(bound, np.hypot(np.sin(phase) @ curvature, np.cos(phase) @ curvature))
        assert (found[sign] >= actual * (1 - 1e-9) - 1e-9).all() and (found[sign] <= bound * (1 + 1e-9)).all()
        higher += (found[sign] > actual * 1.001).any()
    assert higher


@pytest.mark.parametrize('panel, usage', [
    (s3(2500, 700, 12, ('Angle', 400, 8, 150, 12), sx=-353), 353 / 355),
    (s3(4000, 600, 12, flat(400, 7), sx=-310, fy=460, end='Sniped'), None)])
def test_tension_gives_no_stress_of_the_twist(panel, usage):
    '''Tension straightens the stiffener.  A difference of 1e-6 MPa between the transverse stresses gave UF 0.994 -> 1.003 and 0.936 ->
    1.047.  The first panel is an even tensile bar, the second one carried more than 1.22 times its load in a finite element analysis.'''
    even = solve(panel)
    assert even.ultimate_usage_factor == pytest.approx(usage, rel=1e-3) if usage else even.ultimate_usage_factor < 1
    for difference in (1e-6, 1e-3, 1e-1):
        for sy, sy2 in ((0, difference), (-difference, 0)):
            uneven = solve(replace(panel, transverse_stress_1=sy, transverse_stress_2=sy2))
            assert uneven.ultimate_usage_factor == pytest.approx(even.ultimate_usage_factor, abs=1e-5 + 0.01 * difference)
            twist = uneven.diagnostics['final_yield_utilization']['torsional_deformation_stress']
            assert twist < 1e-3 + 10 * difference


def test_stress_of_the_twist_grows_steadily_from_tension_to_compression():
    '''Uneven transverse stress on a panel in tension: the stress of the twist starts at zero where the first station is compressed.'''
    panel = s3(3000, 650, 14, ('Angle', 350, 9, 110, 14), sx=0, sy=-10, sy2=10)
    model, signs = S._CoupledTripping(panel), (0.0,)
    crests = 1000 / np.arange(1, len(model.waves) + 1)
    loads = np.linspace(0.0, 1.0, 21)
    stress = [model.warping_stress(load, 0.0, signs, 1.0, crests)[0.0].max() for load in loads]
    assert stress[0] == 0 and all(b > a for a, b in zip(stress, stress[1:]))
    assert stress[1] < 0.06 * stress[-1]


# --- cache of the optimiser ----------------------------------------------------------------------------------------

OTHER = {'sniped_stress_convention': 'mechanical', 'continuous_pressure_side': 'panel', 'continuous_bow_amplification': 'stiffener',
         'global_stiffened_strip_capacity_factor': 0.9, 'max_load_step': 0.3}


def changed(config, item):
    '''Another valid value of a setting.'''
    value = getattr(config, item.name)
    if item.name in OTHER:
        return OTHER[item.name]
    if isinstance(value, bool):
        return not value
    if isinstance(value, tuple):
        return value[:-1]
    return value + 1 if isinstance(value, int) else 0.9 * value + 0.01


@pytest.mark.parametrize('item', fields(S.S3SolverConfig), ids=lambda item: item.name)
def test_every_setting_is_in_the_key_of_the_cache(item):
    config = S.S3SolverConfig()
    if item.name in S.UNUSED_CONFIG_FIELDS:
        pytest.skip('without effect, other values are refused or ignored')
    other = replace(config, **{item.name: changed(config, item)})
    panel = s3(3000, 600, 18, ('Flatbar', 300, 8, 0, 0), sx=120, p=0.05)
    key = lambda c: S._anystructure_optimization_cache_key(panel, 'ultimate', 0.87, c)
    assert key(other) != key(config) and hash(key(config)) == hash(key(S.S3SolverConfig()))


def continuous_structure(sx, stiffener, plate, spacing, span):
    from anybuckling import FlatStru
    panel = FlatStru('Flat plate, stiffened')
    panel.set_material(mat_yield=355, emodule=210000, material_factor=1.15, poisson=0.3)
    panel.set_plate_geometry(spacing=spacing, thickness=plate, span=span)
    panel.set_stresses(pressure=0, sigma_x1=sx, sigma_x2=sx, sigma_y1=0, sigma_y2=0, tau_xy=0)
    panel.set_stiffener(hw=stiffener[0], tw=stiffener[1], bf=0, tf=0, stf_type='FB', spacing=spacing)
    panel.set_fixation_parameters()
    panel.set_buckling_parameters(calculation_method='SemiAnalytical S3/U3', buckling_acceptance='ultimate', stiffener_support='Continuous',
                                  pressure_side='stiffener side')
    return [panel._FlatStructure, None]


def test_one_cache_for_different_settings_gives_the_values_of_each():
    item, cache = continuous_structure(120, (300, 8), 18, 600, 3000), {}
    values = []
    for settings in ({}, dict(continuous_pressure_side='panel'), dict(torsional_restraint_factor=0.3), dict(continuous_bow_amplification='stiffener'), {}):
        config = S.S3SolverConfig(**settings)
        fresh = S.predict_anystructure_uf_batch([(item, 50.0)], config=config)
        cached = S.predict_anystructure_uf_batch([(item, 50.0)], config=config, cache=cache)
        assert np.array_equal(fresh, cached)
        values.append(fresh[0, 1])
    assert len(set(values)) > 2 and len(cache) == 4


# --- ratios that are no usable number --------------------------------------------------------------------------------

@pytest.mark.parametrize('wrong', [-math.inf, math.nan, -0.2])
def test_ratio_that_is_not_a_usable_number_refuses_the_panel(monkeypatch, wrong):
    '''-inf is the smallest of all, so the check was dropped: UF 1.032 -> 0.627, valid.  From zero load or only from half of the capacity on.'''
    panel, plate = s3(3000, 700, 12, ('T-bar', 300, 11, 100, 14), sx=50, tau=200), u3(3000, 700, 14, sx=100, tau=20)
    capacity = 1 / solve(panel).ultimate_usage_factor
    assert capacity < 1 and S.solve_u3_panel(plate).valid
    original = S._plate_yield_ratio

    def broken(panel, modes, amplitudes, load_factor, *args):
        return wrong if load_factor >= start else original(panel, modes, amplitudes, load_factor, *args)

    monkeypatch.setattr(S, '_plate_yield_ratio', broken)
    for start in (0.0, 0.5 * capacity):
        for result in (solve(panel), S.solve_u3_panel(plate)):
            assert not result.valid and result.ultimate_usage_factor is None


@pytest.mark.parametrize('part', ['stiffener_induced', 'plate_induced'])
def test_negative_infinite_stiffener_ratio_refuses_the_panel(monkeypatch, part):
    original = S._continuous_stiffener_yield_ratios

    def broken(*args, **kwargs):
        found = original(*args, **kwargs)
        return {**found, part: {**found[part], 'ratio': -math.inf}}

    monkeypatch.setattr(S, '_continuous_stiffener_yield_ratios', broken)
    assert not solve(s3(3000, 700, 12, ('T-bar', 300, 11, 100, 14), sx=50, tau=200)).valid


def test_infinite_ratio_is_a_failure_and_no_missing_value():
    assert S._largest_ratio(0.5, math.inf) == math.inf
    assert all(math.isnan(S._largest_ratio(0.5, wrong)) for wrong in (math.nan, None, -math.inf, -1e-3))


def test_missing_stress_of_one_place_refuses_the_panel(monkeypatch):
    '''A check that is not a number was skipped when another one of the same stiffener came first.'''
    panel = s3(3000, 700, 16, ('T-bar', 300, 11, 100, 14), sx=100, p=0.02)
    original = S._continuous_stiffener_yield_ratios
    assert solve(panel).valid and solve(replace(panel, stiffener_boundary='Sniped')).valid
    with monkeypatch.context() as patched:
        patched.setattr(S, '_continuous_stiffener_yield_ratios',
                        lambda panel, gross, stiffener, *args, **kwargs: original(panel, gross, replace(stiffener, inertia_x=math.nan), *args, **kwargs))
        assert not solve(panel).valid
    with monkeypatch.context() as patched:
        patched.setattr(S, '_with_varying_stress', lambda *args: args[2] * math.nan)
        assert not solve(replace(panel, stiffener_boundary='Sniped')).valid
