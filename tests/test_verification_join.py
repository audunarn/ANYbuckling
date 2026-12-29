'''
Tripping and plate of sniped stiffeners together (joined 2026-12-29).

The axial force of a sniped stiffener enters at the plate.  Its moment about the centroid bends the flange into tension under compression
and into compression under tension; tripping has it once in every description of the stress.  Expected values: 20-node solid models
(work/fe-tripping, panels 27 to 30), shell models, statics and invariance; never the output of the solver.  MPa, mm, compression positive.
'''
import math
from dataclasses import replace

import numpy as np
import pytest

from anybuckling.semianalytical import solver as S
from test_verification_sa import NU, s3, section, solve


def elastic(panel, **config):
    found = S._stiffener_torsional_buckling(panel, S.S3SolverConfig(**config))
    return math.inf if found is None else found['factor']


# --- the moment of the axial force in the elastic factor -----------------------------------------------------------

@pytest.mark.parametrize('length, spacing, plate, stiffener, loads, lowest', [
    (3000, 800, 20, ('T-bar', 400, 12, 120, 16), dict(sx=100), 15.2),
    (3600, 750, 18, ('Angle', 350, 11, 90, 14), dict(sx=-100, sy=30), 12.5),
    (2400, 700, 20, ('Flatbar', 250, 14, 0, 0), dict(sx=80, sy=40), 16.6),
    (2800, 650, 20, ('L-bulb', 300, 11, 50, 26), dict(sx=100, sy=-50, tau=30), 26.4),
])
def test_sniped_stiffener_does_not_trip_before_the_solid_model(length, spacing, plate, stiffener, loads, lowest):
    '''No tripping mode of the solids below ``lowest``.  The mean stress alone gave 5.45, none, 3.85 and 5.63.

    The high yield stress keeps the search from ending at yield.
    '''
    assert elastic(s3(length, spacing, plate, stiffener, fy=5000, end='Sniped', **loads)) >= lowest


@pytest.mark.parametrize('stiffener', [('Flatbar', 200, 12, 0, 0), ('T-bar', 300, 10, 120, 16), ('L-bulb', 300, 10, 45, 22)])
def test_mean_stress_mode_has_the_moment_of_the_axial_force_once(stiffener):
    '''Mean over the height, with the square of the distance from the plate, of the stress of a bar loaded at the plate mid-plane and bowed by L / 1000.'''
    panel = s3(3000, 800, 12, stiffener, sx=80, end='Sniped')
    whole = section(panel)
    _, hw, tw, bf, tf = stiffener
    heights = 6 + (np.arange(20000) + 0.5) * hw / 20000
    parts = [(heights, np.full(20000, hw * tw / 20000)), (np.array([6 + hw + tf / 2]), np.array([bf * tf]))]
    moment = 80 * whole.area * (whole.z - 3.0)
    stress = lambda z: 80 - moment * (z - whole.z) / whole.inertia
    mean = sum(np.sum(a * z ** 2 * stress(z)) for z, a in parts) / sum(np.sum(a * z ** 2) for z, a in parts)
    got = S._tripping_mean_compression(panel, S.build_section_properties(panel))
    assert got == pytest.approx(max(mean, 0.0), rel=1e-4, abs=1e-9)
    # proportional to the load; pressure is not in it; a continuous stiffener has no such moment
    twice = replace(panel, axial_stress=160.0, pressure=0.05, pressure_side='stiffener')
    assert S._tripping_mean_compression(twice, S.build_section_properties(panel)) == pytest.approx(2 * got, rel=1e-12)
    continuous = replace(panel, stiffener_boundary='Cont')
    assert S._tripping_mean_compression(continuous, S.build_section_properties(panel)) == 80


def test_axial_tension_adds_no_compression_to_the_mean_stress():
    panel = s3(3000, 800, 12, ('T-bar', 300, 10, 120, 16), sx=-80, end='Sniped')
    assert S._tripping_mean_compression(panel, S.build_section_properties(panel)) == 0


def test_coupled_mode_has_the_stress_of_a_bar_loaded_at_the_plate():
    '''Moment of the coupled half-waves without pressure: - N e and the released strain moment, once.'''
    panel = s3(3000, 800, 12, ('T-bar', 300, 10, 120, 16), sx=80, sy=30, end='Sniped')
    model = S._coupled_tripping(panel)
    whole = section(panel)
    moment, _, _ = S._stiffener_moment_field(panel, model.section, 1.5, 0.0, np.linspace(0, 1, 5))
    assert moment == pytest.approx(np.full(5, 1.5 * whole.z * (NU * 30 * whole.plate - 80 * whole.area)), rel=1e-9)
    assert S._coupled_tripping(replace(panel, stiffener_boundary='Cont')) is None


# deep bulb under axial tension with some transverse compression: the moment of the axial force compresses the flange
DEEP_BULB = (4680, 850, 16, ('L-bulb', 630, 11.7, 49, 12))


@pytest.mark.parametrize('loads', [dict(sx=-60, sy=30), dict(sx=-150), dict(sx=100), dict(sy=60)])
def test_no_step_between_no_pressure_and_hardly_any(loads):
    '''The moment of the axial force was counted with pressure only.'''
    panel = s3(*DEEP_BULB, end='Sniped', **loads)
    for side in ('plate', 'stiffener'):
        almost = replace(panel, pressure=1e-9, pressure_side=side)
        assert min(elastic(almost), 50) == pytest.approx(min(elastic(panel), 50), rel=1e-6)
        assert solve(almost).ultimate_usage_factor == pytest.approx(solve(panel).ultimate_usage_factor, rel=1e-5)


def test_pressure_never_raises_the_factor_of_a_sniped_stiffener():
    '''The pressure may be absent, so its moment is no relief.'''
    for loads in (dict(sx=-60, sy=30), dict(sx=100), dict(sx=100, sy=-80)):
        panel = s3(*DEEP_BULB, end='Sniped', **loads)
        for side in ('plate', 'stiffener'):
            values = [min(elastic(replace(panel, pressure=p, pressure_side=side)), 50) for p in (0, 0.02, 0.06, 0.15)]
            assert all(b <= a * (1 + 1e-9) for a, b in zip(values, values[1:]))


@pytest.mark.parametrize('stiffener, sx', [(('L-bulb', 800, 9, 49, 12), 300), (('T-bar', 700, 10, 100, 12), 300), (('Flatbar', 500, 9, 0, 0), 20)])
def test_uneven_transverse_stress_never_raises_the_factor_before_the_plate_buckles(stiffener, sx):
    '''The mode of the even stress is one possible mode, and it sees the mean.'''
    even = s3(4000, 600, 40, stiffener, fy=5000, sx=sx, sy=30, end='Sniped')
    # long simply supported strip under transverse stress: pi^2 E / (12 (1 - nu^2)) (t / s)^2, and 4 times that along it
    strip = math.pi ** 2 * 210000 / (12 * (1 - NU ** 2)) * (40 / 600) ** 2
    assert elastic(even) * (30 + sx / 4) < strip
    values = [elastic(even)]
    for difference in (5, 10, 15):
        values.append(elastic(replace(even, transverse_stress_1=30.0 - difference, transverse_stress_2=30.0 + difference)))
    assert all(b <= a * (1 + 1e-9) for a, b in zip(values, values[1:])), values


@pytest.mark.parametrize('stiffener', [('L-bulb', 630, 11.7, 49, 12), ('T-bar', 700, 10, 100, 12), ('Flatbar', 350, 12, 0, 0)])
def test_axial_tension_at_the_plate_does_not_trip_a_sniped_stiffener(stiffener):
    '''It bends the flange into compression, but the finite elements carried 1.22 times such a load (trip round 2, item 4).'''
    for difference in (0, 5, 10, 15):
        assert elastic(s3(4000, 600, 30, stiffener, fy=5000, sx=-100, sy=30 - difference, sy2=30 + difference, end='Sniped')) == math.inf


# --- values that are not a number ----------------------------------------------------------------------------------

def spoil(value):
    if isinstance(value, dict):
        return {name: spoil(item) if isinstance(item, (float, np.ndarray)) else item for name, item in value.items()}
    if isinstance(value, tuple):
        return tuple(spoil(item) for item in value)
    if isinstance(value, np.ndarray) and value.dtype.kind == 'f':
        value = value.copy()
        value.flat[-1] = math.nan
        return value
    return math.nan if isinstance(value, float) else value


@pytest.fixture
def no_kept_values():
    clear = S._tripping_stresses.cache_clear, S._coupled_tripping.cache_clear
    [item() for item in clear]
    yield
    [item() for item in clear]


@pytest.mark.parametrize('end', ['Cont', 'Sniped'])
@pytest.mark.parametrize('name', [
    '_tripping_matrices', '_plate_rotational_restraint', '_stiffener_moment_field', '_strip_transverse_buckling_force',
    '_tripping_mean_compression', '_tripping_transverse_strain_stress', '_sniped_tripping_relief',
    '_stiffener_torsional_edge_distance', '_tripping_stress_envelope', '_with_varying_stress',
])
def test_number_that_is_none_in_tripping_refuses_the_panel(monkeypatch, no_kept_values, name, end):
    '''Such a value was dropped by max() and min(), ended the search for a root at zero, or passed as "tripped".'''
    if name == '_sniped_tripping_relief' and end == 'Cont':
        pytest.skip('sniped stiffeners only')
    panel = s3(3000, 700, 14, ('Angle', 300, 11, 100, 14), sx=100, sy=10, tau=20, p=0.02, end=end)
    original = getattr(S, name)
    monkeypatch.setattr(S, name, lambda *args, **kwargs: spoil(original(*args, **kwargs)))
    result = solve(panel)
    assert not result.valid and result.ultimate_usage_factor is None
    monkeypatch.undo()
    S._tripping_stresses.cache_clear()
    S._coupled_tripping.cache_clear()
    assert solve(panel).valid


def test_design_usage_of_tripping_that_is_not_a_number_is_refused(monkeypatch):
    '''max(0.8, NaN) is 0.8: the usage factor without the check of tripping.'''
    panel = s3(3000, 700, 14, ('Angle', 300, 11, 100, 14), sx=100, p=0.02)
    config = S.S3SolverConfig()
    assert S._design_yield_usage([('end', panel)], config, 0.87, (0.5, 0.5)) is not None
    monkeypatch.setattr(S, '_design_tripping_usage', lambda *_: math.nan)
    assert S._design_yield_usage([('end', panel)], config, 0.87, (0.5, 0.5)) is None


# --- transverse and shear stress in the check of the plate ---------------------------------------------------------

@pytest.mark.parametrize('stiffener, shape, loads, finite_elements', [
    # one direction alone, then row 3503 with its finite element value
    (('T-bar', 665, 12, 160, 40), (2400, 870, 12, 315), dict(sx=90, sy=10), None),
    (('T-bar', 665, 12, 160, 40), (2400, 870, 12, 315), dict(sx=90, tau=30), None),
    (('T-bar', 665, 12, 160, 40), (2400, 870, 12, 315), dict(sx=90, sy=10, tau=10), 0.921),
])
def test_plate_check_has_the_applied_stresses(monkeypatch, stiffener, shape, loads, finite_elements):
    '''The factor A / A_plate (here 2.4) on the transverse and shear stress belongs to the check of the stiffened panel only.

    "mechanical" also counts the bending of the buckles, which is left out here: the stresses are to be the same.
    '''
    monkeypatch.setattr(S, '_plate_section_ratio', S._plate_yield_ratio)
    length, spacing, plate, fy = shape
    panel = s3(length, spacing, plate, stiffener, fy=fy, end='Sniped', **loads)
    puls, mechanical = (solve(panel, sniped_stress_convention=name) for name in ('puls', 'mechanical'))
    assert puls.diagnostics['sniped_plate']['governs'] and mechanical.diagnostics['sniped_plate']['governs']
    assert puls.ultimate_usage_factor == pytest.approx(mechanical.ultimate_usage_factor, rel=2e-4)
    path = [result.diagnostics['stiffened_panel_path']['capacity_factor'] for result in (puls, mechanical)]
    assert abs(path[0] / path[1] - 1) > 0.01
    if finite_elements:
        assert 0.95 * finite_elements <= puls.ultimate_usage_factor <= 1.10 * finite_elements
