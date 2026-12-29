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
