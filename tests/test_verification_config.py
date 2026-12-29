'''
Settings that are not usable numbers, and ratios that are missing or not a number (S3 and U3).

A comparison with NaN is false and max(1, NaN) is 1, so such a value could pass a check that it should fail.
'''
import math
from dataclasses import fields, replace

import numpy as np
import pytest

from anybuckling.semianalytical import solver as S
from test_verification_sa import optimiser_panel, s3, solve, u3

SETTINGS = [item for item in fields(S.S3SolverConfig) if item.type != 'str']


@pytest.mark.parametrize('name', [item.name for item in SETTINGS])
def test_every_numerical_setting_refuses_what_is_not_a_usable_number(name):
    kind = next(item.type for item in SETTINGS if item.name == name)
    wrong = ['1', object(), complex(1), math.nan]
    if kind == 'bool':
        wrong += [None, 2]
    elif kind.startswith('tuple'):
        good = getattr(S.S3SolverConfig(), name)
        wrong += [None, (), 1, 'abc', (*good, math.nan), (*good, math.inf), (*good, -1), (*good, '1'), (*good, None), (*good, True)]
        wrong += [(0, 1), (1, 1, 2), (1.5,)] if 'int' in kind else [(0.5, 1.2)]
    else:
        wrong += [math.inf, -math.inf, -1, True] + [None] * ('None' not in kind) + [1.5] * (kind == 'int')
        if name not in S.ZERO_CONFIG_FIELDS:
            wrong += [0, 0.0]
    for value in wrong:
        with pytest.raises(ValueError, match=name):
            S.S3SolverConfig(**{name: value})


def test_usable_settings_are_kept():
    config = S.S3SolverConfig()
    for item in SETTINGS:
        if item.name not in S.UNUSED_CONFIG_FIELDS:
            assert S.S3SolverConfig(**{item.name: getattr(config, item.name)}) == config
    for name in S.ZERO_CONFIG_FIELDS - S.UNUSED_CONFIG_FIELDS:
        assert getattr(S.S3SolverConfig(**{name: 0}), name) == 0
    assert S.S3SolverConfig(longitudinal_modes=[1, 2]).longitudinal_modes == (1, 2)
    assert S.S3SolverConfig(max_load_factor=np.float64(50)).max_load_factor == 50
    with pytest.raises(ValueError, match='max_load_factor'):
        replace(config, max_load_factor=math.nan)


def test_nan_setting_no_longer_hides_a_failing_panel():
    '''The panel fails.  With NaN as the yield limit or the restraint it was called valid, or no error named the setting.'''
    assert solve(s3(3000, 700, 14, ('T-bar', 300, 11, 100, 14), sx=400)).ultimate_usage_factor > 1
    for name in ('yield_utilization_limit', 'torsional_restraint_factor', 'web_shear_interaction_exponent', 'max_load_factor'):
        with pytest.raises(ValueError, match=name):
            S.S3SolverConfig(**{name: math.nan})


@pytest.mark.parametrize('missing', [math.nan, None])
def test_missing_ratio_is_not_dropped(missing):
    assert math.isnan(S._largest_ratio(0.5, missing)) and math.isnan(S._largest_ratio(missing, 0.5))
    assert S._largest_ratio(0.5, 0.7) == 0.7
    kept = S._usable_factor_rows([{'factor': 2.0}, {'factor': missing}, {'factor': math.inf}, {'factor': -1.0}])
    # an infinite or negative one tells as little as a missing one: a panel without that mode has no such row
    assert [row['factor'] for row in kept] == [2.0] + 3 * [S.UNDETERMINED_FACTOR]


@pytest.mark.parametrize('part', ['stiffener', 'plate'])
def test_yield_ratio_that_is_not_a_number_refuses_the_panel(monkeypatch, part):
    panel = s3(3000, 700, 14, ('T-bar', 300, 11, 100, 14), sx=100, p=0.02)
    assert solve(panel).valid
    if part == 'plate':
        monkeypatch.setattr(S, '_plate_yield_ratio', lambda *args, **kwargs: math.nan)
    else:
        original = S._continuous_stiffener_yield_ratios

        def broken(*args, **kwargs):
            found = original(*args, **kwargs)
            return {**found, 'plate_induced': {**found['plate_induced'], 'ratio': math.nan}}

        monkeypatch.setattr(S, '_continuous_stiffener_yield_ratios', broken)
    result = solve(panel)
    assert not result.valid and result.ultimate_usage_factor is None


def test_elastic_factor_that_is_not_a_number_refuses_the_panel(monkeypatch):
    panel = s3(3000, 700, 14, ('T-bar', 300, 11, 100, 14), sx=100)
    original = S._stiffener_torsional_buckling
    monkeypatch.setattr(S, '_stiffener_torsional_buckling', lambda *args: {**original(*args), 'factor': math.nan})
    result = solve(panel)
    assert not result.valid and result.invalid_reason == 'undetermined-buckling-factor'


def test_u3_elastic_factor_that_is_not_a_number_refuses_the_plate(monkeypatch):
    panel = u3(3000, 700, 14, sx=100, tau=20)
    assert S.solve_u3_panel(panel, S.S3SolverConfig()).valid
    original = S.elastic_u3_buckling_factors
    monkeypatch.setattr(S, 'elastic_u3_buckling_factors', lambda *args: {**original(*args), 'critical_factor': S.UNDETERMINED_FACTOR})
    result = S.solve_u3_panel(panel, S.S3SolverConfig())
    assert not result.valid and result.invalid_reason == 'undetermined-buckling-factor'


@pytest.mark.parametrize('name', ['_stress_load_factor', '_lat_load_factor'])
def test_load_factor_that_is_not_a_number_is_not_taken_as_one(name):
    flat = optimiser_panel(-190, 0.16)._FlatStructure
    assert S.predict_anystructure_uf([flat, None], 160.0)[2] == 1
    setattr(flat, name, math.nan)
    assert S.predict_anystructure_uf([flat, None], 160.0)[2] == 0


# --- number of half-waves ------------------------------------------------------------------------------------------

def test_bar_of_almost_no_height_is_refused():
    '''6000 mm with a web of 1 mm needed 9000 half-waves, all in one matrix where the stress varies along the span.'''
    even, varying = dict(sx=1), (dict(sx=1, p=1e-5), dict(sx=1, sy2=1))
    for height, loads in [(1e-6, even), (2.3, even), (1.0, varying[0]), (39.9, varying[0]), (39.9, varying[1])]:
        result = solve(s3(6000, 700, 14, ('Flatbar', height, 12, 0, 0), **loads))
        assert not result.valid and result.invalid_reason == 'slenderness'
    for height, loads in [(2.5, even), (40.1, varying[0]), (40.1, varying[1])]:
        reasons = S.collect_s3_validation_reasons(s3(6000, 700, 14, ('Flatbar', height, 12, 0, 0), **loads), S.S3SolverConfig())
        assert 'slenderness' not in reasons


# --- diagnostics of sniped stiffeners ------------------------------------------------------------------------------

@pytest.mark.parametrize('loads', [dict(sx=150), dict(sx=-150, p=0.03), dict(sx=60, sy=80, sy2=-60, tau=50, p=0.05), dict(sx=20, p=0.04),
                                   dict(sx=-20, sy=-100, tau=20)])
def test_stress_of_a_sniped_stiffener_belongs_to_the_governing_ratio(loads):
    for stiffener in (('T-bar', 300, 11, 100, 14), ('Flatbar', 180, 14, 0, 0)):
        panel = s3(3000, 700, 14, stiffener, end='Sniped', **loads)
        info = solve(panel, sniped_stress_convention='mechanical').diagnostics
        # where the plate between the stiffeners governs, the stiffener is in the path of the stiffened panel
        state = info.get('stiffened_panel_path', info)['final_yield_utilization']
        for side in ('stiffener_induced', 'plate_induced'):
            stress = state[side + '_stress']
            assert stress['ratio'] == state[side]
            assert abs(stress['stress']) / stress['limit'] == pytest.approx(state[side], rel=1e-9)
