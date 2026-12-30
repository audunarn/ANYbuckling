'''Unstiffened plates: the usage factor does not jump with the choice of the initial deflection. Usage factors times 1.15.'''
from dataclasses import replace

import numpy as np
import pytest

from anybuckling.semianalytical import solver as S


def plate(length, width, thickness, x, y, shear, pressure=0.0):
    return S.U3PanelInput(length, width, thickness, 355.0, *x, *y, shear, pressure, 'Integrated')


def usage(panel):
    result = S.solve_u3_panel(panel, S.S3SolverConfig(include_solver_diagnostics=False))
    assert result.valid
    return 1.15 * result.ultimate_usage_factor, result


def between_two_forms(stress):
    return plate(1400.0, 700.0, 7.0, (110.0, 110.0), (stress, stress), 35.0)


def long_plate(more):
    return plate(3145.359, 646.086, 10.27494, (106.65, 85.71), (34.7 + more, 21.39 + more), 23.655, 0.026)


@pytest.mark.parametrize('stress, expected', [(23.9, 0.9421), (24.0, 0.9425), (24.1, 0.9429)])
def test_a_load_loss_between_two_buckled_forms_is_no_failure(stress, expected):
    '''At 24.0 a shape lies almost exactly between two forms: 2.065 was reported, with lost stability.'''
    value, result = usage(between_two_forms(stress))
    assert value == pytest.approx(expected, abs=2e-4)
    assert result.diagnostics['collapse_state'] == 'first-yield'
    assert result.confidence != 'low'


def test_a_load_loss_of_a_random_plate_is_no_failure():
    '''2.385 was reported (x 1.15), the elastic buckling load.'''
    value, result = usage(S.U3PanelInput(8543.97, 1082.71, 9.45, 275.0, 121.74, 121.74, 0.0, 0.0, 42.64, 0.0, 'Integrated'))
    assert value == pytest.approx(1.15 * 1.2126, rel=5e-3)
    assert result.diagnostics['collapse_state'] == 'first-yield' and result.diagnostics['continuation_stability_loss'] is None


# a / b = sqrt(48): the modes with 6 and 8 half-waves have the same elastic load.
LONG = S.U3PanelInput(800.0 * 48 ** 0.5, 800.0, 10.0, 355.0, 180.0, 180.0, 0.0, 0.0, 0.0, 0.0, 'Integrated')
SHAPES = S._plate_imperfection_shapes


def of_a_mixture(share, monkeypatch, forms=None, plate=LONG):
    '''The result with one initial deflection: share x 6 half-waves + (1 - share) x 8 half-waves.'''
    def shapes(panel, modes, family, amplitude, between=()):
        shape, place = np.zeros(len(modes)), {(mode.m, mode.n): index for index, mode in enumerate(modes)}
        shape[place[6, 1]], shape[place[8, 1]] = share * amplitude, (1 - share) * amplitude
        # The amplitude that the solver gives a pure mode.
        return [shape * float(np.abs(SHAPES(panel, modes, family, amplitude)[0]).max()) / amplitude]
    monkeypatch.setattr(S, '_plate_imperfection_shapes', shapes)
    if forms is not None:
        monkeypatch.setattr(S, '_solve_stable_equilibrium', forms)
    return S.solve_u3_panel(plate, S.S3SolverConfig(include_solver_diagnostics=False))


def test_the_usage_factor_does_not_jump_where_the_buckled_form_changes(monkeypatch):
    '''From 58 % to 67 % the path has a limit point, which was the capacity: 1.48 to 1.0 instead of 0.94.'''
    found = [of_a_mixture(share, monkeypatch) for share in (0.50, 0.56, 0.58, 0.62, 0.67, 0.70)]
    assert [bool(result.diagnostics['changes_of_buckled_form']) for result in found] == [False, False, True, True, True, False]
    values = [result.ultimate_usage_factor for result in found]
    assert np.abs(np.diff(values)).max() < 0.02 and 0.9 < min(values) and max(values) < 0.96
    change, = found[2].diagnostics['changes_of_buckled_form']
    assert 1 / change == pytest.approx(1.479, abs=2e-3)


@pytest.mark.parametrize('form', ['none', 'yields', 'unstable'])
def test_without_another_form_that_holds_the_load_loss_is_the_capacity(monkeypatch, form):
    real = S._solve_stable_equilibrium

    def forms(panel, modes, load, state, config, runtime):
        found, stable, count = real(panel, modes, load, state, config, runtime)
        if load == 0.0:
            return found, stable, count
        if form == 'unstable':
            return state, True, count
        return ([20.0 * value for value in found], True, count) if form == 'yields' else (found, False, count)
    result = of_a_mixture(0.58, monkeypatch, forms)
    if form == 'yields':                                        # far from equilibrium: whatever is found, it does not hold
        assert result.ultimate_usage_factor == pytest.approx(1.479, abs=2e-3)
    assert result.diagnostics['collapse_state'] == 'local-stability-loss'
    assert result.diagnostics['changes_of_buckled_form'] == [] and result.confidence == 'low'


def test_a_form_that_yields_at_once_is_no_way_on(monkeypatch):
    '''Review: the next form is stable, but above the lower yield stress when the plate gets there. 0.98866 without the check of it.'''
    result = of_a_mixture(0.67, monkeypatch, plate=replace(LONG, yield_stress_plate=323.05))
    assert result.diagnostics['collapse_state'] == 'local-stability-loss' and not result.diagnostics['changes_of_buckled_form']
    assert result.ultimate_usage_factor == pytest.approx(0.98965, abs=1e-4)
    landing = result.diagnostics['continuation_stability_loss']['next_form']
    assert landing['found'] and landing['yield_utilization'] >= 1
    # With a little more strength the plate goes on.
    result = of_a_mixture(0.67, monkeypatch, plate=replace(LONG, yield_stress_plate=330.0))
    assert result.diagnostics['collapse_state'] == 'first-yield' and result.diagnostics['changes_of_buckled_form']


def test_the_state_of_a_path_that_ends_right_after_the_change_of_form():
    '''Review: its load and amplitudes were those before the change.'''
    config = S.S3SolverConfig(include_solver_diagnostics=False)
    bare = S.build_u3_ritz_modes(LONG, config, ())
    place = {(mode.m, mode.n): index for index, mode in enumerate(bare)}
    shape = np.zeros(len(bare))
    shape[place[6, 1]], shape[place[8, 1]] = 0.58 * 4.0, 0.42 * 4.0
    runtime = S._runtime_with_plate_imperfection(S._build_ritz_runtime(LONG, bare, config), shape)

    def ratio(state, load):
        return float(S.u3_yield_utilization(LONG, runtime.modes, state, load, config, runtime)['max'])

    def next_form(state, load):
        return S._solve_stable_equilibrium(LONG, runtime.modes, load, state.tolist(), config, runtime)[0]

    def follow(stop):
        return S._follow_load_path(S._LoadPath(runtime, config), [0.0] * len(bare), 0.0, ratio, config.yield_utilization_limit,
                                   S._path_reference(LONG, None, config), stop, next_form)
    change, = follow(None).changes
    found = follow(change * (1 + 0.5 * S.NEXT_FORM_LOAD_STEP))
    assert found.kind == 'passed' and found.changes == pytest.approx((change,), rel=1e-12)
    assert found.load == pytest.approx(change * (1 + S.NEXT_FORM_LOAD_STEP), rel=1e-12)
    assert ratio(found.amplitudes, found.load) < 0.6
    assert S._is_stable_state(runtime, found.amplitudes, found.load)
    # The amplitudes are the equilibrium at that load, not those before the change.
    assert next_form(np.asarray(found.amplitudes), found.load) == pytest.approx(np.asarray(found.amplitudes), abs=1e-6)


def test_a_stiffened_panel_keeps_the_load_loss_as_its_capacity(monkeypatch):
    '''Only the path of a plate without stiffeners gets another form to go on in.'''
    given, real = [], S._follow_load_path
    monkeypatch.setattr(S, '_follow_load_path', lambda *args: given.append(len(args) > 7 and args[7] is not None) or real(*args))
    for boundary in ('Cont', 'Sniped'):
        S.solve_s3_panel(S.S3PanelInput(2000.0, 600.0, 10.0, 'T-bar', boundary, 200.0, 8.0, 100.0, 10.0, 355.0, 355.0, 100.0, 20.0, 20.0, 20.0, 0.0,
                                        'Integrated', pressure_side='plate'))
    assert given and not any(given)
    given.clear()
    S.solve_u3_panel(LONG)
    assert given and all(given)


def test_shapes_between_the_extreme_ones_are_solved():
    '''0.628 and then 0.558 were reported, where a mixture between two extreme ones gives 0.64.'''
    values = [usage(long_plate(more))[0] for more in (0.2, 0.3, 0.4, 0.8)]
    assert min(values) > 0.635
    assert np.abs(np.diff(values)).max() < 0.01


def test_a_quarter_share_can_be_the_worst():
    '''1.0055 with the extreme shapes and the half shares only, so that the plate was close to 1.'''
    value, result = usage(plate(4357.894, 544.141, 13.396, (182.177, 182.177), (102.936, 102.936), 60.708, 0.005))
    assert value == pytest.approx(1.15 * 0.8974, abs=1e-3)


def test_the_shares_between_are_those_that_are_permitted():
    assert S.SHARES_BETWEEN == (0.25, 0.5, 0.75)

    def shares(*weights):
        return sorted((first, one, second, other) for (first, one), (second, other) in S._mixtures_between(weights, S.SHARES_BETWEEN)
                      if other > 0 and (one, first) > (other, second))
    # Two full modes: 3/4 with 1/4 both ways, and halves.
    assert shares(1.0, 1.0) == [(0, 0.75, 1, 0.25), (1, 0.5, 0, 0.5), (1, 0.75, 0, 0.25)]
    assert shares(1.0, 0.75) == shares(1.0, 1.0)
    assert shares(1.0, 0.7499) == [(0, 0.75, 1, 0.25), (1, 0.5, 0, 0.5)]
    assert shares(1.0, 0.5) == shares(1.0, 0.7499) and shares(1.0, 0.4999) == [(0, 0.75, 1, 0.25)] == shares(1.0, 0.25)
    assert shares(1.0, 0.2499) == [] == shares(1.0)
    # Both signs, and shares that add up to 1.
    mixtures = S._mixtures_between((1.0, 0.3), S.SHARES_BETWEEN)
    assert {abs(terms[1][1]) + abs(terms[0][1]) for terms in mixtures} == {1.0}
    assert {terms[0][1] * terms[1][1] > 0 for terms in mixtures} == {True, False}
    assert not S._mixtures_between((1.0, 1.0), ())
