'''Unstiffened plates: the usage factor does not jump with the choice of the initial deflection. Usage factors times 1.15.'''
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


def of_a_mixture(share, monkeypatch, forms=None):
    '''The result with one initial deflection: share x 6 half-waves + (1 - share) x 8 half-waves.'''
    def shapes(panel, modes, family, amplitude, between=()):
        shape, place = np.zeros(len(modes)), {(mode.m, mode.n): index for index, mode in enumerate(modes)}
        shape[place[6, 1]], shape[place[8, 1]] = share * amplitude, (1 - share) * amplitude
        # The amplitude that the solver gives a pure mode.
        return [shape * float(np.abs(SHAPES(panel, modes, family, amplitude)[0]).max()) / amplitude]
    monkeypatch.setattr(S, '_plate_imperfection_shapes', shapes)
    if forms is not None:
        monkeypatch.setattr(S, '_solve_stable_equilibrium', forms)
    return S.solve_u3_panel(LONG, S.S3SolverConfig(include_solver_diagnostics=False))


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
