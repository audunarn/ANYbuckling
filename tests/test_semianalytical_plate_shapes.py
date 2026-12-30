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


def test_shapes_between_the_extreme_ones_are_solved():
    '''0.628 and then 0.558 were reported, where a mixture between two extreme ones gives 0.64.'''
    values = [usage(long_plate(more))[0] for more in (0.2, 0.3, 0.4, 0.8)]
    assert min(values) > 0.635
    assert np.abs(np.diff(values)).max() < 0.01
