'''Short spans in RP-C201 7.5.2, and the confidence that FlatStru passes on from the semi-analytical solver.'''
import math
from dataclasses import replace

import pytest

from anybuckling import FlatStru, api


def stiffened(spacing, span, stresses=(60, 30, 5), pressure=0.02):
    sx, sy, tau = stresses
    panel = FlatStru('Flat plate, stiffened')
    panel.set_material(355, 210000, 1.15, 0.3)
    panel.set_plate_geometry(spacing, 12, span)
    panel.set_stiffener(200, 8, 100, 10, 'T')
    panel.set_stresses(pressure, sx, sx, sy, sy, tau)
    panel.set_buckling_parameters(stiffener_support='Continuous', pressure_side='both sides')
    return panel


@pytest.mark.parametrize('stresses', [(60, 30, 5), (60, 0, 0), (0, 30, 0), (0, 0, 5), (-20, -10, 0)])
@pytest.mark.parametrize('ratio', [2.0, math.nextafter(2.0, 0), 2 - 1e-9, 2 + 1e-9, 2.5, 20.0])
def test_a_span_of_half_the_spacing_and_less_is_calculated(ratio, stresses):
    '''c = 2 - s / l of (7.41) is zero or negative there. It is only used for beta of (7.35), which is 1.0 for s > l.'''
    result = stiffened(700, 700 / ratio, stresses).get_buckling_results()['Stiffener']
    beside = stiffened(700, 700 / (1.99 if ratio < 2.4 else ratio * 1.001), stresses).get_buckling_results()['Stiffener'] if min(stresses) > 0 else {}
    assert set(result) == {'Overpressure plate side', 'Overpressure stiffener side', 'Resistance between stiffeners', 'Shear capacity'}
    assert all(math.isfinite(value) and value >= 0 for value in result.values()) and max(result.values()) > 0
    for name, value in beside.items():
        if isinstance(value, float):
            assert result[name] == pytest.approx(value, rel=0.03)


def solve(monkeypatch, first, second, pressure=0.02, refused=False):
    '''The API result when the solve with fy has the confidence first, and the one with fy / gamma_M has second.'''
    solver = api._semi_analytical
    whole = solver.solve_s3_panel

    def marked(panel, *args, **kwargs):
        nominal = panel.yield_stress_plate == pytest.approx(355)
        if refused and not nominal:
            raise ValueError('no solution')
        confidence, reasons = first if nominal else second
        return replace(whole(panel, *args, **kwargs), confidence=confidence, confidence_reasons=list(reasons))

    monkeypatch.setattr(solver, 'solve_s3_panel', marked)
    panel = stiffened(700, 3000, pressure=pressure)
    panel.set_buckling_parameters(calculation_method='SemiAnalytical S3/U3', stiffener_support='Continuous')
    return panel.get_buckling_results()


def test_the_lowest_confidence_and_all_reasons_are_passed_on(monkeypatch):
    result = solve(monkeypatch, ('high', ['a', 'b']), ('low', ['b', 'c']))
    assert result['valid prediction'] == 1
    assert (result['confidence'], result['confidence reasons']) == ('low', ['a', 'b', 'fy/gamma_M:c'])
    result = solve(monkeypatch, ('medium', ['a']), ('high', []))
    assert (result['confidence'], result['confidence reasons']) == ('medium', ['a'])


def test_the_second_solve_counts_only_when_it_is_made(monkeypatch):
    result = solve(monkeypatch, ('high', ['a']), ('low', ['c']), pressure=0)
    assert (result['confidence'], result['confidence reasons']) == ('high', ['a'])


def test_a_refused_second_solve_has_low_confidence(monkeypatch):
    result = solve(monkeypatch, ('high', ['a']), (), refused=True)
    assert result['valid prediction'] == 0 and result['confidence'] == 'low'
    assert result['confidence reasons'] == ['a', 'fy/gamma_M:refused:no solution']


def test_an_error_in_the_solver_is_a_reason(monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError('broken')

    monkeypatch.setattr(api._semi_analytical, 'solve_anystructure_panel', broken)
    result = solve(monkeypatch, ('high', []), ('high', []))
    assert (result['confidence'], result['confidence reasons'], result['error']) == ('low', ['solver-error'], 'broken')
