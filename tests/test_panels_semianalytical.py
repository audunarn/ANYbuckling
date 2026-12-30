'''The semi-analytical method for a panel of a larger structure (anybuckling.panels, method=SEMI_ANALYTICAL).'''
import math
from dataclasses import replace
from types import SimpleNamespace

import pytest

from anybuckling import FlatStru
from anybuckling import _panels_semianalytical as route
from anybuckling import panels
from anybuckling.panels import (PLATE_YIELD, RP_C201, SEMI_ANALYTICAL, SEMI_ANALYTICAL_EDITION, EdgeStiffener, Panel, PanelInputError, PanelLoad,
                                StiffenerSection, check_panel, check_panels, panel_refusals)

TEE = StiffenerSection('T', 0.200, 0.008, 0.100, 0.010)
ON, ENDS = (True, True), (False, False)
LOAD = PanelLoad(80e6, 10e6, 5e6, 0.02e6)


def stiffener(section=TEE, other_width=0.7, continues=ON, face='front'):
    return EdgeStiffener(section, other_width, continues, face)


def panel(length=3.0, width=0.7, thickness=0.012, ends=('girder', 'girder'), sides=None, fy=355e6):
    return Panel(length, width, thickness, ends, (stiffener(), stiffener()) if sides is None else sides, 210e9, 0.3, fy)


def flat(end=None, side='plate side', **stresses):
    made = FlatStru('Flat plate, stiffened' if end else 'Flat plate, unstiffened')
    made.set_material(mat_yield=355, emodule=210000, material_factor=1.15, poisson=0.3)
    made.set_plate_geometry(spacing=700, thickness=12, span=3000)
    made.set_stresses(**stresses)
    if end:
        made.set_stiffener(200, 8, 100, 10, 'T')
        made.set_puls_parameters(stiffener_end=end)
        made.set_buckling_parameters(calculation_method=SEMI_ANALYTICAL, buckling_acceptance='ultimate', pressure_side=side)
    else:
        made.set_buckling_parameters(calculation_method=SEMI_ANALYTICAL, buckling_acceptance='ultimate')
    return made.get_buckling_results()


@pytest.fixture
def solves(monkeypatch):
    '''Every input of the solver, which answers at once: solves.answer(input) is the usage factor, or (what differs from a valid result).'''
    calls = SimpleNamespace(inputs=[], answer=lambda case: 0.5)

    def solve(case, config):
        calls.inputs.append(case)
        answer = calls.answer(case)
        given = answer if isinstance(answer, dict) else dict(ultimate_usage_factor=answer)
        return SimpleNamespace(**{**dict(valid=True, invalid_reason=None, ultimate_usage_factor=0.5, confidence='medium', confidence_reasons=[],
                                         diagnostics={'collapse_state': 'major-yield'}), **given})
    monkeypatch.setattr(route, 'solve_s3_panel', solve)
    monkeypatch.setattr(route, 'solve_u3_panel', solve)
    return calls


def check(made, load=LOAD, **options):
    result, = check_panel(made, [load], method=SEMI_ANALYTICAL, **options)
    return result


@pytest.mark.parametrize('made, ends, face_side', [
    (panel(), ('Continuous',), 'plate side'),
    (panel(sides=(stiffener(continues=ENDS, face='back'),) * 2), ('Continuous', 'Sniped'), 'stiffener side')])
def test_a_stiffened_panel_is_that_of_flatstru(made, ends, face_side):
    result = check(made)
    results = [flat(end, face_side, pressure=0.02, sigma_x1=80, sigma_x2=80, sigma_y1=10, sigma_y2=10, tau_xy=5) for end in ends]
    # FlatStru makes metres of the mm and back, which can move the last digits.
    assert result.uf == pytest.approx(max(max(one['ultimate UF'], one['plate lateral pressure UF']) for one in results), rel=1e-6)
    assert result.checks[PLATE_YIELD] == pytest.approx(results[0]['plate lateral pressure UF'], rel=1e-9)
    assert result.method == SEMI_ANALYTICAL and result.edition == SEMI_ANALYTICAL_EDITION
    assert result.governing in result.checks and result.checks[result.governing] == result.uf
    assert not result.warnings and result.not_checked == ('the girder itself',)


def test_a_plate_without_stiffeners_is_that_of_flatstru():
    result = check(panel(sides=('girder', 'plate')), PanelLoad((70e6, 0.0, -20e6), (15e6, 10e6, 0.0), 5e6, 0.02e6))
    # Both stresses vary, so that the sign of the shear counts: the worse one governs.
    expected = max((flat(pressure=0.02, sigma_x1=80, sigma_x2=60, sigma_y1=10, sigma_y2=20, tau_xy=shear) for shear in (5, -5)),
                   key=lambda one: one['ultimate UF'])
    assert result.checks['Plate: yield while it buckles'] == pytest.approx(expected['ultimate UF'], rel=1e-6)
    assert result.checks[PLATE_YIELD] == pytest.approx(expected['plate lateral pressure UF'], rel=1e-9)


def test_rp_c201_stays_the_default():
    made = panel(sides=(stiffener(continues=ENDS), 'plate'))
    default, chosen = (check_panel(made, [LOAD], **options)[0] for options in ({}, {'method': RP_C201}))
    assert default == chosen and default.method == RP_C201 and default.edition == panels.EDITION


@pytest.mark.parametrize('along, load', [
    (True, PanelLoad((80e6, 20e6, 10e6), (10e6, 6e6, 4e6), (5e6, -2e6, 1e6), (0.02e6, 0.004e6, 0.0), 0.001e6)),
    (False, PanelLoad((10e6, 4e6, 6e6), (80e6, 10e6, 20e6), (5e6, 1e6, -2e6), (0.02e6, 0.0, 0.004e6), 0.001e6))])
def test_every_end_of_a_varying_load_is_solved(solves, along, load):
    edges = (stiffener(other_width=0.7), 'plate')
    made = panel() if along else Panel(0.9, 0.9, 0.012, edges, ('girder', 'girder'), 210e9, 0.3, 355e6)
    assert check(made, load).status == 'calculated'
    found = {(case.axial_stress, case.transverse_stress_1, case.transverse_stress_2, case.pressure) for case in solves.inputs}
    assert {tuple(round(value, 9) for value in one) for one in found} == {
        (x, y1, y2, p) for x in (95, 65) for y1, y2 in ((9, 15), (5, 11)) for p in (0.023, 0.017)}
    assert {round(case.shear_stress, 9) for case in solves.inputs} == {6.5}
    assert {round(case.yield_stress_plate, 6) for case in solves.inputs} == {355, round(355 / 1.15, 6)}


@pytest.mark.parametrize('uf, places', [(0.7, 4), (0.75, 25), (0.95, 4)])
def test_a_panel_that_just_passes_is_solved_between_the_ends_too(solves, uf, places):
    '''The result of the solver jumps: 7 % higher inside a panel than at its ends has been seen. gamma_M is in the usage factor.'''
    solves.answer = lambda case: uf
    load = PanelLoad((80e6, 20e6, 10e6), (10e6, 6e6, 4e6), 5e6)
    result = check(panel(), load)
    assert len(solves.inputs) == places and result.passed == (uf < 0.9)
    assert any('little to spare' in text for text in result.warnings) == (uf == 0.75)
    if places == 25:
        solves.answer = lambda case: 0.9 if case.axial_stress == 80 and case.transverse_stress_1 == 6 else 0.75
        result = check(panel(), load)
        assert result.uf == 0.9 * 1.15 and result.inputs['sigma_x1'] == 80e6 and not result.passed and not result.warnings


def test_the_side_of_the_pressure_in_the_result(solves):
    '''The method takes the worse side of a continuous stiffener itself, so that the result does not name one.'''
    load = PanelLoad(80e6, pressure=-20e3)
    assert check(panel(), load).inputs['pressure_side'] == 'both sides'
    solves.answer = lambda case: 0.6 if case.stiffener_boundary == 'Sniped' else 0.5
    result = check(panel(sides=(stiffener(continues=ENDS),) * 2), load)
    assert result.inputs['stiffener_support'] == 'Sniped' and result.inputs['pressure_side'] == 'stiffener side'


def test_a_place_inside_that_fails_is_found():
    made = Panel(1.4, 0.7, 0.007, ('girder', 'girder'), ('plate', 'plate'), 210e9, 0.3, 355e6)
    result = check(made, PanelLoad(127e6, (18.14e6, 0, 36.28e6), 27.21e6))
    assert result.uf == pytest.approx(1.022491, abs=1e-5) and not result.passed


@pytest.mark.parametrize('gamma_M, axial, uf', [(1.15, 112.86e6, 1.006027), (1.5, 75.56e6, 1.006000)])
def test_tripping_with_the_pressure_times_gamma_M_counts(gamma_M, axial, uf):
    '''A lower yield stress does not make the stiffener trip earlier, so that the check with fy / gamma_M is not enough.'''
    made = Panel(3.0, 0.6, 0.018, ('girder', 'girder'), (stiffener(StiffenerSection('FB', 0.300, 0.008), 0.6),) * 2, 210e9, 0.3, 690e6)
    result = check(made, PanelLoad(axial, pressure=50e3), gamma_M=gamma_M)
    assert result.uf == pytest.approx(uf, abs=1e-5) and not result.passed and result.governing == route.TRIPPING


def test_a_very_small_compression_stays_where_it_was_needed(solves):
    solves.answer = lambda case: 0.8 if case.transverse_stress_1 < 0 else 0.1
    made = Panel(0.7, 0.7, 0.009, ('girder', 'girder'), ('plate', 'plate'), 210e9, 0.3, 355e6)
    result = check(made, PanelLoad(sigma_y=(-50e6, 0, 100e6), pressure=-20e3))
    assert result.inputs['sigma_y1'] == -100e6 and result.inputs['sigma_x1'] == result.inputs['sigma_x2'] == 0
    assert result.inputs['pressure_side'] == ''


def test_the_highest_solve_governs_and_is_reported(solves):
    solves.answer = lambda case: 0.7 if case.axial_stress < 70 and case.yield_stress_plate == 355 else 0.6
    result = check(panel(), PanelLoad((80e6, 40e6, 0), 10e6, 5e6))
    assert result.uf == 0.7 * 1.15 and result.inputs['sigma_x1'] == 60e6 and result.inputs['pressure_side'] == ''
    assert not any(case.pressure for case in solves.inputs) and len(solves.inputs) == 2    # without pressure one yield stress is enough


def test_a_pressure_that_changes_sign_acts_on_both_sides(solves):
    check(panel(sides=(stiffener(continues=ENDS),) * 2), PanelLoad(80e6, 10e6, 5e6, (0.01e6, 0.06e6, 0.0)))
    sniped = {(case.pressure_side, round(case.pressure, 9)) for case in solves.inputs if case.stiffener_boundary == 'Sniped'}
    assert sniped == {('plate', 0.04), ('plate', 0), ('stiffener', 0.02), ('stiffener', 0)}
    assert {case.pressure_side for case in solves.inputs if case.stiffener_boundary == 'Cont'} == {'both'}


def test_a_stiffener_that_ends_is_solved_with_both_spacings(solves):
    check(panel(sides=(stiffener(continues=ENDS, other_width=0.5), 'plate')))
    assert {(case.stiffener_boundary, round(case.stiffener_spacing, 6)) for case in solves.inputs} == {('Cont', 700), ('Sniped', 700), ('Sniped', 600)}


def test_equal_solves_are_done_once(solves):
    check_panel(panel(), [LOAD, LOAD], method=SEMI_ANALYTICAL)
    assert len(solves.inputs) == len(set(solves.inputs)) == 2


@pytest.mark.parametrize('sides', [None, ('plate', 'plate'), (stiffener(continues=ENDS), 'plate')])
@pytest.mark.parametrize('pressure', [20e3, 0.0])
def test_round_off_in_a_load_costs_no_solves(solves, sides, pressure):
    '''Stresses and pressures of a finite element model that do not vary have changes in about the 16th digit.'''
    made, tiny = panel(sides=sides), 1e-12
    check(made, PanelLoad(80e6, 10e6, 5e6, pressure))
    number = len(solves.inputs)
    solves.inputs.clear()
    result = check(made, PanelLoad((80e6, 1e-7, -1e-8), (10e6, -1e-7, 1e-7), (5e6, 1e-8, 0), (pressure, tiny, -tiny), tiny))
    assert len(solves.inputs) == number and result.inputs['sigma_x1'] == result.inputs['sigma_x2'] == 80e6


def test_loads_that_are_the_same_but_for_round_off_are_solved_once(solves):
    one = PanelLoad((80e6, 20e6, 0), 10e6, 5e6, 20e3)
    other = PanelLoad(*(tuple(value * (1 + 3e-16) for value in getattr(one, name)) for name in ('sigma_x', 'sigma_y', 'tau_xy', 'pressure')))
    assert one != other
    check_panel(panel(), [one], method=SEMI_ANALYTICAL)
    number = len(solves.inputs)
    solves.inputs.clear()
    check_panel(panel(), [one, other], method=SEMI_ANALYTICAL)
    assert len(solves.inputs) == number


def test_a_result_does_not_depend_on_the_loads_before_it():
    '''A stress that varies has a limit of its own for the length of the stiffener; 6e-5 Pa in 11 MPa is none.'''
    made = panel(sides=(stiffener(StiffenerSection('T', 0.018, 0.006, 0.040, 0.008)),) * 2)
    uniform, varying = PanelLoad(20e6, 11e6), PanelLoad(20e6, (11e6, 6e-5, 0))
    alone, = check_panel(made, [varying], method=SEMI_ANALYTICAL)
    assert [alone] * 2 == [replace(one, inputs=alone.inputs) for one in check_panel(made, [uniform, varying], method=SEMI_ANALYTICAL)]


def test_a_pressure_below_the_least_one_is_none(solves):
    check(panel(), PanelLoad(20e6, 11e6, pressure=(0, 1.5e-6, 0)))
    assert {case.pressure for case in solves.inputs} == {0}


def test_poisson_s_ratio_is_not_rounded(solves):
    made = Panel(3, 0.7, 0.012, ('girder', 'girder'), ('girder', 'girder'), 210e9, 0.4999999999999, 355e6)
    assert check(made).status == 'calculated' and solves.inputs[-1].poisson_ratio == 0.4999999999999


def test_every_way_of_failure_that_was_found_is_in_the_checks(solves, monkeypatch):
    '''Also those of a load for which another one gives a higher usage factor.'''
    monkeypatch.setattr(route, '_design_tripping_usage', lambda *_: 0.9 / 1.15)
    solves.answer = lambda case: dict(ultimate_usage_factor=0.5 if case.yield_stress_plate == 355 else 0.6, diagnostics={
        'collapse_state': 'global-stability-loss' if case.yield_stress_plate == 355 else 'major-yield'})
    result = check(panel(), PanelLoad(80e6, pressure=20e3))
    assert {result.checks[route.STATES[state]] for state in ('global-stability-loss', 'major-yield')} == {0.5 * 1.15, 0.6}
    assert result.governing == route.TRIPPING and result.uf == result.checks[route.TRIPPING] == pytest.approx(0.9)


@pytest.mark.parametrize('sides, ends', [(None, False), ((stiffener(continues=ENDS),) * 2, True), (('plate', 'plate'), False)])
def test_the_reading_for_a_stiffener_that_ends_is_there_only_if_one_ends(solves, sides, ends):
    assert ('stresses at a stiffener that ends' in check(panel(sides=sides)).readings) == ends


def test_a_small_real_variation_is_still_solved(solves):
    check(panel(), PanelLoad((80e6, 1.0, 0), 10e6, 5e6))
    assert {case.axial_stress for case in solves.inputs} == {80 + 0.5e-6, 80 - 0.5e-6}


def test_each_method_has_its_own_limits_for_slender_stiffeners():
    slender = panel(sides=(stiffener(StiffenerSection('T', 0.400, 0.009, 0.120, 0.010)),) * 2)
    assert [item.code for item in panel_refusals(slender)] == ['stiffener-too-slender']
    assert panel_refusals(slender, SEMI_ANALYTICAL) == ()
    beyond = panel(sides=(stiffener(StiffenerSection('T', 0.600, 0.003, 0.150, 0.010)),) * 2)
    refused, = panel_refusals(beyond, SEMI_ANALYTICAL)
    assert refused.code == 'outside-semi-analytical-method' and 'too slender' in refused.text
    result = check(beyond)
    assert result.status == 'refused' and result.uf is None and not result.passed and result.method == SEMI_ANALYTICAL


@pytest.mark.parametrize('made', [panel(sides=('free', 'plate')), panel(thickness=0.2, sides=('plate', 'plate')),
                                  panel(ends=('free', 'free')), panel(1.0, 0.9, sides=(stiffener(other_width=1.5), 'plate'))])
def test_the_structure_is_refused_with_both_methods(made):
    assert panel_refusals(made) and panel_refusals(made) == panel_refusals(made, SEMI_ANALYTICAL)


def test_a_solve_without_a_result_refuses_the_panel(solves):
    solves.answer = lambda case: dict(valid=False, invalid_reason='non-convergence') if case.axial_stress < 70 else 0.6
    result = check(panel(), PanelLoad((80e6, 40e6, 0), 10e6, 5e6))
    assert result.status == 'refused' and result.uf is None and [item.code for item in result.refusals] == ['no-result']
    assert 'did not converge' in result.refusals[0].text and result.method == SEMI_ANALYTICAL


@pytest.mark.parametrize('uf', [math.nan, -1.0, None])
def test_an_invalid_number_refuses_the_panel(solves, uf):
    solves.answer = lambda case: uf
    assert check(panel()).status == 'refused'


def test_too_much_pressure_alone_is_no_resistance():
    result = check(panel(), PanelLoad(80e6, 10e6, 5e6, 0.4e6))
    assert result.status == 'calculated' and result.uf == math.inf and result.governing == route.PRESSURE_ALONE and not result.passed


def test_a_load_that_never_collapses_has_no_result(solves):
    '''The solver leaves its range before it applies its own caps, so that the end of the range is no bound of the usage factor.'''
    solves.answer = lambda case: dict(valid=False, invalid_reason='no-collapse-within-load-range', diagnostics={'max_load_factor': 100.0})
    result = check(panel(), PanelLoad(1e3))
    assert result.status == 'refused' and result.uf is None and 'did not fail' in result.refusals[0].text


def test_the_sign_of_the_shear_counts_where_both_stresses_vary():
    '''Mirrored, such a plate is another one: the shear with one sign passes and with the other it does not.'''
    made = Panel(0.7, 0.7, 0.009, ('girder', 'girder'), ('plate', 'plate'), 210e9, 0.3, 355e6)
    x, y = (65.1e6, 0, 173.6e6), (65.1e6, 173.6e6, 0)
    one, other = (check(made, PanelLoad(x, y, shear)) for shear in (-54.25e6, 54.25e6))
    assert one.uf == other.uf == pytest.approx(1.008414, abs=1e-5) and not one.passed
    assert {one.inputs['tau_xy'], other.inputs['tau_xy']} == {-54.25e6}


def test_one_sign_of_the_shear_is_enough_where_a_mirrored_panel_is_the_same(solves):
    check(panel(sides=('plate', 'plate')), PanelLoad((50e6, 0, 20e6), 10e6, -5e6))
    check(panel(), PanelLoad((50e6, 0, 20e6), (10e6, 5e6, 0), -5e6))
    assert {round(case.shear_stress, 9) for case in solves.inputs} == {5}
    solves.inputs.clear()
    check(panel(sides=('plate', 'plate')), PanelLoad((50e6, 0, 20e6), (10e6, 5e6, 0), (-5e6, 2e6, 0)))
    assert {round(case.shear_stress, 9) for case in solves.inputs} == {6, -6}


@pytest.mark.parametrize('sides', [None, ('plate', 'plate')])
@pytest.mark.parametrize('stress', [(0, 5e-324, 0), 5e-324, 1e-3, 0.0, (0, 1e-3, 1e-3)])
def test_the_pressure_is_checked_whatever_is_left_of_the_stresses(sides, stress):
    made = panel(sides=sides)
    result = check(made, PanelLoad(sigma_x=stress, pressure=0.1e6))
    assert result.status == 'calculated' and result.governing == PLATE_YIELD and 0.1 < result.uf < 1
    assert not check(made, PanelLoad(sigma_x=stress, pressure=0.4e6)).passed


@pytest.mark.parametrize('made', [panel(ends=('free', 'girder'), sides=('plate', 'plate')), panel(ends=('girder', 'free')),
                                  panel(ends=('free', 'girder'), sides=(stiffener(continues=(False, True)), 'plate'))])
def test_a_free_edge_is_not_covered(made):
    assert panel_refusals(made) == ()
    refused, = panel_refusals(made, SEMI_ANALYTICAL)
    assert refused.code == 'free-edge'
    result = check(made, PanelLoad(sigma_y=30e6))
    assert result.status == 'refused' and result.uf is None


def test_without_stress_in_the_plane_the_pressure_is_still_checked():
    assert check(panel(), PanelLoad()).uf < 1e-4
    result = check(panel(), PanelLoad(pressure=0.1e6))
    assert result.governing == PLATE_YIELD and 0.1 < result.uf < 1
    assert check(panel(), PanelLoad(pressure=0.4e6)).uf == math.inf


def test_low_confidence_is_a_warning(solves):
    solves.answer = lambda case: dict(confidence='low', diagnostics={
        'collapse_state': 'global-stability-loss', 'confidence_downgrades': ['continuation-lost-stability']} if case.axial_stress < 70 else {
        'collapse_state': 'major-yield'})
    result = check(panel(), PanelLoad((80e6, 40e6, 0), 10e6, 5e6))
    assert result.passed and any('unstable before it yields' in text for text in result.warnings)


@pytest.mark.parametrize('uf, status', [(0.5, 'refused'), (1.2, 'calculated')])
def test_a_panel_does_not_pass_where_the_solver_can_be_far_unsafe(solves, uf, status):
    doubt = 'pressure-above-plastic-capacity-of-plate:collapse-may-be-far-unconservative'
    solves.answer = lambda case: dict(ultimate_usage_factor=uf, confidence='low',
                                      diagnostics={'collapse_state': 'plate-under-pressure', 'confidence_downgrades': [doubt]})
    result = check(panel())
    assert result.status == status and not result.passed


@pytest.mark.parametrize('options', [dict(method='PULS'), dict(method=None), dict(method=SEMI_ANALYTICAL, torsional_buckling_beta='eq. 7.35 (stocky plates)')])
def test_wrong_choices(options):
    with pytest.raises(PanelInputError):
        check_panel(panel(), [LOAD], **options)


def test_many_panels_with_the_method(solves):
    results = check_panels([panel(), panel(thickness=0.010)], [[LOAD], [LOAD, replace(LOAD, sigma_x=90e6)]], method=SEMI_ANALYTICAL)
    assert [[one.method for one in own] for own in results] == [[SEMI_ANALYTICAL], [SEMI_ANALYTICAL] * 2]
