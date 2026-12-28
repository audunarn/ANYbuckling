'''How a panel is checked (anybuckling.panels): the hand calculations, and one test or more for each rule.'''
import dataclasses
import itertools
import math

import numpy as np
import pytest

from anybuckling import FlatStru
from anybuckling import panels
from anybuckling.panels import (BETWEEN, CLAUSES, PLATE, PLATE_SIDE, PLATE_YIELD, SHEAR, SNIPED_END, STIFFENER_SIDE, EdgeStiffener, Panel,
                                PanelInputError, PanelLoad, StiffenerSection, check_panel, check_panels, panel_refusals)

TEE = StiffenerSection('T', 0.200, 0.008, 0.100, 0.010)
BAR = StiffenerSection('FB', 0.150, 0.012)
ON = (True, True)


def stiffener(section=TEE, other_width=0.7, continues=ON, face='front'):
    return EdgeStiffener(section, other_width, continues, face)


def panel(length=3.0, width=0.7, thickness=0.012, ends=('girder', 'girder'), sides=None, E=210e9, nu=0.3, fy=355e6):
    return Panel(length, width, thickness, ends, (stiffener(), stiffener()) if sides is None else sides, E, nu, fy)


def flat(spacing, span, support='Continuous', side='both sides', thickness=12, section=(200, 8, 100, 10, 'T'), **stresses):
    '''The same check with FlatStru directly, in mm and MPa.'''
    made = FlatStru('Flat plate, stiffened')
    made.set_material(mat_yield=355, emodule=210000, material_factor=1.15, poisson=0.3)
    made.set_plate_geometry(spacing=spacing, thickness=thickness, span=span)
    made.set_stiffener(*section)
    made.set_stresses(**stresses)
    made.set_buckling_parameters(stiffener_support=support, min_lat_press_adj_span=0, pressure_side=side)
    results = made.get_buckling_results()
    return max(results['Plate']['Plate buckling'], *results['Stiffener'].values(), results['Local buckling'].get('Sniped end plate yield', 0))


# Hand calculation to the text of the standard, made without looking at the program (beta 1.0, f_ET by (7.31), I_z with the
# web). The first is sniped; the others continuous.
@pytest.mark.parametrize('made, load, uf, governing', [
    (panel(4.0, 0.7, 0.010, ('girder', 'plate'), (stiffener(continues=(False, False)), 'plate')),
     PanelLoad(130.6369073e6, 23.00018131e6, 0.48590251e6, 0.01809945e6), 2.5424167315739927, PLATE_SIDE),
    (panel(), PanelLoad(114.4829940e6, 7.37790625e6, 0.04483141e6, 0.01809945e6), 0.7901635300286349, PLATE_SIDE),
    (panel(2.777777999, 0.625, 0.006, sides=(stiffener(StiffenerSection('T', 0.120, 0.007, 0.025, 0.007), 0.625),) * 2, fy=235e6),
     PanelLoad(12.14154852e6, 2.83436336e6, 0.20245084e6, 0.01407735e6), 0.9086088547579746, PLATE_SIDE)])
def test_hand_calculation(made, load, uf, governing):
    result, = check_panel(made, [load])
    assert result.status == 'calculated' and result.governing == governing
    assert result.uf == pytest.approx(uf, rel=1e-8)


def test_the_other_checks_of_the_hand_calculation():
    made = panel(4.0, 0.7, 0.010, sides=(stiffener(continues=(False, False)),) * 2)
    result, = check_panel(made, [PanelLoad(130.6369073e6, 23.00018131e6, 0.48590251e6, 0.01809945e6)])
    assert result.checks[BETWEEN] == pytest.approx(0.39327, abs=5e-6)
    assert result.checks[SNIPED_END] == pytest.approx(0.54695, abs=5e-6)
    assert result.checks[PLATE_YIELD] == pytest.approx(0.39130, abs=5e-6)
    assert result.inputs['stiffener_support'] == 'Sniped'


def test_plate_without_stiffeners():
    # hand calculation: transverse (6.12) 0.14995 governs over longitudinal, shear, the combination and yield
    made = Panel(2.5, 2.0, 0.006, ('girder', 'plate'), ('plate', 'plate'), 210e9, 0.3, 235e6)
    result, = check_panel(made, [PanelLoad(1.13727807e6, 4.89517289e6, 0.13018853e6)])
    assert result.uf == pytest.approx(0.14995, abs=5e-6)
    assert (set(result.checks), result.governing) == ({PLATE}, PLATE)
    assert result.inputs['stiffener'] is None and (result.inputs['spacing'], result.inputs['span']) == (2.0, 2.5)
    assert 'torsional buckling beta (7.5.2)' not in result.readings


# --- end conditions ----------------------------------------------------------------------------------------------------

LOAD = dict(sigma_x1=60, sigma_x2=60, sigma_y1=20, sigma_y2=20, tau_xy=10, pressure=0.02)
SAME = PanelLoad(60e6, 20e6, 10e6, 0.02e6)


@pytest.mark.parametrize('continues', [(False, False), (True, False), (False, True)])
def test_a_stiffener_that_ends_is_calculated_both_ways(continues):
    result, = check_panel(panel(sides=(stiffener(continues=continues),) * 2), [SAME])
    both = [flat(700, 3000, support, 'plate side', **LOAD) for support in ('Continuous', 'Sniped')]
    assert both[0] != both[1] and result.uf == pytest.approx(max(both), rel=1e-12)
    assert result.notes == (panels.BOTH_ENDS,) and SNIPED_END in result.checks


def test_a_stiffener_that_goes_on_is_continuous_only():
    result, = check_panel(panel(), [SAME])
    assert result.uf == pytest.approx(flat(700, 3000, 'Continuous', 'plate side', **LOAD), rel=1e-12)
    assert result.notes == () and SNIPED_END not in result.checks


def test_continuous_can_govern_for_a_stiffener_that_ends():
    # tension along the stiffener and a high pressure: the support moment of the continuous member counts
    made = panel(sides=(stiffener(StiffenerSection('T', 0.250, 0.010, 0.050, 0.010), continues=(False, False)),) * 2)
    found = {check_panel(made, [PanelLoad(sx * 1e6, sy * 1e6, 0, p * 1e6)])[0].inputs['stiffener_support']
             for sx in (-150, -50, 0, 50, 150) for sy in (-50, 0, 50) for p in (0.02, 0.1, -0.1)}
    assert found == {'Continuous', 'Sniped'}


def test_no_pressure_on_the_next_span():
    result, = check_panel(panel(), [SAME])
    made = FlatStru('Flat plate, stiffened')
    made.set_material(355, 210000, 1.15, 0.3)
    made.set_plate_geometry(700, 12, 3000)
    made.set_stiffener(200, 8, 100, 10, 'T')
    made.set_stresses(**LOAD)
    made.set_buckling_parameters(pressure_side='plate side')        # the same pressure on the next span
    assert result.uf > made.get_buckling_results()['Stiffener']['Overpressure plate side']
    assert result.readings['pressure on the next span (7.74)'] == 0.0


# --- free edges --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('ends', [('free', 'girder'), ('girder', 'free')])
def test_a_free_end_is_calculated_as_held_and_as_sniped(ends):
    free, = check_panel(panel(ends=ends), [SAME])                                  # continues says True: a free end wins
    ending, = check_panel(panel(sides=(stiffener(continues=(False, False)),) * 2), [SAME])
    assert free.checks == ending.checks
    assert free.notes == (panels.BOTH_ENDS, panels.FREE_END)


def test_a_plate_alone_with_a_free_end_says_so():
    result, = check_panel(panel(ends=('plate', 'free'), sides=('plate', 'plate')), [SAME])
    assert result.status == 'calculated' and result.notes == (panels.FREE_END,)


@pytest.mark.parametrize('made, codes', [
    (dict(sides=('free', 'plate')), ['free-long-edge']),
    (dict(length=0.7, ends=('free', 'plate'), sides=('plate', 'plate')), ['free-long-edge']),        # a square has no short side
    (dict(ends=('free', 'free')), ['stiffener-free-at-both-ends']),
    (dict(length=0.7, ends=(stiffener(), 'plate')), ['stiffener-not-carried']),
    (dict(sides=(stiffener(other_width=3.1), 'plate')), ['span-shorter-than-spacing']),
    (dict(ends=(stiffener(), 'plate'), sides=('plate', 'plate')), ['span-shorter-than-spacing']),
    (dict(sides=('free', stiffener(other_width=3.1))), ['free-long-edge', 'span-shorter-than-spacing'])])
def test_refused_panels(made, codes):
    made = panel(**made)
    refusals = panel_refusals(made)
    assert [item.code for item in refusals] == codes and all(item.text == str(item) for item in refusals)
    for result in check_panel(made, [SAME, PanelLoad()]):
        assert (result.status, result.uf, result.passed, result.checks) == ('refused', None, False, {})
        assert result.refusals == refusals


# --- 9.1 ---------------------------------------------------------------------------------------------------------------

EPS = math.sqrt(235 / 355)


@pytest.mark.parametrize('kind, sizes, limit, clause', [
    ('T', lambda x: (x, 0.008, 0.100, 0.012), 42 * 0.008 * EPS, '9.1.1 (9.2)'),
    ('FB', lambda x: (x, 0.008), 42 * 0.008 * EPS, '9.1.1 (9.2)'),
    ('T', lambda x: (0.2, 0.008, 2 * x + 0.008, 0.006), 14 * 0.006 * EPS, '9.1.1 (9.1)'),
    ('L', lambda x: (0.2, 0.008, x + 0.004, 0.006), 14 * 0.006 * EPS, '9.1.1 (9.1)'),
    ('L-bulb', lambda x: (0.2, 0.008, x + 0.004, 0.006), 14 * 0.006 * EPS, '9.1.1 (9.1)')])
def test_slenderness_limits(kind, sizes, limit, clause):
    within, beyond = (panel(sides=(stiffener(StiffenerSection(kind, *sizes(limit * factor))),) * 2) for factor in (1 - 1e-6, 1 + 1e-6))
    assert panel_refusals(within) == ()
    refusal, = panel_refusals(beyond)
    assert (refusal.code, refusal.clause) == ('stiffener-too-slender', clause)
    assert f'largest {limit * 1e3:.4g} mm' in refusal.text


@pytest.mark.parametrize('section', [TEE, BAR, StiffenerSection('L', 0.25, 0.012, 0.09, 0.016), StiffenerSection('L-bulb', 0.26, 0.012, 0.049, 0.028)])
def test_slenderness_agrees_with_the_older_functions(section):
    made = FlatStru('Flat plate, stiffened')
    made.set_material(355, 210000, 1.15, 0.3)
    made.set_plate_geometry(700, 12, 3000)
    made.set_stiffener(section.hw * 1e3, section.tw * 1e3, section.bf * 1e3, section.tf * 1e3, section.kind)
    made.set_stresses()
    made.set_buckling_parameters()
    parts = section.slenderness(355e6)
    assert made.Stiffeners.buckling_local_stiffener()[1] == pytest.approx(max(size / limit for _part, size, limit, _eq in parts), rel=1e-12)
    if section.kind != 'FB':                    # which gives 0 for a flat bar
        assert made.get_buckling_results()['Local buckling']['Stiffener'] == pytest.approx([limit * 1e3 for _p, _s, limit, _eq in parts], rel=1e-12)


# --- stresses that vary --------------------------------------------------------------------------------------------------

def ends_of(mean, change):
    return mean - change / 2, mean + change / 2


def test_variation_with_a_term_in_the_standard():
    result, = check_panel(panel(), [PanelLoad((60e6, 0, 20e6), (20e6, -8e6, 0), 10e6, 0.02e6)])
    (x1, x2), (y1, y2) = ends_of(60, 20), ends_of(20, -8)
    expected = flat(700, 3000, side='plate side', sigma_x1=x1, sigma_x2=x2, sigma_y1=y1, sigma_y2=y2, tau_xy=10, pressure=0.02)
    assert result.uf == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize('x, y, p', itertools.product((60, -60), (20, -20), (0.02, 0.0)))
def test_variation_without_a_term_takes_the_worst_end(x, y, p):
    result, = check_panel(panel(), [PanelLoad((x * 1e6, -30e6, 0), (y * 1e6, 0, 12e6), 0, p * 1e6)])
    corners = [flat(700, 3000, side='plate side', sigma_x1=a, sigma_x2=a, sigma_y1=b, sigma_y2=b, tau_xy=0, pressure=p)
               for a in (x - 15, x + 15) for b in (y - 6, y + 6)]
    assert result.uf == pytest.approx(max(corners), rel=1e-12)


def test_shear_and_pressure_count_with_their_largest_value():
    result, = check_panel(panel(), [PanelLoad(60e6, 20e6, (-10e6, 4e6, -2e6), (0.02e6, 0.004e6, 0.002e6), 0.001e6)])
    assert result.uf == pytest.approx(flat(700, 3000, side='plate side', **dict(LOAD, tau_xy=13, pressure=0.024)), rel=1e-12)
    assert result.inputs['tau_xy'] == pytest.approx(13e6) and result.inputs['pressure'] == pytest.approx(0.024e6)


@pytest.mark.parametrize('push, face, side', [(1, 'front', 'plate side'), (-1, 'front', 'stiffener side'), (1, 'back', 'stiffener side'),
                                              (-1, 'back', 'plate side')])
def test_side_of_the_pressure(push, face, side):
    result, = check_panel(panel(sides=(stiffener(face=face),) * 2), [PanelLoad(60e6, 20e6, 10e6, push * 0.02e6)])
    assert result.uf == pytest.approx(flat(700, 3000, side=side, **LOAD), rel=1e-12) and result.inputs['pressure_side'] == side


def test_pressure_that_can_change_sign_acts_on_both_sides():
    result, = check_panel(panel(), [PanelLoad(60e6, 20e6, 10e6, 0.004e6, 0.016e6)])         # 20 kPa to the front, 12 kPa to the back
    one, other = flat(700, 3000, side='plate side', **LOAD), flat(700, 3000, side='stiffener side', **{**LOAD, 'pressure': .012})
    assert result.uf == pytest.approx(max(one, other), rel=1e-12)
    result, = check_panel(panel(), [PanelLoad(60e6, 20e6, 10e6, 0, 0.02e6)])                # the same on both sides
    assert result.uf == pytest.approx(flat(700, 3000, side='both sides', **LOAD), rel=1e-12)


# --- which plate and stiffener ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize('other, spacing', [(0.9, 900), (0.5, 700)])
def test_the_wider_plate_is_the_spacing(other, spacing):
    result, = check_panel(panel(sides=(stiffener(other_width=other), 'plate')), [SAME])
    assert result.uf == pytest.approx(flat(spacing, 3000, side='plate side', **LOAD), rel=1e-12)
    assert result.inputs['spacing'] == spacing / 1e3 and result.inputs['span'] == 3.0


def test_the_worse_of_two_stiffeners_governs():
    small = StiffenerSection('T', 0.150, 0.008, 0.080, 0.010)
    for sides in ((stiffener(), stiffener(small)), (stiffener(small), stiffener())):
        result, = check_panel(panel(sides=sides), [SAME])
        assert result.inputs['stiffener'].section == small
        assert result.uf == pytest.approx(flat(700, 3000, side='plate side', section=(150, 8, 80, 10, 'T'), **LOAD), rel=1e-12)


def test_stiffeners_across_a_square_panel_turn_the_stresses():
    along, = check_panel(panel(0.7), [PanelLoad((60e6, 3e6, 9e6), (20e6, 5e6, 7e6), (10e6, 1e6, 2e6), 0.02e6)])
    across, = check_panel(panel(0.7, ends=(stiffener(),) * 2, sides=('girder',) * 2),
                          [PanelLoad((20e6, 7e6, 5e6), (60e6, 9e6, 3e6), (10e6, 2e6, 1e6), 0.02e6)])
    assert along.checks == across.checks and along.uf > 0


def test_worst_ends_of_a_stiffener_across_the_panel():
    # sigma_y acts along the stiffener here; only the change that the standard has no term for is calculated at both ends
    made = panel(0.7, ends=(stiffener(),) * 2, sides=('girder',) * 2)
    result, = check_panel(made, [PanelLoad((-20e6, 12e6, 0), (-60e6, 0, -30e6), 0, 0.02e6)])
    corners = [flat(700, 700, side='plate side', sigma_x1=a, sigma_x2=a, sigma_y1=b, sigma_y2=b, tau_xy=0, pressure=0.02)
               for a in (-75, -45) for b in (-26, -14)]
    assert result.uf == pytest.approx(max(corners), rel=1e-12) and corners.index(max(corners)) != 3


def test_every_check_keeps_its_highest_value():
    small = StiffenerSection('T', 0.150, 0.008, 0.080, 0.010)
    one, two = (check_panel(panel(sides=(stiffener(section),) * 2), [SAME])[0].checks for section in (TEE, small))
    for sides in ((stiffener(), stiffener(small)), (stiffener(small), stiffener())):
        assert check_panel(panel(sides=sides), [SAME])[0].checks == {name: max(one[name], two[name]) for name in one}


def test_material_factor():
    one, more = (check_panel(panel(sides=('plate', 'plate')), [PanelLoad(60e6)], gamma_M=factor)[0] for factor in (1.0, 1.3))
    assert more.uf == pytest.approx(1.3 * one.uf, rel=1e-12) and more.readings == {'gamma_M': 1.3}


# --- the result ---------------------------------------------------------------------------------------------------------

def test_names_clauses_and_edition():
    made = panel(sides=(stiffener(continues=(False, True)),) * 2)
    result, = check_panel(made, [SAME])
    assert set(result.checks) == {PLATE_YIELD, BETWEEN, PLATE_SIDE, STIFFENER_SIDE, SHEAR, SNIPED_END} == set(CLAUSES) - {PLATE}
    assert result.uf == max(result.checks.values()) == result.checks[result.governing] and result.clause == CLAUSES[result.governing]
    assert result.edition == 'DNV-RP-C201, October 2010'
    assert result.readings == {'gamma_M': 1.15, 'torsional buckling beta (7.5.2)': '1.0', 'pressure on the next span (7.74)': 0.0, 'fabrication': 'welded'}


def test_the_girder_is_named_as_not_checked():
    assert check_panel(panel(), [SAME])[0].not_checked == (panels.GIRDER,)
    assert check_panel(panel(ends=('plate', 'plate')), [SAME])[0].not_checked == ()


def test_passed():
    ok, over = check_panel(panel(), [PanelLoad(10e6), PanelLoad(300e6)])
    assert ok.passed and ok.uf < 1 and not over.passed and over.uf > 1


def test_no_resistance_left_fails_with_an_infinite_factor():
    result, = check_panel(panel(), [PanelLoad(60e6, pressure=20e6)])
    assert result.status == 'calculated' and result.uf == math.inf and not result.passed


def test_beta_is_a_choice():
    stocky, = check_panel(panel(), [SAME], torsional_buckling_beta='eq. 7.35 (stocky plates)')
    assert stocky.uf < check_panel(panel(), [SAME])[0].uf
    assert stocky.readings['torsional buckling beta (7.5.2)'] == 'eq. 7.35 (stocky plates)'


def test_load_cases_do_not_influence_each_other():
    made = panel(sides=(stiffener(continues=(False, True)), stiffener(BAR, 0.6, face='back')))
    loads = [PanelLoad((sx * 1e6, 5e6, -9e6), (sy * 1e6, 3e6, 4e6), 10e6, p * 1e6)
             for sx, sy, p in itertools.product((-80, 0, 90), (-20, 30), (-0.03, 0, 0.05))]
    together = check_panel(made, loads)
    assert together == tuple(check_panel(made, [load])[0] for load in loads)
    assert together[::-1] == check_panel(made, loads[::-1])


def test_many_panels():
    many = [panel(), panel(sides=('free', 'plate')), panel(sides=('plate', 'plate'))]
    loads = [[SAME, PanelLoad()], [SAME], []]
    assert check_panels(many, loads, gamma_M=1.0) == tuple(check_panel(one, own, gamma_M=1.0) for one, own in zip(many, loads))
    assert [len(own) for own in check_panels(many, loads)] == [2, 1, 0]
    with pytest.raises(PanelInputError, match='3 panels, but loads for 2'):
        check_panels(many, loads[:2])


@pytest.mark.parametrize('answer, code', [(ValueError('x'), 'no-result'), (ZeroDivisionError('x'), 'no-result'), (math.nan, 'no-valid-number'),
                                          (-0.1, 'no-valid-number')])
def test_a_calculation_without_a_valid_number_is_refused(monkeypatch, answer, code):
    whole = FlatStru.get_buckling_results

    def broken(self):
        if isinstance(answer, Exception):
            raise answer
        results = whole(self)
        results['Stiffener']['Shear capacity'] = answer
        return results
    monkeypatch.setattr(FlatStru, 'get_buckling_results', broken)
    result, = check_panel(panel(), [SAME])
    assert (result.status, result.uf, result.refusals[0].code) == ('refused', None, code)


# --- input -------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('make', [
    lambda: StiffenerSection('I', 0.2, 0.008, 0.1, 0.01), lambda: StiffenerSection('T', 0.2, 0.008), lambda: StiffenerSection('FB', 0.2, 0.01, 0.1, 0.01),
    lambda: StiffenerSection('T', 0.2, 0.02, 0.01, 0.01), lambda: StiffenerSection('T', math.nan, 0.008, 0.1, 0.01),
    lambda: stiffener('T'), lambda: stiffener(other_width=0), lambda: stiffener(continues=True), lambda: stiffener(continues=(1, 0)),
    lambda: stiffener(face='plate side'), lambda: panel(length=0.6), lambda: panel(thickness=-1), lambda: panel(length='3'), lambda: panel(width=True),
    lambda: panel(ends=('girder',)), lambda: panel(ends=('girder', 'support')), lambda: panel(sides=(TEE, TEE)), lambda: panel(sides='free'),
    lambda: panel(fy=355), lambda: panel(E=210000), lambda: panel(nu=0.5), lambda: PanelLoad(math.inf), lambda: PanelLoad((1, 2)), lambda: PanelLoad(None),
    lambda: PanelLoad(pressure_spread=-1), lambda: check_panel('panel', []), lambda: check_panel(panel(), [1]),
    lambda: check_panel(panel(), [], gamma_M=0), lambda: check_panel(panel(), [], torsional_buckling_beta=1.0)])
def test_input_that_is_refused(make):
    with pytest.raises(PanelInputError):
        make()


def test_input_cannot_be_changed_afterwards():
    for item in (TEE, stiffener(), panel(), SAME):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(item, dataclasses.fields(item)[0].name, 1)


# --- review findings ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('mean, change, spread', [(0.0045e6, 0.001e6, 0.004e6), (0.3e6 - 0.2e6, 0.2e6, 0.0), (-0.0045e6, 0.001e6, 0.004e6)])
@pytest.mark.parametrize('noise', [-2e-16, 0.0, 2e-16])
def test_a_pressure_that_just_reaches_zero_acts_on_one_side(mean, change, spread, noise):
    made = panel(6.0, sides=(stiffener(face='back'),) * 2)
    result, = check_panel(made, [PanelLoad(55e6, pressure=(mean * (1 + noise), change, 0), pressure_spread=spread)])
    assert result.inputs['pressure_side'] == ('stiffener side' if mean > 0 else 'plate side')
    if spread and mean > 0:
        assert result.uf == pytest.approx(0.9900597279998404, rel=1e-9)


@pytest.mark.parametrize('noise', [-2e-16, 0.0, 2e-16])
def test_an_end_without_stress_next_to_tension(noise):
    '''FlatStru has a value of its own where one end is exactly zero (0.5 here).'''
    plate = panel(3.0, 2.0, sides=('plate',) * 2)
    result, = check_panel(plate, [PanelLoad(0, (-20.7e6 * (1 + noise), 40.2e6, 1.2e6))])
    beside, = check_panel(plate, [PanelLoad(0, (-20.8e6, 40.2e6, 1.2e6))])
    assert result.uf == pytest.approx(0.134112676056338, rel=1e-6) and beside.uf == pytest.approx(result.uf, rel=1e-2)
    turned, = check_panel(plate, [PanelLoad((-20.7e6 * (1 + noise), 1.2e6, 40.2e6))])
    assert turned.uf < 0.15


@pytest.mark.parametrize('noise', [-2e-16, 0.0, 2e-16])
def test_an_end_without_stress_next_to_compression_is_not_tension(noise):
    '''FlatStru also calculates the tensile side where the stress changes sign, and rounding is no change of sign.'''
    result, = check_panel(panel(), [PanelLoad((30e6 * (1 + noise), 0, 60e6), 89.7e6, 5e6, 0.0896e6)])
    assert result.uf == pytest.approx(flat(700, 3000, side='plate side', sigma_x1=0, sigma_x2=60, sigma_y1=89.7, sigma_y2=89.7, tau_xy=5,
                                           pressure=0.0896), rel=1e-9)


@pytest.mark.parametrize('make', [
    lambda: check_panel(panel(), [], gamma_M=0.999), lambda: check_panel(panel(), [], gamma_M=0.05),
    lambda: PanelLoad(10**400), lambda: panel_refusals(None), lambda: check_panel(panel(), ''), lambda: check_panel(panel(), {}),
    lambda: StiffenerSection(np.array(['T']), 0.2, 0.008, 0.1, 0.01), lambda: stiffener(face=np.array(['front'])),
    lambda: check_panel(panel(), [], torsional_buckling_beta=np.array(['1.0', '1.0'])), lambda: panel(length=3000.0),
    lambda: PanelLoad((1e308, 1e308, 1e308)), lambda: PanelLoad(pressure_spread=1e13), lambda: check_panel(panel(), None), lambda: check_panels(None, []), lambda: check_panels([panel()], [None]),
    lambda: panel(length=1e308), lambda: panel(width=700.0, length=3000.0), lambda: panel(thickness=12.0), lambda: StiffenerSection('T', 200.0, 8.0, 100.0, 10.0),
    lambda: stiffener(other_width=700e3), lambda: StiffenerSection('FB', 0.15, 0.012, bf=[]), lambda: StiffenerSection('FB', 0.15, 0.012, bf=False),
    lambda: StiffenerSection('FB', 0.15, 0.012, tf=None)])
def test_more_input_that_is_refused(make):
    with pytest.raises(PanelInputError):
        make()


@pytest.mark.parametrize('load', [PanelLoad(1e12), PanelLoad(-1e12, 1e12), PanelLoad(pressure=1e12), PanelLoad(tau_xy=1e12), PanelLoad((0, 0, 1e12))])
def test_absurd_loads_never_pass(load):
    for made in (panel(), panel(sides=('plate',) * 2), panel(sides=(stiffener(continues=(False, False)),) * 2)):
        result, = check_panel(made, [load])
        assert not result.passed and (result.status == 'refused') == (result.uf is None) == bool(result.refusals)


def test_shear_that_uses_up_the_web_is_named_as_the_cause():
    result, = check_panel(panel(), [PanelLoad(pressure=0.3e6)])
    assert result.uf == math.inf and result.checks[SHEAR] == pytest.approx(1.0520379024846174, rel=1e-9)
    assert result.governing == SHEAR and result.clause == '7.8 (7.76)'


def test_clauses_name_every_equation_that_can_govern():
    assert '6.9' in CLAUSES[PLATE]                  # stresses that vary, combined
    assert CLAUSES[BETWEEN] == '7.4 (7.18)-(7.19)'
    shear, = check_panel(panel(), [PanelLoad(tau_xy=20e6)])
    assert shear.checks[BETWEEN] == pytest.approx(20 * math.sqrt(3) * 1.15 / 355, rel=1e-12)        # (7.18)


def test_no_stress_but_zero_changes_sign():
    '''With this shear the resistance jumps where an end goes into compression: 0.70 in tension, 1.66 in compression.'''
    plate = panel(3.0, 2.0, sides=('plate',) * 2)
    for end, expected in ((-1e-5, 0.70016), (-2e-7, 0.70016), (0, 1.65569), (2e-7, 1.65569), (1e-5, 1.65569)):
        result, = check_panel(plate, [PanelLoad(0, (-20.1e6 + end, 40.2e6, 0), 55e6)])
        assert result.uf == pytest.approx(expected, abs=1e-4), end


def test_a_pressure_acts_on_both_sides_only_if_it_changes_sign():
    made = panel(6.0, sides=(stiffener(face='back', continues=(False, False)),) * 2)
    above, zero, below = (check_panel(made, [PanelLoad(55e6, pressure=(mean, 1000, 0), pressure_spread=4000)])[0] for mean in (4500.000001, 4500, 4499.999999))
    assert above.uf == pytest.approx(0.9900597280330035, rel=1e-9) and zero.uf == pytest.approx(above.uf, rel=1e-8)
    assert above.inputs['pressure_side'] == zero.inputs['pressure_side'] == 'stiffener side'
    assert below.inputs['pressure_side'] == 'stiffener side' and below.uf == pytest.approx(above.uf, rel=1e-8)
    onwards, = check_panel(panel(sides=(stiffener(continues=(True, False)),) * 2), [PanelLoad(50e6, 30e6, pressure=20e3, pressure_spread=20e3)])
    assert onwards.uf == pytest.approx(0.995490, abs=1e-6)


@pytest.mark.parametrize('face', ['front', 'back'])
@pytest.mark.parametrize('turned', [1, -1])
def test_each_side_gets_its_own_highest_pressure(face, turned):
    '''From 9 kPa on one side to a pressure on the other: no jump at zero, and as with 9 kPa on both sides at the end.'''
    made = panel(6.0, sides=(stiffener(face=face, continues=(False, False)),) * 2)
    def result(low):
        return check_panel(made, [PanelLoad(55e6, pressure=(turned * (9000 + low) / 2, 9000 - low, 0))])[0]
    zero, lows = result(0).uf, (-1.5e-11, -1, -100, -1000, -3000, -6000, -9000)
    ufs = [result(low).uf for low in lows]
    assert ufs[0] == pytest.approx(zero, rel=1e-9) and ufs[1] == pytest.approx(zero, rel=1e-3) and ufs[2] == pytest.approx(zero, rel=5e-3)
    assert ufs == sorted(ufs)
    assert ufs[-1] == pytest.approx(flat(700, 6000, 'Sniped', sigma_x1=55, sigma_x2=55, pressure=.009), rel=1e-9)
    for low, uf in zip(lows, ufs):
        alone = [check_panel(made, [PanelLoad(55e6, pressure=value)])[0].uf for value in (turned * 9000, turned * low, 0)]
        assert uf == pytest.approx(max(alone), rel=1e-12)


@pytest.mark.parametrize('turned', [1, -1])
@pytest.mark.parametrize('low', [-11.2e3, 27.4e3, 203.7e3])
def test_p0_belongs_to_the_pressure_it_is_compared_with(turned, low):
    '''p0 falls with the pressure, because the plate carries less: 203.718 kPa without pressure, 203.708 kPa at itself.'''
    side = stiffener(StiffenerSection('T', 0.266, 0.011, 0.538, 0.029), 1.2, (False, False), 'front' if turned < 0 else 'back')
    made = Panel(3.32, 1.2, 0.0149, ('girder', 'girder'), (side, side), 210e9, 0.3, 460e6)
    load = lambda low, high: PanelLoad(38e6, 66e6, pressure=turned * (low + high) / 2, pressure_spread=(high - low) / 2)
    whole, below, above = check_panel(made, [load(low, 246e3), load(203708, 203708), load(203709, 203709)])
    assert below.uf == pytest.approx(1.00939335, rel=1e-8) and above.uf < 0.8
    assert whole.uf >= below.uf


@pytest.mark.parametrize('turned', [1, -1])
def test_a_pressure_just_above_p0_has_a_warning_with_the_result_below_it(turned):
    '''p0 is 203.71 kPa. Above it the opposite side does not count, which takes the usage factor from 1.009 to below 0.8.'''
    side = stiffener(StiffenerSection('T', 0.266, 0.011, 0.538, 0.029), 1.2, (False, False), 'front' if turned < 0 else 'back')
    made = Panel(3.32, 1.2, 0.0149, ('girder', 'girder'), (side, side), 210e9, 0.3, 460e6)
    load = lambda pressure, spread=0.0: PanelLoad(38e6, 66e6, pressure=turned * pressure, pressure_spread=spread)
    below, above, more, varies, far, across = check_panel(made, [load(203e3), load(204e3), load(222e3), load(215e3, 10e3), load(270e3), load(210e3, 10e3)])
    for result in (above, more, varies):
        warning, = result.warnings
        assert '(7.8)' in warning and 'usage factor is up to 1.009' in warning and '(about 203.7 kPa)' in warning
        assert result.uf < 1 < below.uf == pytest.approx(1.0093, abs=1e-3)
    assert not below.warnings and not far.warnings and not across.warnings         # below it, 33 % above it, on both sides of it


def back_face(sigma_x=38e6, other=1.2, **load):
    side = lambda width: stiffener(StiffenerSection('T', 0.266, 0.011, 0.538, 0.029), width, (False, False), 'back')
    made = Panel(3.32, 1.2, 0.0149, ('girder', 'girder'), (side(1.2), side(other)), 210e9, 0.3, 460e6)
    return check_panel(made, [PanelLoad(sigma_x, 66e6, **load)])[0]


def test_a_small_rise_below_p0_has_a_warning_too():
    result = back_face(23e6, pressure=215e3)
    warning, = result.warnings
    assert result.uf == pytest.approx(.7924, abs=1e-3) and 'usage factor is up to 0.7966' in warning and '203.' in warning


def test_a_rise_below_01_percent_has_no_warning():
    result = back_face(22.4e6, pressure=212.25e3)                       # 0.787549, and 0.787996 below p0
    assert result.uf == pytest.approx(.787549, abs=1e-5) and not result.warnings


def test_a_warning_shows_two_different_usage_factors():
    warning, = back_face(22.46e6, pressure=212.4e3).warnings           # they differ by 0.14 %
    assert '0.7889 and not 0.7878' in warning


def test_the_warning_names_every_p0_that_is_close():
    """With 1.24 m beside one stiffener p0 is 198.8 kPa there, and the usage factor below it is higher."""
    warning, = back_face(other=1.24, pressure=215e3).warnings
    assert '198.8 to 203.7 kPa' in warning and 'up to 1.026' in warning


def test_the_warning_ends_30_percent_above_p0():
    assert back_face(pressure=203.708e3 * 1.29).warnings and not back_face(pressure=203.708e3 * 1.31).warnings


def test_no_warning_where_the_side_below_p0_does_not_matter(monkeypatch):
    '''Close above p0, but the opposite side gives less than what counts anyway.'''
    made, near, warned = panel(3.0, 0.7, 0.012), [], panels._warned

    def noted(result, limits, *others):
        near.append(bool(limits))
        return warned(result, limits, *others)
    monkeypatch.setattr(panels, '_warned', noted)
    found = check_panel(made, [PanelLoad(60e6, 40e6, 5e6, pressure=pressure * 1e3) for pressure in range(5, 200, 5)])
    assert any(near) and not any(result.warnings for result in found)


def test_each_p0_is_calculated_from_just_below(monkeypatch):
    '''Where the stress at an edge changes sign both signs are calculated, each with its own p0.'''
    seen, calculate = [], FlatStru.get_buckling_results

    def noted(self, *args, **options):
        results = calculate(self, *args, **options)
        seen.append((self._FlatStructure._lat_press, list(self._FlatStructure.pressures_p0)))
        return results
    monkeypatch.setattr(FlatStru, 'get_buckling_results', noted)
    side = stiffener(StiffenerSection('T', 0.266, 0.011, 0.538, 0.029), 1.2, (False, False), 'back')
    made = Panel(3.32, 1.2, 0.0149, ('girder', 'girder'), (side, side), 210e9, 0.3, 460e6)
    check_panel(made, [PanelLoad((0, 0, 200e6), 66e6, pressure=5e5 / 2, pressure_spread=5e5 / 2)])
    both = [(pressure, p0) for pressure, p0 in seen if len(p0) == 2]
    assert both and max(abs(p0[0] / p0[1] - 1) for _pressure, p0 in both) > 0.01
    for number in (0, 1):
        assert any(0 < p0[number] - pressure <= 1e-8 * pressure for pressure, p0 in both), number
    assert len(seen) < 200


def test_the_search_for_p0_ends_between_nearly_equal_pressures(monkeypatch):
    calls, calculate = [], FlatStru.get_buckling_results
    monkeypatch.setattr(FlatStru, 'get_buckling_results', lambda self, *args, **options: calls.append(1) or calculate(self, *args, **options))
    side = EdgeStiffener(StiffenerSection('T', .3049519695519072, .021845151598874797, .16284892147643593, .03160027936662716), 1.8719115051549422, (True, True))
    made = Panel(7.103160198101611, 1.8719115051549422, .013471793993505586, ('girder', 'girder'), (side, side), 210e9, .3, 355e6)
    low, high = 51799.67707674529, 51799.677092285194
    result, = check_panel(made, [PanelLoad(0, 48860304.68013389, pressure=(low + high) / 2, pressure_spread=(high - low) / 2)])
    assert result.uf == pytest.approx(4.574897653878209, rel=1e-7) and len(calls) <= 80


@pytest.mark.parametrize('web, f, highest, inside, uf', [
    (.011, .62003, 126305.20310840486, 126305.20310840485, 1.00939342847),              # the highest pressure is p0 itself
    (.01190331087640134, 1, 207620.3878901907, 203549.39990252128, 1.001864143375)])    # the shear force reduces the web 0.00002 Pa below p0
def test_the_last_pressure_below_p0_counts(web, f, highest, inside, uf):
    side = EdgeStiffener(StiffenerSection('T', .266, web, .538, .029), 1.2, (False, False))
    made = Panel(3.32, 1.2, .0149, ('girder', 'girder'), (side, side), 210e9 * f, .3, 460e6 * f)
    whole, there = check_panel(made, [PanelLoad(38e6 * f, 66e6 * f, pressure=mean, pressure_spread=spread) for mean, spread in (
        (500 - highest / 2, 500 + highest / 2), (-inside, 0))])
    assert there.uf == pytest.approx(uf, rel=1e-9) and whole.uf >= there.uf * (1 - 1e-12)


def test_the_numbers_next_to_p0_count():
    '''The rounding of p0 itself: the pressure reaches it, and with the next number that a computer has it is below p0 again.'''
    side = EdgeStiffener(StiffenerSection('T', .2659045386762091, .011900027784940842, .5379131633859582, .028991196675686847),
                         1.2005757010758595, (False, False))
    made = Panel(3.31895911854301, 1.2005757010758595, .014889715926561058, ('girder', 'girder'), (side, side), 210e9, .3, 460e6)
    whole, there = check_panel(made, [PanelLoad(37.98478469142926e6, 65.96734921932652e6, pressure=mean, pressure_spread=spread)
                                      for mean, spread in ((-101500, 102500), (-203387.5567010801, 0))])
    assert there.uf > 1.002 and whole.uf >= there.uf
    mean = -203387.55670108012                          # both ends of the range reach p0, and one number between them does not
    narrow, = check_panel(made, [PanelLoad(37.98478469142926e6, 65.96734921932652e6, pressure=mean, pressure_spread=2 * math.ulp(mean))])
    assert narrow.uf >= there.uf


@pytest.mark.parametrize('mean, spread, number', [(4e3, 0, 1), (4e3, 4e3, 2), (4e3, 3e3, 2), (0, 8e3, 4), (1e3, 8e3, 4), (0, 0, 1)])
def test_a_panel_without_p0_is_calculated_a_few_times_only(monkeypatch, mean, spread, number):
    calls, calculate = [], FlatStru.get_buckling_results
    monkeypatch.setattr(FlatStru, 'get_buckling_results', lambda self, *args, **options: calls.append(1) or calculate(self, *args, **options))
    result, = check_panel(panel(), [PanelLoad(10e6, pressure=mean, pressure_spread=spread)])
    assert result.uf < .9 and len(calls) == number


def test_a_p0_that_does_not_vary_is_found_in_a_few_steps(monkeypatch):
    calls, calculate = [], FlatStru.get_buckling_results
    monkeypatch.setattr(FlatStru, 'get_buckling_results', lambda self, *args, **options: calls.append(1) or calculate(self, *args, **options))
    result, = check_panel(panel(), [PanelLoad(20e6, 10e6, pressure=0, pressure_spread=30e3)])
    assert result.uf == pytest.approx(.349806508377714, rel=1e-9)
    assert len(calls) <= 2 * (2 + 17 + 8)         # both sides: the ends, the numbers next to p0, and the search


def test_a_p0_that_two_stress_combinations_share_is_searched_for_once(monkeypatch):
    calls, calculate = [], FlatStru.get_buckling_results
    monkeypatch.setattr(FlatStru, 'get_buckling_results', lambda self, *args, **options: calls.append(1) or calculate(self, *args, **options))
    result, = check_panel(panel(), [PanelLoad((0, 0, 20e6), (5e6, 20e6, 0), pressure=20e3, pressure_spread=60e3)])
    assert result.uf == pytest.approx(0.57626203024447, rel=1e-9) and len(calls) < 235         # 202, and 268 with every one searched for


def test_the_opposite_side_counts_below_p0_on_each_side():
    '''p0 is 29.3 kPa. Just below it the other side also gets p0, with a web that the shear force has nearly used up.'''
    made = panel(5.0, 1.5, 0.022, sides=(stiffener(StiffenerSection('T', 0.13, 0.006, 0.12, 0.008), 1.5, (True, False)),) * 2)
    load = lambda low, high: PanelLoad(-45e6, 167e6, 5e6, pressure=(low + high) / 2, pressure_spread=(high - low) / 2)
    for low, high, there in ((-1e3, 30e3, (29.3e3,)), (-30e3, 1e3, (-29.3e3,)), (-29.5e3, 30.5e3, (-29.3e3, 29.3e3)), (-30.5e3, 29.5e3, (-29.3e3, 29.3e3))):
        changing, *even = check_panel(made, [load(low, high)] + [load(p, p) for p in (low, 0, *there, high)])
        for name in changing.checks:
            assert changing.checks[name] >= max(item.checks[name] for item in even), (low, high, name)


def test_the_lowest_pressure_counts_where_the_other_side_must_be_checked():
    '''Below p0 the stiffener is also checked for p0 from the other side (7.8): 46.6 kPa for this panel.'''
    made = panel(4.0, 0.4, sides=(stiffener(other_width=0.4, continues=(True, False)),) * 2)
    even, changing, spread = (check_panel(made, [PanelLoad(-90e6, 35e6, **values)])[0] for values in (
        dict(pressure=46637.060255), dict(pressure=(46637.160255, 0.2, 0)), dict(pressure=46637.160255, pressure_spread=0.1)))
    assert even.uf == pytest.approx(1.545197, abs=1e-6)
    assert changing.uf == pytest.approx(even.uf, rel=1e-6) and spread.uf == pytest.approx(even.uf, rel=1e-6)
    assert changing.inputs['pressure'] == pytest.approx(46637.060255, rel=1e-9)


def test_the_worst_pressure_can_lie_between_the_lowest_and_the_highest():
    '''Just below p0 (29.3 kPa here) the opposite side counts with a web that the shear force has nearly used up.'''
    section = StiffenerSection('T', 0.13, 0.006, 0.12, 0.008)
    made = panel(5.0, 1.5, 0.022, sides=(stiffener(section, 1.5, (True, False)),) * 2)
    load = lambda p, change=0: PanelLoad(-45e6, 167e6, 5e6, pressure=(p, change, 0))
    changing, *even = check_panel(made, [load(22500, 15000)] + [load(p) for p in (15e3, 29e3, 29.3e3, 30e3)])
    assert even[1].uf == pytest.approx(139.474092, rel=1e-6)
    assert changing.uf >= max(result.uf for result in even)
    assert 29.3e3 < changing.inputs['pressure'] < 29.31e3


def test_the_worst_place_can_lie_between_the_ends():
    '''The plate factor of 6.6 jumps where the stress ratio over the width passes -2, here between the two ends.'''
    made = panel(2.0, 0.9, 0.006, sides=('girder', 'girder'))
    changing, start, end, between = check_panel(made, [PanelLoad((-27.5e6, 85e6, 210e6), 0, (0, 0, -38.25e6))] + [
        PanelLoad((mean, 0, 210e6), 0, (0, 0, -38.25e6)) for mean in (15e6, -70e6, -36e6)])
    assert max(start.uf, end.uf) == pytest.approx(0.740503, abs=1e-6) and between.uf == pytest.approx(2.186728, abs=1e-6)
    assert changing.uf >= between.uf
    turned, = check_panel(made, [PanelLoad((-27.5e6, 85e6, -210e6), 0, (0, 0, -38.25e6))])
    assert turned.uf == pytest.approx(changing.uf, rel=1e-9)


@pytest.mark.parametrize('length, width, thickness, x, y, pressure, name', [
    (3.8, 0.7, 0.012, (23e6, -173e6, 142e6), (40e6, -62e6, -65e6), (18e3, 29e3, 0), PLATE_SIDE),
    (3.8, 0.7, 0.012, (23e6, -173e6, -142e6), (40e6, 62e6, -65e6), (18e3, 29e3, 0), PLATE_SIDE)])
def test_the_place_where_a_side_goes_into_tension_counts(length, width, thickness, x, y, pressure, name):
    '''The stress is 0 at one side and 142 MPa at the other there; neither end of the panel is as bad.'''
    made = panel(length, width, thickness)
    changing, there = check_panel(made, [PanelLoad(x, y, pressure=pressure), PanelLoad((71e6, 0, x[2]), y, pressure=pressure)])
    assert there.checks[name] == pytest.approx(24.51, abs=.01)
    assert changing.checks[name] >= there.checks[name] * (1 - 1e-9)


def test_a_small_pressure_counts_where_the_stiffener_is_in_tension():
    '''The moment of the tension about the plate acts against that of the pressure: 0 to 9 kPa and 0 to -9 kPa are both in the range.'''
    for face, continues in itertools.product(('front', 'back'), ((True, True), (False, False))):
        made = panel(2.5, sides=(stiffener(face=face, continues=continues),) * 2)
        for sigma_x in (-250e6, -150e6, 100e6):
            changing, *even = check_panel(made, [PanelLoad(sigma_x, -20e6, pressure=p, pressure_spread=s) for p, s in (
                (0, 9e3), (0, 0), (100, 0), (-100, 0), (3e3, 0), (-3e3, 0), (9e3, 0), (-9e3, 0))])
            for name in changing.checks:
                assert changing.checks[name] >= max(result.checks[name] for result in even) * (1 - 1e-6), (face, continues, sigma_x, name)


def test_both_sides_of_a_jump_in_the_stress_ratio_count():
    '''Here the panel is worse just before the ratio of -2 is reached than just after it.'''
    made = Panel(3.05, 0.477, 0.013125, ('girder', 'girder'), ('girder', 'girder'), 210e9, 0.3, 420e6)
    y = (147.5e6, -62e6, 0)
    whole, below, above = check_panel(made, [PanelLoad((x, change, -258e6), y, 42e6, 37e3) for x, change in (
        (-30e6, 46e6), (-43.0001e6, 0), (-42.9999e6, 0))])
    assert below.uf == pytest.approx(1.536586514, abs=1e-6) and above.uf == pytest.approx(1.583113697, abs=1e-6)
    assert whole.uf >= above.uf * (1 - 1e-6)


def test_a_result_that_only_just_passes_is_calculated_at_more_places():
    '''A place inside this panel fails by 0.01 %, and neither the ends nor a jump show it.'''
    side = stiffener(StiffenerSection('T', .1263, .008, .100, .010), .3653, (False, False), 'back')
    made = panel(3.8361, .3653, .012, sides=(side, side), fy=235e6)
    x, y = (25.38e6, -55.01e6, -95.11e6), (-4.576e6, -23.45e6, 21.58e6)
    whole, inside = check_panel(made, [PanelLoad(x, y, 1.26e6, 27595), PanelLoad((x[0] - x[1] / 3, 0, x[2]), (y[0] + .499 * y[2], y[1], 0), 1.26e6, 27595)])
    assert inside.uf == pytest.approx(1.00011934, abs=1e-7)
    assert whole.uf >= inside.uf * (1 - 1e-4) and not whole.passed


@pytest.mark.parametrize('along', [True, False])
def test_the_places_in_between_are_in_both_directions(along):
    load = PanelLoad((90e6, 8e6, 0), (50e6, 0, 8e6))
    few, many = (panels._stresses(load, along, close) for close in (False, True))
    assert len(few) == 4 and set(few) < set(many)
    assert sorted({item[0] for item in many}) == pytest.approx([(90 if along else 50) * 1e6 + i * 1e6 for i in range(-4, 5)])
    assert sorted({item[2] for item in many}) == pytest.approx([(50 if along else 90) * 1e6 + i * 1e6 for i in range(-4, 5)])


def test_a_flange_wider_than_the_panel_is_refused():
    wide = StiffenerSection('T', .150, .008, .240, .012)
    result, = check_panel(panel(2.5, .2, sides=(stiffener(wide, .2),) * 2), [PanelLoad(80e6, pressure=18e3)])
    assert result.status == 'refused' and result.uf is None and [item.code for item in result.refusals] == ['flange-wider-than-panel']
    for other, status in ((.2, 'calculated'), (.121, 'calculated'), (.119, 'refused'), (.08, 'refused')):    # half of the flange on each side
        assert check_panel(panel(2.5, .25, sides=(stiffener(wide, other),) * 2), [PanelLoad(80e6)])[0].status == status
    angle = StiffenerSection('L', .150, .008, .100, .012)               # its flange may point to either side
    for other, status in ((.101, 'calculated'), (.099, 'refused')):
        assert check_panel(panel(2.5, .25, sides=(stiffener(angle, other),) * 2), [PanelLoad(80e6)])[0].status == status


@pytest.mark.parametrize('turned', [1, -1])
@pytest.mark.parametrize('off', [-1e-6, 0, 1e-6])
def test_a_jump_at_the_very_end_of_the_panel_counts(turned, off):
    '''The stresses at the end are 52 MPa compression and 104 MPa tension: the ratio is -2 there, and just inside is worse.'''
    made = panel(3.5, 0.55, 0.018, sides=('girder', 'girder'))
    whole, inside = check_panel(made, [PanelLoad((mean * 1e6 + off, change * 1e6, turned * 156e6), 153e6, 77e6, 18e3) for mean, change in (
        (-6.5, 39), (-25.8, 0))])
    assert inside.uf == pytest.approx(1.003459, abs=1e-6)
    assert whole.uf >= inside.uf


def test_no_place_in_a_panel_is_worse_than_the_result():
    '''A close scan over the length, the width and the pressure, with every value at its own place in its range.'''
    rng = np.random.default_rng(5)
    for number in range(60):
        long = rng.uniform(1.5, 5)
        made = panel(long, rng.uniform(.5, .9), .012, sides=('girder', 'girder') if number % 3 == 0 else (stiffener(continues=(bool(number % 2),) * 2),) * 2)
        x, y = rng.uniform(-1, 1, 3) * (60e6, 120e6, 120e6), rng.uniform(-1, 1, 3) * (30e6, 60e6, 60e6)
        push, change = rng.uniform(10e3, 60e3), rng.uniform(0, 20e3)
        whole, = check_panel(made, [PanelLoad(tuple(x), tuple(y), 10e6, pressure=(push, change, 0))])
        if whole.status != 'calculated':
            continue
        steps = np.linspace(-.5, .5, 9)
        places = check_panel(made, [PanelLoad((x[0] + a * x[1], 0, x[2]), (y[0] + b * y[2], y[1], 0), 10e6, pressure=push + c * change)
                                    for a in steps for b in steps for c in (-.5, -.2, .2, .5)])
        for name in whole.checks:
            assert whole.checks[name] >= max(place.checks[name] for place in places) * (1 - 1e-9), (number, name)


def test_the_plate_at_a_sniped_end_is_half_of_each_side():
    '''Hand value: sigma (1 + A_s / (s t)) gamma_M / f_y with s = (0.22 + 0.55) / 2.'''
    section = StiffenerSection('T', 0.15, 0.008, 0.08, 0.01)
    made = panel(1.2, 0.22, 0.02, sides=(stiffener(section, 0.55, (True, False)),) * 2)
    result, = check_panel(made, [PanelLoad(-250e6)])
    assert result.checks[SNIPED_END] == pytest.approx(250 * (1 + 2000 / (385 * 20)) * 1.15 / 355, rel=1e-9)
    assert result.governing == SNIPED_END and result.uf == pytest.approx(1.020212, abs=1e-6)
    lower, = check_panel(made, [PanelLoad(-20e6, -100e6)])         # here half of each side gives less than the wider side
    x, y = 20 * (1 + 2000 / (385 * 20)), 100
    assert lower.checks[SNIPED_END] == pytest.approx((x * x + y * y - x * y) ** .5 * 1.15 / 355, rel=1e-9)
    assert result.inputs['spacing'] == pytest.approx(0.385) and result.inputs['stiffener_support'] == 'Sniped'


def test_long_strips_and_thick_plates():
    strip, = check_panel(panel(210.0, 2.0, thickness=0.03, sides=('plate',) * 2), [PanelLoad(pressure=1e3)])
    assert strip.uf == pytest.approx(0.0035990475776845, rel=1e-9)
    for thickness, code in ((0.1, 'too-thick-for-a-plate'), (0.099, None)):
        result, = check_panel(panel(3.0, 0.495, thickness=thickness, sides=('plate',) * 2), [PanelLoad(50e6)])
        assert [item.code for item in result.refusals] == ([code] if code else [])


def test_shear_and_plate_without_resistance_at_once():
    result, = check_panel(panel(), [PanelLoad(400e6, pressure=0.3e6)])
    assert result.uf == math.inf and result.governing == PLATE_YIELD and result.checks[SHEAR] > 1


def test_plate_without_resistance_governs_also_at_another_place():
    '''The shear uses up the web everywhere, the plate only where the stress is 300 MPa in tension.'''
    result, = check_panel(panel(), [PanelLoad((0, 600e6, 0), 100e6, pressure=0.3e6)])
    assert result.checks[PLATE_YIELD] == result.uf == math.inf and result.checks[SHEAR] > 1
    assert result.governing == PLATE_YIELD and result.inputs['sigma_x1'] == pytest.approx(-300e6)


def test_an_invalid_number_below_p0_gives_a_warning(monkeypatch):
    calculate = FlatStru.get_buckling_results

    def spoiled(self, *args, **options):
        results = calculate(self, *args, **options)
        if self._FlatStructure._lat_press < 0.2037:
            results['Stiffener']['Overpressure plate side'] = math.nan
        return results
    before = back_face(pressure=215e3)
    monkeypatch.setattr(FlatStru, 'get_buckling_results', spoiled)
    result = back_face(pressure=215e3)
    assert result.uf == before.uf and 'up to inf' in result.warnings[0]           # p0 is 203.708 kPa, just below it 203.686


def in_shear(across, tau=60e6, along=0.0, length=5.0, width=2.0, thickness=0.006, pressure=0.0):
    '''A thin plate alone in shear, with this stress in its short direction.'''
    made = Panel(length, width, thickness, ('girder', 'girder'), ('girder', 'girder'), 210e9, 0.3, 355e6)
    return check_panel(made, [PanelLoad(sigma_x=along, sigma_y=across, tau_xy=tau, pressure=pressure)])[0]


def test_the_jump_of_the_shear_resistance_has_a_warning_with_the_result_on_the_other_side():
    zero, tension, compression = in_shear(0.0), in_shear(-10e6), in_shear(1e3)
    assert compression.uf > 2 * zero.uf and not compression.warnings
    for result, words in ((zero, 'no compression'), (tension, '10 MPa tension')):
        warning, = result.warnings
        assert words in warning and '(6.19)' in warning and f'up to {compression.uf:.4g} and not {result.uf:.4g}' in warning


def test_the_warning_changes_no_result(monkeypatch):
    given = [in_shear(stress) for stress in (0.0, -10e6, -30e6, 1e3, 20e6)]
    monkeypatch.setattr(panels, '_CLOSE_TO_ZERO', -1.0)
    assert [dataclasses.replace(result, warnings=()) for result in given] == [in_shear(stress) for stress in (0.0, -10e6, -30e6, 1e3, 20e6)]


def test_the_shear_warning_ends_at_25_mpa_and_counts_the_highest_stress():
    assert in_shear(-24.9e6).warnings and not in_shear(-25.1e6).warnings
    assert in_shear((-30e6, 0.0, 12e6)).warnings and not in_shear((-30e6, 0.0, 8e6)).warnings


def test_no_shear_warning_without_a_jump():
    assert not in_shear(0.0, tau=0.0).warnings and not in_shear(-1e6, thickness=0.05).warnings


def test_only_the_jump_counts_and_not_the_tension_that_is_lost():
    '''A thick plate: compression along it with tension across it. Without the tension the usage factor changes, but without a jump.'''
    for along in (50e6, 150e6, 250e6):
        assert not in_shear(-20e6, tau=1e6, along=along, thickness=0.03).warnings


def test_a_panel_with_a_stiffener_has_no_jump_and_no_extra_calculation(monkeypatch):
    '''RP-C201 has another rule for shear there.'''
    calls, calculate = [], FlatStru.get_buckling_results
    monkeypatch.setattr(FlatStru, 'get_buckling_results', lambda self, *args, **options: calls.append(1) or calculate(self, *args, **options))
    made, counts, found = panel(3.0, 1.2, 0.006), [], []
    for stress in (-1.0, 1.0):
        calls.clear()
        found.append(check_panel(made, [PanelLoad(sigma_y=stress, tau_xy=60e6)])[0])
        counts.append(len(calls))
    assert found[0].uf == pytest.approx(found[1].uf, rel=1e-6) and not found[0].warnings and counts[0] == counts[1]


@pytest.mark.parametrize('seed', range(20))
def test_the_shear_warning_with_stresses_that_vary(seed):
    '''Taken to zero, the highest of the stresses can end a rounding error above it.'''
    random = np.random.default_rng(seed)
    one, two = random.uniform(-8e6, 8e6, 2)
    highest = -random.uniform(0.05e6, 20e6)
    vary = lambda top: (top - (abs(one) + abs(two)) / 2, one, two)
    tension, compression = in_shear(vary(highest), tau=(10e6, 15e6, 1e6)), in_shear(vary(2e3), tau=(10e6, 15e6, 1e6))
    assert compression.uf > 2 * tension.uf
    warning, = tension.warnings
    assert '(6.19)' in warning and float(warning.split('up to ')[1].split()[0]) == pytest.approx(compression.uf, rel=1e-3)


def test_the_shear_warning_stops_no_calculation():
    '''The stress on the other side of zero can be beyond what a panel takes.'''
    assert in_shear((-1e12, 1e12, 999999999000), tau=1e12).uf == pytest.approx(805569507.5)


def test_pressure_gives_no_shear_warning():
    '''Its own check rises steeply where the stress along the plate is close to yield; the shear resistances are equal here.'''
    assert not in_shear(0.0, tau=50e6, along=-344269600.0, length=2.0, width=1.0, thickness=0.024, pressure=500.0).warnings


def test_pressure_hides_no_shear_warning():
    warning, = in_shear(0.0, tau=50e6, along=344272100.0, pressure=28.0).warnings
    assert 'up to 99.86 and not 82.83' in warning


def test_a_warning_does_not_round_a_fail_to_a_pass():
    assert 1 < in_shear(1e3, tau=8978000.0).uf < 1.0001
    warning, = in_shear(0.0, tau=8978000.0).warnings
    assert 'up to just above 1 and not' in warning


def test_the_shear_warning_costs_two_calculations_without_pressure(monkeypatch):
    calls, calculate = [], FlatStru.get_buckling_results
    monkeypatch.setattr(FlatStru, 'get_buckling_results', lambda self, *args, **options: calls.append(1) or calculate(self, *args, **options))
    counts = []
    for window in (-1.0, panels._CLOSE_TO_ZERO):
        monkeypatch.setattr(panels, '_CLOSE_TO_ZERO', window)
        calls.clear()
        in_shear((-20e6, 12e6, 9e6), pressure=(1000.0, 3000.0, 0.0))
        counts.append(len(calls))
    assert counts[1] - counts[0] <= 8 and counts[0] >= 8
