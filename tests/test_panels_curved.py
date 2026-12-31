'''Panels on a cylinder in anybuckling.panels.'''
import math
from dataclasses import replace
from random import Random

import pytest

from anybuckling import CylStru, _panels_curved
from anybuckling.panels import (RP_C201, RP_C202_INFORMATION, SEMI_ANALYTICAL, Cylinder, EdgeStiffener, Panel, PanelInputError, PanelLoad,
                                StiffenerSection, check_panel, panel_refusals)

S = 0.7853981633974483          # 7.5 degrees of a radius of 6 m
BAR = StiffenerSection('FB', hw=0.300, tw=0.030)


def panel(stiffened=True, cylinder=Cylinder(6.0, 'front'), face='front', **changes):
    item = EdgeStiffener(BAR, other_width=changes.pop('other_width', S), continues=(True, True), face=face)
    values = dict(length=4.0, width=S, thickness=0.022, ends=('girder', 'girder'), sides=(item, item) if stiffened else ('girder', 'girder'),
                  E=210e9, nu=0.3, fy=355e6, cylinder=cylinder)
    return Panel(**{**values, **changes})


def check(made, load, **options):
    result, = check_panel(made, [load], **options)
    return result


def same(one, two, tolerance=0.0):
    assert one.status == two.status == 'calculated' and one.governing == two.governing and one.checks.keys() == two.checks.keys()
    assert one.uf == pytest.approx(two.uf, rel=tolerance, abs=0)
    for name in one.checks:
        assert one.checks[name] == pytest.approx(two.checks[name], rel=tolerance, abs=0)


@pytest.mark.parametrize('method', [RP_C201, SEMI_ANALYTICAL])
@pytest.mark.parametrize('axis, pressure, left', [
    ('front', 0.161e6, 0.161e6 - 0.0733333333333333e6),        # 20 MPa x 22 mm / 6 m
    ('back', 0.161e6, 0.161e6 + 0.0733333333333333e6),         # pressure from the inside: the ring compression pushes the same way
    ('back', -0.161e6, -0.161e6 + 0.0733333333333333e6),
    ('front', 0.0, -0.0733333333333333e6),                     # no pressure at all, but pushed outwards
])
def test_the_pressure_is_what_the_ring_force_does_not_carry(method, axis, pressure, left):
    curved = check(panel(cylinder=Cylinder(6.0, axis)), PanelLoad(60e6, 20e6, 10e6, pressure), method=method)
    flat = check(panel(cylinder=None), PanelLoad(60e6, 20e6, 10e6, left), method=method)
    same(curved, flat, 1e-9)
    assert curved.readings['pressure carried round the cylinder'] == pytest.approx(pressure - left, rel=1e-12)
    assert curved.inputs['pressure'] == pytest.approx(abs(left), rel=1e-12)


def test_the_unsafe_case_that_a_flat_check_misses():
    '''40 MPa round the cylinder and no pressure pushes the plate outwards like 0.147 MPa.'''
    bar = EdgeStiffener(StiffenerSection('FB', hw=0.300, tw=0.014), S, (True, True))
    load = PanelLoad(97e6, 40e6)
    assert check(panel(cylinder=None, sides=(bar, bar)), load).passed
    curved = check(panel(sides=(bar, bar)), load)
    assert not curved.passed and curved.uf == pytest.approx(2.3075, abs=1e-3)


def test_each_part_of_a_stress_that_varies_is_taken_off_the_same_part_of_the_pressure():
    load = PanelLoad((60e6, 5e6, 3e6), (20e6, 6e6, -4e6), 10e6, (0.1e6, 0.02e6, 0.01e6), 0.005e6)
    share = 0.022 / 6.0
    left = replace(load, pressure=(0.1e6 - 20e6 * share, 0.02e6 - 6e6 * share, 0.01e6 + 4e6 * share))
    same(check(panel(), load), check(panel(cylinder=None), left), 1e-9)


@pytest.mark.parametrize('sign, axis', [(1, 'front'), (-1, 'front'), (1, 'back'), (-1, 'back')])
def test_a_long_cylinder_under_pressure_carries_all_of_it(sign, axis):
    '''sigma = p R / t: nothing is left, and nothing of round-off either.'''
    pressure = sign * 0.0711e6
    ring = pressure * 6.0 / 0.022 * (1 if axis == 'front' else -1)
    curved = check(panel(cylinder=Cylinder(6.0, axis)), PanelLoad(60e6, ring, 0.0, pressure))
    same(curved, check(panel(cylinder=None), PanelLoad(60e6, ring)))
    assert curved.inputs['pressure'] == 0.0


@pytest.mark.parametrize('stiffened', [True, False])
def test_a_very_large_radius_gives_the_flat_result(stiffened):
    load = PanelLoad((60e6, 5e6, 3e6), (20e6, 6e6, -4e6), 10e6, 0.05e6)
    same(check(panel(stiffened, Cylinder(1e12, 'front')), load), check(panel(stiffened, None), load), 1e-9)


def test_a_flat_panel_is_told_nothing_about_cylinders():
    result = check(panel(cylinder=None), PanelLoad(60e6, 20e6))
    assert result.information == {} and result.notes == () and 'radius' not in result.readings
    assert result.not_checked == ('the girder itself',)


def bulge(width, radius):
    return radius * (1 - math.cos(width / 2 / radius))


@pytest.mark.parametrize('method', [RP_C201, SEMI_ANALYTICAL])
def test_a_plate_may_bulge_its_own_thickness_and_no_more(method):
    limit = bulge(S, 6.0)
    assert limit == pytest.approx(0.01284, abs=1e-5)
    assert not panel_refusals(panel(thickness=limit * (1 + 1e-6)), method)
    refusal, = panel_refusals(panel(thickness=limit * (1 - 1e-6)), method)
    assert refusal.code == 'too-curved' and 'mm' in refusal.text
    refused = check(panel(thickness=limit * (1 - 1e-6)), PanelLoad(60e6), method=method)
    assert refused.uf is None and not refused.passed and refused.information == {}
    assert not panel_refusals(panel(thickness=limit * (1 - 1e-6), cylinder=None), method)


def test_the_plate_on_the_other_side_of_the_stiffener_must_be_as_flat():
    assert [item.code for item in panel_refusals(panel(other_width=2 * S))] == ['too-curved']


@pytest.mark.parametrize('part', [0.25, 0.5, 0.75, 1.0])
def test_a_large_part_of_a_cylinder_is_too_curved(part):
    '''The bulge does not become small again where the arc closes.'''
    made = panel(False, Cylinder(0.5, 'front'), width=part * math.pi, thickness=0.05)
    assert 'too-curved' in [item.code for item in panel_refusals(made)]


def test_a_stiffener_round_the_cylinder_is_refused():
    ring = EdgeStiffener(BAR, other_width=4.0, continues=(True, True))
    assert 'stiffener-round-the-cylinder' in [item.code for item in panel_refusals(panel(False, ends=(ring, 'girder')))]


@pytest.mark.parametrize('bad', [lambda: Cylinder(0.0, 'front'), lambda: Cylinder(-6.0, 'front'), lambda: Cylinder(math.nan, 'front'),
                                 lambda: Cylinder(math.inf, 'front'), lambda: Cylinder(True, 'front'), lambda: Cylinder(6.0, 'outside'),
                                 lambda: Cylinder(6.0, None), lambda: panel(cylinder=6.0), lambda: panel(cylinder=Cylinder(0.12, 'front'))])
def test_a_cylinder_that_can_not_be_is_an_error(bad):
    with pytest.raises(PanelInputError):
        bad()


@pytest.mark.parametrize('stiffened, value', [(False, 0.56980), (True, 0.56980)])
def test_rp_c202_is_told_as_the_cylinder_check_gives_it(stiffened, value):
    result = check(panel(stiffened), PanelLoad(97e6, 24.4e6, 0.0, 0.161e6))
    assert result.information == {RP_C202_INFORMATION: pytest.approx(value, abs=1e-4)}
    shell = CylStru('Longitudinal Stiffened panel' if stiffened else 'Unstiffened panel')
    shell.set_material(mat_yield=355, emodule=210000, material_factor=1.15, poisson=0.3)
    shell.set_stresses(sasd=-97, shsd=-24.4)
    shell.set_shell_geometry(radius=6000, thickness=22, distance_between_rings=4000, tot_length_of_shell=4000)
    if stiffened:
        shell.set_longitudinal_stiffener(hw=300, tw=30, bf=0, tf=0, stf_type='FB', spacing=S * 1e3)
    shell.set_panel_spacing(val=S * 1e3)
    shell.set_length_between_girder(val=4000)
    shell.set_imperfection()
    shell.set_fabrication_method()
    shell.set_end_cap_pressure_included_in_stress()
    shell.set_uls_or_als('ULS')
    shell.set_shell_buckling_parmeters()
    found = shell.get_buckling_results()
    expected = max(found['Unstiffened shell'], found['Longitudinal stiffened shell'] or 0.0)
    assert result.information[RP_C202_INFORMATION] == pytest.approx(expected, rel=1e-9)


def test_rp_c202_with_stiffeners_has_the_check_of_the_stiffened_panel():
    '''3.6 governs with the 14 mm flat bar of the leg example: 0.753, against 0.570 for the plate.'''
    bar = EdgeStiffener(StiffenerSection('FB', hw=0.300, tw=0.014), S, (True, True))
    result = check(panel(sides=(bar, bar)), PanelLoad(97e6, 24.4e6))
    assert result.information[RP_C202_INFORMATION] == pytest.approx(0.75266, abs=1e-4)


@pytest.mark.parametrize('method', [RP_C201, SEMI_ANALYTICAL])
@pytest.mark.parametrize('face', ['front', 'back'])
def test_a_pressure_left_that_changes_sign_is_checked_on_both_sides(method, face):
    '''Pressure from outside at one end and none at the other, under an even ring compression.'''
    load = PanelLoad(60e6, 20e6, 0.0, (0.0733333333333333e6, 0.12e6, 0.0))
    left = PanelLoad(60e6, 20e6, 0.0, (0.0, 0.12e6, 0.0))
    curved = check(panel(face=face), load, method=method)
    same(curved, check(panel(face=face, cylinder=None), left, method=method), 1e-9)
    each = [check(panel(face=face, cylinder=None), PanelLoad(60e6, 20e6, 0.0, sign * 0.06e6), method=method).uf for sign in (1, -1)]
    assert curved.uf >= max(each) * (1 - 1e-6)


def test_rp_c202_takes_the_highest_compression_and_shear_in_the_panel():
    varying = check(panel(), PanelLoad((90e6, -8e6, 6e6), (20e6, 4e6, -4.8e6), (-5e6, 2e6, -4e6)))        # 83 to 97 and 15.6 to 24.4
    even = check(panel(), PanelLoad(97e6, 24.4e6, 8e6))
    assert varying.information[RP_C202_INFORMATION] == pytest.approx(even.information[RP_C202_INFORMATION], rel=1e-12)


def test_rp_c202_does_not_count():
    '''The plate alone passes as flat, but not with RP-C202: no warning from that, and the result stands.'''
    result = check(panel(False, thickness=0.018), PanelLoad(140e6, 45e6, 30e6))
    assert result.passed and result.information[RP_C202_INFORMATION] > 1
    text, = result.warnings
    assert OPTIMISTIC in text and 'RP-C202' not in text


@pytest.mark.parametrize('changes', [dict(cylinder=Cylinder(1e12, 'front')),
                                     dict(cylinder=Cylinder(1000.0, 'back'), width=1e-3, other_width=1e-3, thickness=1e-4)])
def test_rp_c202_is_left_out_where_it_would_go_through_too_many_stiffeners(monkeypatch, changes):
    '''Its calculation goes through every stiffener round the cylinder, so it would never end.'''
    monkeypatch.setattr(_panels_curved.CylStru, 'get_buckling_results', lambda _self: pytest.fail('started'))
    result = check(panel(**changes), PanelLoad(60e6, 1e3))
    assert result.status == 'calculated' and result.information == {RP_C202_INFORMATION: None}


def test_rp_c202_is_told_for_a_plate_of_any_radius():
    result = check(panel(False, Cylinder(1e12, 'front')), PanelLoad(60e6, 20e6))
    assert 0 < result.information[RP_C202_INFORMATION] < 1


def test_rp_c202_counts_the_edge_in_tension_too():
    '''Tension round the cylinder adds to the equivalent stress of the compression along it.'''
    made = panel(False, thickness=0.050)
    varying = check(made, PanelLoad(190e6, (0.0, 0.0, 380e6)))
    ends = [check(made, PanelLoad(190e6, ring)).information[RP_C202_INFORMATION] for ring in (190e6, -190e6)]
    assert ends[1] > 1 > ends[0]
    assert varying.information[RP_C202_INFORMATION] == pytest.approx(ends[1], rel=1e-12)


@pytest.mark.parametrize('axis, fits', [('front', False), ('back', True)])
def test_flanges_towards_the_axis_have_less_room(axis, fits):
    '''The webs are 0.5 m apart at the plate, but 0.33 m at flanges that are 0.38 m wide.'''
    tee = EdgeStiffener(StiffenerSection('T', hw=0.300, tw=0.020, bf=0.380, tf=0.030), 0.5, (True, True))
    made = panel(length=3.0, width=0.5, thickness=0.040, sides=(tee, tee), cylinder=Cylinder(1.0, axis))
    assert [item.code for item in panel_refusals(made)] == ([] if fits else ['flange-wider-than-panel'])


def section(kind, hw, tw, bf=0.0, tf=0.0):
    return StiffenerSection(kind, hw=hw, tw=tw, bf=bf, tf=tf)


@pytest.mark.parametrize('one, two, radius, width, thickness, fits', [
    (section('L', .3, .02, .31, .05), section('T', .3, .02, .25, .05), 1.0, 0.5, 0.040, False),       # 310 + 125 mm in 315 mm
    (section('L-bulb', .3, .02, .31, .05), section('T', .3, .02, .25, .05), 1.0, 0.5, 0.040, False),
    (section('T', .3, .02, .38, .03), section('T', .3, .02, .20, .03), 1.0, 0.5, 0.040, True),        # 190 + 100 mm in 325 mm
    (section('L', .3, .02, .20, .03), section('L', .3, .02, .20, .03), 1.0, 0.5, 0.040, True),        # both point the same way
    (section('FB', .4, .022), section('FB', .4, .022), 0.45, 0.24, 0.030, False),                     # 22 mm in 19 mm
    (section('FB', .2, .022), section('FB', .4, .022), 0.45, 0.24, 0.030, True),                      # the lower one ends before they meet
    (section('FB', .44, .022), section('FB', .1, .022), 0.45, 0.24, 0.030, False),                    # goes on past the axis
    (section('FB', .5, .02), section('T', .54, .02, .45, .02), 1.0, 0.5, 0.040, False),               # the flange below reaches the bar
    (section('T', .13, .015, .37, .02), section('T', .32, .015, .36, .02), 1.0, 0.4, 0.024, True),    # one flange passes below the other
])
def test_two_stiffeners_towards_the_axis_have_room_for_both(one, two, radius, width, thickness, fits):
    for sides in ((one, two), (two, one)):
        items = tuple(EdgeStiffener(item, 1.1 * width, (True, True)) for item in sides)
        for axis in ('front', 'back'):
            found = [item.code for item in panel_refusals(panel(length=3.0, width=width, thickness=thickness, sides=items,
                                                                cylinder=Cylinder(radius, axis)), SEMI_ANALYTICAL)]
            assert ('flange-wider-than-panel' in found) == (axis == 'front' and not fits)


def test_the_room_agrees_with_points_put_into_both_sections():
    '''A slow check made in another way: does any point of one cross-section lie inside the other?'''
    random = Random(3)
    counted = {True: 0, False: 0}
    for _ in range(300):
        radius, width = random.uniform(0.6, 1.5), random.uniform(0.25, 0.6)
        thickness = max(0.012, width ** 2 / radius / 8)
        sections = []
        for _side in range(2):
            web, bar = random.uniform(0.1, 0.7) * radius, random.random() < 0.4
            sections.append(section('FB', web, 0.02) if bar else section('T', web, 0.012, random.uniform(0.3, 1.2) * width, 0.02))
        turn = width / radius
        nearest = -math.inf         # how deep a point of one lies inside the other
        for one, two, sign in ((*sections, 1), (*reversed(sections), -1)):
            for low, high, half in parts(one, thickness):
                for i in range(41):
                    for j in range(41):
                        depth, side = low + (high - low) * i / 40, half * (j / 20 - 1)
                        x, y = radius - depth, side
                        x, y = x * math.cos(turn) + sign * y * math.sin(turn), -sign * x * math.sin(turn) + y * math.cos(turn)
                        nearest = max(nearest, *(min(radius - x - a, b - radius + x, c - abs(y)) for a, b, c in parts(two, thickness)))
        if -0.012 < nearest < 1e-4:
            continue                # a point inside is certain; too close for this many points to say that there is none
        made = panel(length=3.0, width=width, thickness=thickness * 1.001, cylinder=Cylinder(radius, 'front'),
                     sides=tuple(EdgeStiffener(item, 1.01 * width, (True, True)) for item in sections))
        assert _panels_curved._collide(made, *sections) == (nearest > 0)
        counted[nearest > 0] += 1
    assert min(counted.values()) > 20


def parts(item, thickness):
    '''(least depth, greatest depth, half width) of the web and the flange, with the depth from the middle of the plate.'''
    top = thickness / 2 + item.hw
    return [(thickness / 2, top, item.tw / 2), *([(top, top + item.tf, item.bf / 2)] if item.tf else [])]


@pytest.mark.parametrize('flange, fits', [(0.425, True), (0.435, False)])
def test_a_flange_may_reach_the_line_at_the_far_side_of_the_next_plate(flange, fits):
    '''0.700 m from the axis that line is 0.2165 m away along the flange: 0.700 tan(0.3).'''
    sides = (EdgeStiffener(section('T', .265, .02, flange, .02), 0.30, (True, True)), EdgeStiffener(section('FB', .2, .02), 0.45, (True, True)))
    made = panel(length=3.0, width=0.45, thickness=0.030, sides=sides, cylinder=Cylinder(1.0, 'front'))
    assert [item.code for item in panel_refusals(made, SEMI_ANALYTICAL)] == ([] if fits else ['flange-wider-than-panel'])


@pytest.mark.parametrize('kind', ['L', 'L-bulb'])
@pytest.mark.parametrize('flange, fits', [(0.202, True), (0.206, True), (0.208, False)])
def test_the_flange_of_an_angle_reaches_from_the_other_side_of_its_web(kind, flange, fits):
    '''1.22 tan(0.24 / 1.5) = 196.9 mm from the middle of the web, where the flange reaches its width less 10 mm.'''
    sides = (EdgeStiffener(section(kind, .25, .02, flange, .02), 0.24, (True, True)), 'girder')
    made = panel(length=3.0, width=0.42, thickness=0.020, sides=sides, cylinder=Cylinder(1.5, 'front'))
    assert [item.code for item in panel_refusals(made, SEMI_ANALYTICAL)] == ([] if fits else ['flange-wider-than-panel'])


def test_a_flange_wider_than_the_panel_is_refused_as_in_a_flat_one():
    sides = tuple(EdgeStiffener(section('T', web, .015, flange, .02), 0.5, (True, True)) for web, flange in ((.13, .44), (.32, .36)))
    for cylinder in (None, Cylinder(1.0, 'front')):
        made = panel(length=3.0, width=0.4, thickness=0.036, sides=sides, cylinder=cylinder)
        assert 'flange-wider-than-panel' in [item.code for item in panel_refusals(made, SEMI_ANALYTICAL)]


@pytest.mark.parametrize('radius', [1e9, 1e17, 1.7e308])
def test_stiffeners_have_the_room_of_a_flat_panel_on_a_huge_cylinder(radius):
    assert not panel_refusals(panel(cylinder=Cylinder(radius, 'front')))
    wide = tuple(EdgeStiffener(section('T', .3, .02, flange, .02), 0.9, (True, True)) for flange in (.78, .80))
    assert _panels_curved._collide(panel(cylinder=Cylinder(radius, 'front')), *(item.section for item in wide))


def test_rp_c202_is_also_calculated_between_the_ends():
    '''The highest value is where the axial stress is 10 MPa, and it varies from 5 to 25.'''
    bar = EdgeStiffener(section('FB', .18, .012), 0.55, (True, True))
    made = panel(length=2.4, width=0.55, thickness=0.018, sides=(bar, bar), cylinder=Cylinder(8.0, 'front'))
    varying, inside = (check(made, PanelLoad(along, 72e6)).information[RP_C202_INFORMATION] for along in ((15e6, 20e6, 0.0), 10e6))
    assert varying >= inside > 1


def test_a_radius_beyond_all_numbers_only_loses_the_information():
    result = check(panel(False, Cylinder(1e306, 'front')), PanelLoad(60e6, 20e6))
    assert result.status == 'calculated' and result.information == {RP_C202_INFORMATION: None}


@pytest.mark.parametrize('method', [RP_C201, SEMI_ANALYTICAL])
def test_a_load_out_of_range_does_not_stop_the_others(method):
    ordinary = PanelLoad(60e6, 20e6, 0.0, 0.05e6)
    first, refused, last = check_panel(panel(), [ordinary, PanelLoad(0.0, 20e6, 0.0, -1e12), ordinary], method=method)
    assert first.uf == last.uf == check(panel(), ordinary, method=method).uf
    assert refused.status == 'refused' and refused.uf is None and refused.method == method and refused.refusals[0].code == 'no-result'


def test_a_panel_that_rp_c202_gives_nothing_for_is_still_checked(monkeypatch):
    def fails(_self):
        raise ZeroDivisionError
    before = check(panel(), PanelLoad(60e6, 20e6))
    monkeypatch.setattr(_panels_curved.CylStru, 'get_buckling_results', fails)
    result = check(panel(), PanelLoad(60e6, 20e6))
    assert result.uf == before.uf and result.information == {RP_C202_INFORMATION: None}


@pytest.mark.parametrize('stiffened, method, advised', [(True, RP_C201, 'semi-analytical method is recommended'), (True, SEMI_ANALYTICAL, ''),
                                                        (False, RP_C201, ''), (False, SEMI_ANALYTICAL, 'DNV-RP-C201 is recommended')])
def test_the_result_says_what_it_is_and_which_method_is_recommended(stiffened, method, advised):
    result = check(panel(stiffened), PanelLoad(60e6, 20e6), method=method)
    assert result.method == method and 'curved panel' in result.notes[0]
    assert (advised in ' '.join(result.notes[1:])) if advised else len(result.notes) == 1
    assert 'the shell as a whole, its ring girders and columns' in result.not_checked


OPTIMISTIC = 'too optimistic'


def warned(made, load, **options):
    return [text for text in check(made, load, **options).warnings if OPTIMISTIC in text]


@pytest.mark.parametrize('load', [
    PanelLoad(100e6, 45e6, 40e6, 0.300e6),                      # 1.16 of the collapse load of the shell model
    PanelLoad(100e6, 20e6, 20e6, 0.164e6),                      # the least part round the cylinder in the comparisons above 1.05
    PanelLoad(20e6, 100e6),
    PanelLoad((-10e6, 40e6, 0.0), (5e6, 0.0, 20e6)),            # compression in a part of the panel only
    PanelLoad((0.0, 0.0, -160e6), (10e6, 0.0, 60e6)),           # both only between the sides: 80 to -80 and -20 to 40 MPa
    PanelLoad((0.0, 160e6, 0.0), (10e6, -60e6, 0.0)),           # the same between the ends
    PanelLoad(100e6, 5e6),
    PanelLoad(5e6, 100e6),
])
def test_a_plate_with_compression_both_ways_has_a_warning_for_dnv_rp_c201(load):
    plate = panel(False, sides=('plate', 'plate'), ends=('plate', 'plate'))
    text, = warned(plate, load)
    assert '16 %' in text and '22 %' in text
    assert not warned(plate, load, method=SEMI_ANALYTICAL)
    assert not warned(replace(plate, cylinder=None), load)
    assert not warned(panel(), load)                            # with stiffeners


@pytest.mark.parametrize('load', [
    PanelLoad(100e6, 0.0, 40e6, 0.1e6),
    PanelLoad(100e6, 1e6, 40e6, 0.1e6),                         # next to nothing round the cylinder
    PanelLoad(1e6, 60e6),
    PanelLoad(100e6, -45e6, 40e6, -0.1e6),
    PanelLoad(-100e6, 45e6, 0.0, 0.1e6),
    PanelLoad(100e6, 4.99e6),
    PanelLoad(4.99e6, 100e6),
    PanelLoad((0.0, 0.0, -160e6), (-5e6, 0.0, 30e6)),           # each at its own side: 80 to -80 and -20 to 10 MPa
    PanelLoad((0.0, -160e6, 0.0), (-5e6, 30e6, 0.0)),           # each at its own end
    PanelLoad((50e6, 0.0, 100e6), 1e6),                         # next to nothing round the cylinder, also where the other is as low
    PanelLoad(0.0, 0.0, 100e6),
    PanelLoad(),
])
def test_one_compression_alone_has_no_such_warning(load):
    assert not warned(panel(False), load)


def test_the_warning_changes_no_number(monkeypatch):
    load = PanelLoad(100e6, 45e6, 40e6, 0.300e6)
    told = check(panel(False), load)
    monkeypatch.setattr(_panels_curved, '_BOTH_WAYS', 2.0)
    quiet = check(panel(False), load)
    assert len(told.warnings) == len(quiet.warnings) + 1 and replace(told, warnings=quiet.warnings) == quiet
