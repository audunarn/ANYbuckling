'''Panels on a cylinder in anybuckling.panels.'''
import math
from dataclasses import replace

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


def test_rp_c202_takes_the_highest_compression_and_shear_in_the_panel():
    varying = check(panel(), PanelLoad((90e6, -8e6, 6e6), (20e6, 4e6, -4.8e6), (-5e6, 2e6, -4e6)))
    even = check(panel(), PanelLoad(97e6, 24.4e6, 8e6))
    assert varying.information[RP_C202_INFORMATION] == pytest.approx(even.information[RP_C202_INFORMATION], rel=1e-12)


def test_rp_c202_does_not_count():
    '''The plate alone passes as flat, but not with RP-C202: no warning, and the result stands.'''
    result = check(panel(False, thickness=0.018), PanelLoad(140e6, 45e6, 30e6))
    assert result.passed and result.information[RP_C202_INFORMATION] > 1 and result.warnings == ()


def test_rp_c202_is_left_out_where_the_cylinder_is_as_good_as_flat():
    '''Its calculation goes through every stiffener round the cylinder, so it would never end.'''
    told = [check(panel(cylinder=Cylinder(radius, 'front')), PanelLoad(60e6, 20e6)).information[RP_C202_INFORMATION] for radius in (1000.0, 1000.1)]
    assert told[0] > 0 and told[1] is None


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
