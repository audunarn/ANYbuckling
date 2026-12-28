'''An invalid number in one usage factor must not disappear when the largest of several is reported.'''
import math
import sys

import numpy as np
import pytest

from anybuckling import CylStru, FlatStru
from anybuckling.panels import EdgeStiffener, Panel, PanelLoad, StiffenerSection, check_panel
from anybuckling.members import MemberSection, ec3
from anybuckling.prescriptive import cylinders, plates

NAN, INF = math.nan, math.inf


def flat(domain='Flat plate, stiffened', support='Continuous', **stresses):
    made = FlatStru(domain)
    made.set_material(355, 210000, 1.15, 0.3)
    made.set_plate_geometry(700, 12, 3000)
    if 'unstiffened' not in domain:
        made.set_stiffener(200, 8, 100, 10, 'T')
    if 'girder' in domain:
        made.set_girder(500, 10, 200, 15, 'T', spacing=3000, span=9000)
    made.set_stresses(**{**dict(pressure=0.01, sigma_x1=60, sigma_x2=-60, sigma_y1=20, sigma_y2=20, tau_xy=5), **stresses})
    made.set_buckling_parameters(stiffener_support=support, girder_support=support)
    return made


@pytest.mark.parametrize('values, largest', [
    ([1.0, 2.0], 2.0), ([NAN, 2.0], NAN), ([2.0, NAN], NAN), ([1.0, NAN, 3.0], NAN), ([INF, NAN], NAN), ([0, INF], INF), ([0, -1.0], 0)])
def test_the_largest_of_several_keeps_an_invalid_number(values, largest):
    for given in (values, iter(values)):
        found = plates._largest(given)
        assert math.isnan(found) if math.isnan(largest) else found == largest


@pytest.mark.parametrize('values, smallest', [([2, 1.0], 1.0), ([NAN, 2.0], NAN), ([1, NAN], NAN), ([INF, 1], 1)])
def test_the_smallest_of_several_keeps_an_invalid_number(values, smallest):
    for given in (values, iter(values)):
        found = plates._smallest(given)
        assert math.isnan(found) if math.isnan(smallest) else found == smallest


@pytest.mark.parametrize('domain, support, sigma_y, part, name', [
    ('Flat plate, unstiffened', 'Continuous', 20, 'Plate', 'Plate buckling'),
    ('Flat plate, stiffened', 'Continuous', 20, 'Stiffener', 'Overpressure plate side'),
    ('Flat plate, stiffened with girder', 'Continuous', 20, 'Girder', 'Overpressure plate side'),
    ('Flat plate, stiffened with girder', 'Continuous', -20, 'Girder', 'Overpressure girder side')])
def test_an_invalid_resistance_is_not_replaced_by_another(monkeypatch, domain, support, sigma_y, part, name):
    made = flat(domain, support, sigma_y1=sigma_y, sigma_y2=sigma_y)
    assert math.isfinite(made.get_buckling_results()[part][name])
    monkeypatch.setattr(plates, '_smallest', lambda values: NAN)
    assert math.isnan(made.get_buckling_results()[part][name])


def spoiled(function, call, key):
    '''The function, with an invalid number under key in one of its calls (0 is the first).'''
    calls = []

    def wrapped(*args, **options):
        result = function(*args, **options)
        if len(calls) == call:
            result[key] = NAN
        calls.append(key)
        return result
    return wrapped


@pytest.mark.parametrize('call', [0, 1])
@pytest.mark.parametrize('method, domain, support, key, part, name', [
    ('stiffened_panel', 'Flat plate, stiffened', 'Continuous', 'UF Plate side', 'Stiffener', 'Overpressure plate side'),
    ('stiffened_panel', 'Flat plate, stiffened', 'Continuous', 'UF Stiffener side', 'Stiffener', 'Overpressure stiffener side'),
    ('stiffened_panel', 'Flat plate, stiffened', 'Continuous', 'UF Plate resistance', 'Stiffener', 'Resistance between stiffeners'),
    ('stiffened_panel', 'Flat plate, stiffened', 'Continuous', 'UF Shear force', 'Stiffener', 'Shear capacity'),
    ('stiffened_panel', 'Flat plate, stiffened', 'Sniped', 'UF sniped end plate', 'Local buckling', 'Sniped end plate yield'),
    ('girder', 'Flat plate, stiffened with girder', 'Continuous', 'UF Cont. plate side', 'Girder', 'Overpressure plate side')])
def test_both_stress_sides_count(monkeypatch, call, method, domain, support, key, part, name):
    made = flat(domain, support)
    assert math.isfinite(made.get_buckling_results()[part][name])
    monkeypatch.setattr(made._FlatStructure, method, spoiled(getattr(made._FlatStructure, method), call, key))
    assert math.isnan(made.get_buckling_results()[part][name])


@pytest.mark.parametrize('key', ['UF Pnt. 5  Lateral loaded plates', 'UF sjsd', 'UF membrane yield', 'UF Longitudinal stress',
                                 'UF transverse stresses', 'UF Shear stresses', 'UF Combined stresses'])
def test_every_check_of_the_plate_counts(monkeypatch, key):
    made = flat('Flat plate, unstiffened')
    assert math.isfinite(made.get_buckling_results()['Plate']['Plate buckling'])
    monkeypatch.setattr(made._FlatStructure, 'unstiffened_plate_buckling', spoiled(made._FlatStructure.unstiffened_plate_buckling, 0, key))
    assert math.isnan(made.get_buckling_results()['Plate']['Plate buckling'])


@pytest.mark.parametrize('root', [2, 0])
def test_both_directions_of_the_pressure_resistance_count(monkeypatch, root):
    made, real, lines = flat('Flat plate, unstiffened', pressure=0.01), math.sqrt, []

    def one_invalid(value):
        frame = sys._getframe(1)
        if frame.f_code.co_name != 'pressure_resistance':
            return real(value)
        lines.append(None)
        return NAN if len(lines) % 3 == root else real(value)         # the 1st is von Mises, the 2nd psi_x and the 3rd psi_y
    assert math.isfinite(made.get_buckling_results()['Plate']['Plate buckling'])
    monkeypatch.setattr(plates.math, 'sqrt', one_invalid)
    result = made.get_buckling_results()['Plate']['Plate buckling']
    assert lines and not result <= 1


@pytest.mark.parametrize('place', range(4))
@pytest.mark.parametrize('force', [-1.0, 1.0])
def test_every_interaction_equation_counts(place, force):
    def equations(z):
        values = [0.5 + 0.1 * z, 0.6 - 0.1 * z, 0.3, 0.2]
        values[place] = NAN
        return values
    assert math.isnan(plates._z_star_usage(equations, force, -1.0, 1.0))


@pytest.mark.parametrize('invalid', [lambda z: z == -1, lambda z: z == 1, lambda z: -1 < z < 1])
def test_every_place_of_z_star_counts(invalid):
    def equations(z):
        return [0.5 + 0.1 * z, NAN if invalid(z) else 0.5 - 0.1 * z]
    assert math.isnan(plates._z_star_usage(equations, 1.0, -1.0, 1.0))


def test_the_exact_ends_of_z_star_count():
    for end in (-0.2, 0.1):                 # -0.2 + 1.0 * 0.3 is not exactly 0.1
        assert math.isnan(plates._z_star_usage(lambda z: [0.6, NAN if z == end else 0.5], 1.0, -0.2, 0.1))


@pytest.mark.parametrize('method, domain, support, key', [
    ('unstiffened_plate_buckling', 'Flat plate, unstiffened', 'Continuous', 'UF membrane yield'),
    ('stiffened_panel', 'Flat plate, stiffened', 'Sniped', 'UF sniped end plate'),
    ('stiffened_panel', 'Flat plate, stiffened', 'Continuous', 'UF Plate resistance'),
    ('stiffened_panel', 'Flat plate, stiffened', 'Sniped', 'UF simply supported plate side'),
    ('stiffened_panel', 'Flat plate, stiffened', 'Sniped', 'UF simply supported stf side'),
    ('girder', 'Flat plate, stiffened with girder', 'Sniped', 'UF Simplified plate side'),
    ('girder', 'Flat plate, stiffened with girder', 'Sniped', 'UF Simplified girder side')])
@pytest.mark.parametrize('side, pressure, sigma_y', [('both sides', 0.0, 20), ('both sides', 0.03, 20), ('plate side', 0.03, 100)])
def test_each_usage_factor_of_several_equations_keeps_it(monkeypatch, method, domain, support, key, side, pressure, sigma_y):
    made, found = flat(domain, support, pressure=pressure, sigma_y1=sigma_y, sigma_y2=sigma_y), []
    made.set_buckling_parameters(pressure_side=side)
    calculate = getattr(made._FlatStructure, method)

    def noted(*args, **options):
        found.append(calculate(*args, **options)[key])
        return calculate(*args, **options)
    monkeypatch.setattr(made._FlatStructure, method, noted)
    made.get_buckling_results()
    assert found and not any(math.isnan(value) for value in found)
    found.clear()
    monkeypatch.setattr(plates, '_largest', lambda values: NAN)     # max() in its place would not notice
    made.get_buckling_results()
    assert found and all(math.isnan(value) for value in found)


def test_an_optimising_run_that_is_not_stopped_keeps_it(monkeypatch):
    made = flat(sigma_x1=20, sigma_x2=20)._FlatStructure
    assert math.isfinite(made.plate_buckling(optimizing=True)['Plate']['Plate buckling'])
    monkeypatch.setattr(made, 'unstiffened_plate_buckling', spoiled(made.unstiffened_plate_buckling, 0, 'UF membrane yield'))
    assert math.isnan(made.plate_buckling(optimizing=True)['Plate']['Plate buckling'])


@pytest.mark.parametrize('moment', [-1.0, 1.0])
def test_the_section_in_tension_counts(moment):
    for given in ((NAN, moment, 2.0, 2.0, 2.0), (0.5, moment, NAN, NAN, 2.0), (0.5, moment, 2.0, 2.0, NAN)):
        assert math.isnan(plates._tension_section_usage(*given))


@pytest.mark.parametrize('place', ['_flange_width', '_web_height'])
def test_the_local_check_of_the_stiffener_keeps_it(monkeypatch, place):
    stiffener = flat()._FlatStructure._Stiffener
    assert math.isfinite(stiffener.buckling_local_stiffener()[1])
    monkeypatch.setattr(stiffener, place, NAN)
    acceptable, usage = stiffener.buckling_local_stiffener()
    assert not acceptable and math.isnan(usage)


def test_a_panel_with_an_invalid_number_is_refused(monkeypatch):
    side = EdgeStiffener(StiffenerSection('T', 0.2, 0.008, 0.1, 0.01), 0.7, (True, True))
    panel, load = Panel(3.0, 0.7, 0.012, ('girder', 'girder'), (side, side), 210e9, 0.3, 355e6), PanelLoad((0, 0, 120e6), 20e6)
    assert check_panel(panel, [load])[0].status == 'calculated'
    calculate = plates.AllStructure.stiffened_panel
    seen = []

    def second_side_invalid(self, *args, **options):
        result = calculate(self, *args, **options)
        if len(seen) % 2:
            result['UF Plate side'] = NAN
        seen.append(None)
        return result
    monkeypatch.setattr(plates.AllStructure, 'stiffened_panel', second_side_invalid)
    result, = check_panel(panel, [load])
    assert result.status == 'refused' and result.uf is None and [item.code for item in result.refusals] == ['no-valid-number']


@pytest.mark.parametrize('domain, used', [
    ('Unstiffened shell', {'cylinder_strength'}), ('Unstiffened panel', {'panel_strength'}),
    ('Longitudinal Stiffened shell', {'panel_strength', 'stiffener_strength'}),
    ('Longitudinal Stiffened panel', {'panel_strength', 'stiffener_strength'})])
def test_every_point_of_a_shell_counts(cylinder_builder, monkeypatch, domain, used):
    real, calls, wrong = cylinders.CylinderAndCurvedPlate._shell_strength, [], [None]

    def one_invalid(self, *args):               # some points are calculated twice, so a point is known by its stresses
        point, around = (sys._getframe(1).f_code.co_name, *args), sys._getframe(2).f_locals
        if 'points' not in around or any(around['pt'] is item for item in around['points']):
            calls.append(point)                 # another point only gives the largest compression, not a usage factor
        return {**real(self, *args), **({'UF': NAN} if point == wrong[0] else {})}
    monkeypatch.setattr(cylinders.CylinderAndCurvedPlate, '_shell_strength', one_invalid)
    made = cylinder_builder(domain)
    made.set_stresses(sasd=-100, smsd=20, tQsd=30, shsd=-3)
    made.get_buckling_results()
    points = [point for point in dict.fromkeys(calls) if point[0] in used]
    assert {point[0] for point in points} == used and len(points) > len(used) - ('shell' not in domain)
    for wrong[0] in points:
        with pytest.raises(ValueError, match='not a number'):
            made.get_buckling_results()


def member():
    section = MemberSection.rolled_i(.3, .15, .0071, .0107, .015)
    return ec3.check_ec3(section, fy=355e6, length=4.0, buckling_length_y=4.0, buckling_length_z=4.0, buckling_length_t=4.0,
                         N=-100e3, My=(20e3, 20e3), Mz=(2e3, 2e3))


def test_the_worst_result_keeps_an_invalid_number():
    results = [{'UF': 1.0}, {'UF': NAN}, {'UF': 2.0}]
    assert math.isnan(cylinders._worst(results)['UF']) and cylinders._worst(iter(results[::2])) is results[2]


@pytest.mark.parametrize('name, call', [('reduction_factor', 0), ('reduction_factor', 1), ('_interaction_factors', 0)])
def test_every_check_of_a_member_counts(monkeypatch, name, call):
    real, calls = getattr(ec3, name), []

    def one_invalid(*args, **options):
        calls.append(None)
        result = real(*args, **options)
        return result if len(calls) != call + 1 else (NAN,) * 4 if isinstance(result, tuple) else NAN
    assert member().status == 'calculated'
    monkeypatch.setattr(ec3, name, one_invalid)
    with pytest.raises(ValueError, match='outside the range of numbers'):
        member()


def cylinder_with(cylinder_builder, domain, **stresses):
    made = cylinder_builder(domain)
    made.set_stresses(**{'sasd': -20, 'smsd': 5, 'tQsd': 1, 'shsd': 0, **stresses})
    return made


@pytest.mark.parametrize('domain, owner, name', [
    ('Longitudinal Stiffened shell', cylinders.Structure, 'get_torsional_moment_venant'),
    ('Ring Stiffened shell', cylinders.Structure, 'get_torsional_moment_venant'),
    ('Ring Stiffened shell', cylinders.Structure, 'get_moment_of_intertia'),
    ('Ring Stiffened shell', cylinders.Structure, 'get_cross_section_area'),
    ('Ring Stiffened shell', cylinders.CylinderAndCurvedPlate, '_ring_stress_alpha'),
    ('Ring Stiffened shell', cylinders.CylinderAndCurvedPlate, '_maximum_axial_compression'),
    ('Unstiffened shell', cylinders.CylinderAndCurvedPlate, '_unstiffened_shell_fak'),
    ('Longitudinal Stiffened shell', cylinders.CylinderAndCurvedPlate, 'get_Itot')])
@pytest.mark.parametrize('optimizing', [False, True])
def test_a_step_with_an_invalid_number_stops_the_cylinder(cylinder_builder, monkeypatch, domain, owner, name, optimizing):
    """An invalid number compared with a limit is on neither side of it, so each step stops with its own."""
    made = cylinder_with(cylinder_builder, domain)
    made.get_buckling_results()
    kind = {staticmethod: staticmethod, classmethod: classmethod}.get(type(owner.__dict__[name]), lambda given: given)
    monkeypatch.setattr(owner, name, kind(lambda *args, **options: NAN))
    with pytest.raises(ValueError, match='not a number'):
        made._CylinderMain.get_utilization_factors(optimizing=optimizing)


@pytest.mark.parametrize('call', [0, 1])
@pytest.mark.parametrize('minor', [False, True])
def test_every_part_of_a_member_counts(monkeypatch, call, minor):
    section, calls, real = MemberSection.welded_i(.3, .3, .0225, .033), [], ec3._cross_section_factor

    def one_invalid(*args):
        calls.append(None)
        return NAN if len(calls) == call + 1 else real(*args)
    monkeypatch.setattr(ec3, '_cross_section_factor', one_invalid)
    parts = [(1e4, 1.0, False), (2e4, .9, minor)]
    with pytest.raises(ValueError, match='outside the range of numbers'):
        ec3._section_with_shear_lag(section, True, 355e6, 1e5, parts, [(0.0, 1.0, False)])


def test_the_moments_and_lengths_of_a_member_count():
    section = MemberSection.rolled_i(.3, .15, .0071, .0107, .015)
    with pytest.raises(ValueError, match='outside the range of numbers'):
        ec3._moment_with_shear_lag(section, 'y', True, [(1e4, 1.0, False), (NAN, 1.0, False)], section.Wpl_y)
    with pytest.raises(ValueError, match='outside the range of numbers'):
        ec3._shear_lag(NAN, 1e4, 2e4, 0.0, 4.0)


def cylinder(domain='Unstiffened panel', fy=355, E=210000, radius=6500, thickness=19, rings=3300, spacing=700, axial=-80, pressure=0):
    made = CylStru(calculation_domain=domain)
    made.set_material(mat_yield=fy, emodule=E, material_factor=1.15, poisson=0.3)
    made.set_imperfection()
    made.set_fabrication_method()
    made.set_end_cap_pressure_included_in_stress(False)
    made.set_uls_or_als()
    made.set_length_between_girder(val=3300)
    made.set_panel_spacing(val=spacing)
    made.set_shell_geometry(radius=radius, thickness=thickness, tot_length_of_shell=20000, distance_between_rings=rings)
    if 'Long' in domain:
        made.set_longitudinal_stiffener(hw=200, tw=12, bf=80, tf=16, spacing=spacing, stf_type='T')
    made.set_shell_buckling_parmeters()
    made.set_stresses(sasd=axial, smsd=0, tQsd=0, tTsd=0, psd=pressure, shsd=0)
    return made._CylinderMain


BEYOND = dict(E=1e200, radius=1e154, thickness=1e-10, rings=1e153, spacing=1e153, axial=1)


@pytest.mark.parametrize('optimizing', [False, True])
@pytest.mark.parametrize('beyond', [
    dict(domain='Unstiffened shell', fy=1e154, axial=1),            # inf - inf in a root
    BEYOND, {name: np.longdouble(value) for name, value in BEYOND.items()},                         # inf * 0 in the strengths in shear
    dict(E=np.float32(210000), thickness=1e-6, spacing=1e17, axial=1)])
def test_an_input_that_gives_an_invalid_number_does_not_pass(beyond, optimizing):
    '''These four passed, because the invalid number belonged to a stress of zero or was compared with another one.'''
    with pytest.raises(ValueError, match='not a number'):
        cylinder(**beyond).get_utilization_factors(optimizing=optimizing)


@pytest.mark.parametrize('optimizing', [False, True])
def test_an_invalid_limit_for_the_web_of_a_ring_does_not_pass(optimizing):
    '''float32 ends near 1e38, and a comparison with an invalid limit counted as satisfied.'''
    def ring(number):
        made = CylStru(calculation_domain='Ring Stiffened shell')
        made.set_material(mat_yield=number(1e23), emodule=number(6e25), material_factor=1.15, poisson=0.3)
        made.set_imperfection()
        made.set_fabrication_method()
        made.set_end_cap_pressure_included_in_stress(False)
        made.set_uls_or_als()
        made.set_length_between_girder(val=2e7)
        made.set_panel_spacing(val=700)
        made.set_shell_geometry(radius=3e6, thickness=1e4, tot_length_of_shell=2e7, distance_between_rings=5e5)
        made.set_ring_stiffener(hw=5e5, tw=2e4, bf=9e5, tf=1e5, stf_type='T', spacing=5e5)
        made.set_shell_buckling_parmeters()
        made.set_stresses(sasd=0, smsd=0, tQsd=0, tTsd=0, psd=0, shsd=0)
        return made._CylinderMain.get_utilization_factors(optimizing=optimizing)

    found = ring(float)
    assert found[:2] == (False, 'Stiffener check') if optimizing else found['Stiffener check']['ring stiffener'] is False
    with pytest.raises(ValueError, match='not a number'):
        ring(np.float32)


def test_the_shell_alone_does_not_pass_either():
    with pytest.raises(ValueError, match='not a number'):
        cylinder(**BEYOND).unstiffened_shell()


@pytest.mark.parametrize('change', [dict(), dict(axial=0), dict(axial=-1e-300), dict(pressure=-1e-30), dict(radius=1e6), dict(thickness=0.01)])
def test_ordinary_and_tiny_loads_are_not_refused(change):
    assert cylinder(**change).get_utilization_factors()


@pytest.mark.parametrize('moment, radius, length', [(1e-16, 4000, 5000), (0, 4000.0000000000005, 100000)])
def test_a_cone_with_a_tiny_moment_or_angle_is_calculated(moment, radius, length):
    def use(moment, radius):
        made = CylStru(calculation_domain='Unstiffened conical shell')
        made.set_material(mat_yield=355, emodule=210000, material_factor=1.15, poisson=0.3)
        made.set_conical_shell_geometry(r1=4000, r2=radius, length=length, thickness=20)
        made.set_conical_forces(Nsd=-2000, M2sd=moment, psd=-0.1)
        return made._CylinderMain.get_utilization_factors()['Unstiffened conical shell']

    assert use(moment, radius) == pytest.approx(use(0, 4000), rel=1e-6) and use(0, 4000) > 0


@pytest.mark.parametrize('strength', [
    lambda: cylinders.CylinderAndCurvedPlate._unstiffened_shell_fak(1e154, 200.0, 5.0, 0.0),
    lambda: cylinders.CylinderAndCurvedPlate._maximum_axial_compression(1e154, 200.0, 200.0, 5.0, 100.0, 0.0, 0.0, 0.0, 0.0)])
def test_an_invalid_strength_of_the_shell_is_not_zero(strength):
    with pytest.raises(ValueError, match='not a number'):
        strength()
