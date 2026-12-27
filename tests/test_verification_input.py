'''
Regression tests for the input-handling findings of the 2026-12-27 verification
(A3, A4, A6, A10, B8, B4, B6). Expected values come from physical equivalence
(the same model entered in another way), hand formulas or DNV clauses.
'''
import math
import warnings

import pytest

from anybuckling import CylStru, FlatStru

SA = 'SemiAnalytical S3/U3'
RP = 'DNV-RP-C201 - prescriptive'
INF = float('inf')
NAN = float('nan')


def _flat(domain='Flat plate, stiffened', s=600.0, t=10.0, span=3000.0, x=135.0, p=0.0, fy=355.0, gm=1.15,
          stiffener=True, stf_spacing='same', method=SA, support=None, puls_end=None, stf=(250, 10, 100, 15, 'T')):
    o = FlatStru(domain)
    o.set_material(mat_yield=fy, emodule=210000, material_factor=gm, poisson=0.3)
    o.set_plate_geometry(spacing=s, thickness=t, span=span)
    o.set_stresses(pressure=p, sigma_x1=x, sigma_x2=x)
    if stiffener and domain != 'Flat plate, unstiffened':
        hw, tw, bf, tf, kind = stf
        keywords = {} if stf_spacing is None else {'spacing': s if stf_spacing == 'same' else stf_spacing}
        o.set_stiffener(hw=hw, tw=tw, bf=bf, tf=tf, stf_type=kind, **keywords)
    keywords = {} if support is None else {'stiffener_support': support}
    o.set_buckling_parameters(calculation_method=method, buckling_acceptance='ultimate', **keywords)
    if puls_end is not None:
        o.set_puls_parameters(stiffener_end=puls_end)
    return o


def _results(panel):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return panel.get_buckling_results()


def _uf(panel):
    r = _results(panel)
    return r['buckling UF'], r['ultimate UF']


# ---------------------------------------------------------------- A3 sniped support

def test_a3_stiffener_support_reaches_the_semi_analytical_method():
    via_buckling = _uf(_flat(support='Sniped'))
    via_puls = _uf(_flat(puls_end='Sniped'))
    assert via_buckling == via_puls
    assert via_buckling != _uf(_flat())


def _supports(panel):
    return panel._FlatStructure.stf_end_support, panel.Stiffeners.get_puls_stf_end()


def test_a3_support_is_kept_by_later_calls():
    expected = _uf(_flat(support='Sniped'))
    assert expected != _uf(_flat())
    panel = _flat(support='Sniped')
    panel.set_buckling_parameters()
    panel.set_puls_parameters()
    assert _supports(panel) == ('Sniped', 'Sniped')
    assert _uf(panel) == expected

    panel = _flat(puls_end='Sniped')
    panel.set_buckling_parameters(calculation_method=SA)
    panel.set_puls_parameters(puls_boundary='Int')
    assert _uf(panel) == expected


def test_a3_last_explicit_value_wins_and_prescriptive_keeps_sniped():
    panel = _flat(support='Sniped')
    panel.set_buckling_parameters(stiffener_support='Continuous')
    assert _uf(panel) == _uf(_flat())

    sniped = _results(_flat(method=RP, support='Sniped'))['Stiffener']
    panel = _flat(method=RP, support='Sniped')
    panel.set_buckling_parameters()
    assert _results(panel)['Stiffener'] == sniped


def test_a3_set_puls_parameters_leaves_the_prescriptive_field():
    panel = _flat(method=RP, puls_end='Sniped')
    assert _results(panel)['Stiffener'] == _results(_flat(method=RP))['Stiffener']


def test_a3_girder_support_is_kept():
    def build():
        o = _flat('Flat plate, stiffened with girder', method=RP)
        o.set_girder(span=10000)
        return o

    panel = build()
    panel.set_buckling_parameters(girder_support='Sniped')
    sniped = _results(panel)['Girder']
    assert sniped != _results(build())['Girder']
    panel.set_buckling_parameters()
    assert _results(panel)['Girder'] == sniped


# ---------------------------------------------------------------- A4 stiffener spacing

def _provisions(panel):
    panel.set_fixation_parameters()
    return panel.get_special_provisions_results()


@pytest.mark.parametrize('method', [SA, RP])
def test_a4_omitted_stiffener_spacing_is_the_plate_spacing(method):
    panel = _flat(s=800, x=145, stf_spacing=None, method=method)
    assert panel.Stiffeners.spacing == pytest.approx(800)
    omitted = _results(panel)
    assert panel.Stiffeners.spacing == pytest.approx(800)
    repeated = _results(_flat(s=800, x=145, method=method))
    assert omitted == repeated


def test_a4_omitted_spacing_follows_later_plate_geometry():
    panel = _flat(s=600, stf_spacing=None)
    panel.set_plate_geometry(spacing=800, thickness=10, span=3000)
    assert _uf(panel) == _uf(_flat(s=800))
    assert _provisions(panel) == _provisions(_flat(s=800))
    assert panel.Stiffeners.spacing == pytest.approx(800)


@pytest.mark.parametrize('method', [SA, RP])
def test_a4_differing_spacing_warns_and_uses_the_plate_spacing(method):
    panel = _flat(s=800, stf_spacing=600, method=method)
    with pytest.warns(UserWarning, match=r'600.*800') as record:
        result = panel.get_buckling_results()
    assert len([w for w in record if issubclass(w.category, UserWarning)]) == 1
    assert result == _results(_flat(s=800, method=method))


def test_a4_special_provisions_use_the_plate_spacing():
    panel = _flat(s=800, stf_spacing=600, p=0.1)
    with pytest.warns(UserWarning, match=r'600.*800'):
        result = _provisions(panel)
    assert result == _provisions(_flat(s=800, p=0.1))


def test_a4_equal_spacing_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        _flat(s=800).get_buckling_results()


# ---------------------------------------------------------------- A6 flat bars

@pytest.mark.parametrize('kind', ['FB', 'Flatbar', 'F'])
@pytest.mark.parametrize('method', [SA, RP])
def test_a6_flat_bar_ignores_flange_input(kind, method):
    def build(**flange):
        o = _flat(stiffener=False, x=100, s=700, t=12, span=4000, method=method)
        o.set_stiffener(hw=200, tw=12, stf_type=kind, **flange)
        return o

    default = build()
    assert (default.Stiffeners.b, default.Stiffeners.tf) == (0, 0)
    bare = _flat(s=700, t=12, span=4000, x=100, method=method, stf=(200, 12, 0, 0, 'FB'))
    assert _results(default) == _results(bare)
    assert _results(build(bf=90, tf=20)) == _results(bare)


def test_a6_flat_bar_girder():
    def build(**flange):
        o = _flat('Flat plate, stiffened with girder', method=RP)
        o.set_girder(hw=400, tw=20, stf_type='FB', span=8000, **flange)
        return o

    assert (build().Girder.b, build().Girder.tf) == (0, 0)
    assert _results(build()) == _results(build(bf=0, tf=0))


@pytest.mark.parametrize('setter, attribute', [('set_longitudinal_stiffener', 'LongStfObj'),
                                               ('set_ring_stiffener', 'RingStfObj'),
                                               ('set_ring_girder', 'RingFrameObj')])
def test_a6_flat_bar_cylinder_stiffeners(setter, attribute):
    domain = 'Longitudinal Stiffened shell' if attribute == 'LongStfObj' else \
        'Orthogonally Stiffened shell' if attribute == 'RingFrameObj' else 'Ring Stiffened shell'
    cyl = CylStru(domain)
    cyl.set_shell_geometry(radius=5000, thickness=20, distance_between_rings=3000, tot_length_of_shell=20000)
    getattr(cyl, setter)(hw=200, tw=12, stf_type='FB')
    stiffener = getattr(cyl._CylinderMain, attribute)
    assert (stiffener.b, stiffener.tf) == (0, 0)


# ---------------------------------------------------------------- A10 force loads

def _cyl(domain='Unstiffened shell', r=2000.0, t=20.0, l=3000.0, total=18000.0):
    c = CylStru(domain)
    c.set_material(355, 210000, 1.15, 0.3)
    c.set_imperfection()
    c.set_fabrication_method()
    c.set_uls_or_als()
    c.set_end_cap_pressure_included_in_stress()
    c.set_length_between_girder(l)
    c.set_panel_spacing(700)
    c.set_shell_geometry(r, t, l, total)
    c.set_shell_buckling_parmeters()
    return c


LOADS = dict(Nsd=-30000.0, Msd=4000.0, Tsd=500.0, Qsd=300.0, psd=-0.05)


def test_a10_forces_follow_a_later_shell_change():
    cyl = _cyl(t=20)
    cyl.set_forces(**LOADS)
    cyl.set_shell_geometry(2000, 10, 3000, 18000)
    reference = _cyl(t=10)
    reference.set_forces(**LOADS)
    assert cyl.get_buckling_results() == reference.get_buckling_results()
    # DNV-RP-C202 (2.2.2): sa = N/(2 pi r t)
    assert cyl._CylinderMain.sasd == pytest.approx(LOADS['Nsd'] * 1000 / (2 * math.pi * 2.0 * 0.010))


def test_a10_forces_follow_a_later_stiffener_change():
    def build(hw):
        c = _cyl('Longitudinal Stiffened shell')
        c.set_longitudinal_stiffener(hw=hw, tw=12, bf=90, tf=20, stf_type='T', spacing=700)
        c.set_forces(**LOADS)
        return c

    cyl = build(200)
    cyl.set_longitudinal_stiffener(hw=350, tw=12, bf=90, tf=20, stf_type='T', spacing=700)
    assert cyl.get_buckling_results() == build(350).get_buckling_results()
    area = 0.350 * 0.012 + 0.090 * 0.020
    assert cyl._CylinderMain.sasd == pytest.approx(
        LOADS['Nsd'] * 1000 / (2 * math.pi * 2.0 * (0.020 + area / 0.700)))


def test_a10_forces_before_geometry_and_stiffener():
    cyl = CylStru('Longitudinal Stiffened shell')
    cyl.set_forces(**LOADS)
    cyl.set_material(355, 210000, 1.15, 0.3)
    cyl.set_imperfection()
    cyl.set_fabrication_method()
    cyl.set_uls_or_als()
    cyl.set_end_cap_pressure_included_in_stress()
    cyl.set_length_between_girder(3000)
    cyl.set_shell_geometry(2000, 20, 3000, 18000)
    cyl.set_longitudinal_stiffener(hw=200, tw=12, bf=90, tf=20, stf_type='T', spacing=700)
    cyl.set_shell_buckling_parmeters()
    reference = _cyl('Longitudinal Stiffened shell')
    reference.set_longitudinal_stiffener(hw=200, tw=12, bf=90, tf=20, stf_type='T', spacing=700)
    reference.set_forces(**LOADS)
    assert cyl.get_buckling_results() == reference.get_buckling_results()


def test_a10_loads_set_directly_on_the_cylinder_object_are_newer():
    cyl = _cyl()
    cyl.set_forces(**LOADS)
    cyl._CylinderMain.sasd = -50e6
    cyl.set_shell_geometry(2000, 10, 3000, 18000)
    cyl.get_buckling_results()
    assert cyl._CylinderMain.sasd == -50e6


def test_a10_last_load_definition_wins():
    cyl = _cyl()
    cyl.set_forces(**LOADS)
    cyl.set_stresses(sasd=-50)
    cyl.set_shell_geometry(2000, 10, 3000, 18000)
    reference = _cyl(t=10)
    reference.set_stresses(sasd=-50)
    assert cyl.get_buckling_results() == reference.get_buckling_results()
    assert cyl._CylinderMain.sasd == pytest.approx(-50e6)


def _cone(t=20.0):
    c = CylStru('Unstiffened conical shell')
    c.set_material(355, 210000, 1.15, 0.3)
    c.set_imperfection()
    c.set_fabrication_method()
    c.set_uls_or_als()
    c.set_end_cap_pressure_included_in_stress()
    c.set_length_between_girder(4500)
    c.set_conical_shell_geometry(1500, 3000, 4500, t)
    c.set_shell_geometry(2000, t, 4500, 18000)
    c.set_shell_buckling_parmeters()
    return c


@pytest.mark.parametrize('load', [
    lambda c: c.set_forces(**LOADS),
    lambda c: c.set_conical_forces(-30000.0, 4000.0, 1000.0, 500.0, 300.0, 100.0, -0.05),
    lambda c: c.set_stresses(sasd=-60, smsd=20, tTsd=5, tQsd=5, psd=-0.05),
    lambda c: c.set_conical_stresses(sasd=-60, smsd=20, tTsd=5, tQsd=5, psd=-0.05, shsd=-4),
])
def test_a10_cone_loads_follow_a_later_thickness_change(load):
    cyl = _cone(20)
    load(cyl)
    cyl.set_conical_shell_geometry(1500, 3000, 4500, 10)
    cyl.set_shell_geometry(2000, 10, 4500, 18000)
    reference = _cone(10)
    load(reference)
    assert cyl.get_buckling_results() == reference.get_buckling_results()


def test_a10_cone_forces_before_geometry():
    cyl = CylStru('Unstiffened conical shell')
    cyl.set_forces(**LOADS)
    cyl.set_material(355, 210000, 1.15, 0.3)
    cyl.set_imperfection()
    cyl.set_fabrication_method()
    cyl.set_uls_or_als()
    cyl.set_end_cap_pressure_included_in_stress()
    cyl.set_length_between_girder(4500)
    cyl.set_conical_shell_geometry(1500, 3000, 4500, 20)
    cyl.set_shell_geometry(2000, 20, 4500, 18000)
    cyl.set_shell_buckling_parmeters()
    reference = _cone(20)
    reference.set_forces(**LOADS)
    assert cyl.get_buckling_results() == reference.get_buckling_results()


# ---------------------------------------------------------------- B8 invalid input

def _ready_flat():
    return _flat('Flat plate, stiffened with girder', method=RP)


@pytest.mark.parametrize('setter, name, value', [
    ('set_material', 'material_factor', 0), ('set_material', 'material_factor', -1.15),
    ('set_material', 'material_factor', NAN), ('set_material', 'mat_yield', 0),
    ('set_material', 'emodule', -210000), ('set_material', 'poisson', 0.5),
    ('set_material', 'poisson', -0.1), ('set_material', 'mat_yield', INF),
    ('set_plate_geometry', 'spacing', 0), ('set_plate_geometry', 'thickness', -12),
    ('set_plate_geometry', 'span', 0), ('set_plate_geometry', 'thickness', NAN),
    ('set_stresses', 'sigma_x1', NAN), ('set_stresses', 'tau_xy', INF), ('set_stresses', 'pressure', -0.1),
    ('set_stiffener', 'spacing', 0), ('set_stiffener', 'hw', NAN), ('set_stiffener', 'tw', -10),
    ('set_stiffener', 'bf', -1), ('set_girder', 'span', 0), ('set_girder', 'spacing', -700),
    ('set_girder', 'tf', INF),
    ('set_buckling_parameters', 'buckling_length_factor_stf', 0),
    ('set_buckling_parameters', 'buckling_length_factor_girder', -1),
    ('set_buckling_parameters', 'panel_length_Lp', NAN),
    ('set_buckling_parameters', 'load_factor_pressure', -1),
    ('set_buckling_parameters', 'load_factor_stresses', NAN),
    ('set_fixation_parameters', 'kpp', 0), ('set_fixation_parameters', 'km1', NAN),
])
def test_b8_flat_setters_reject_invalid_input(setter, name, value):
    with pytest.raises(ValueError, match=name):
        getattr(_ready_flat(), setter)(**{name: value})


def test_b8_negative_pressure_points_to_pressure_side():
    with pytest.raises(ValueError, match='pressure_side'):
        _ready_flat().set_stresses(pressure=-0.05)


def _ready_cyl(domain):
    c = _cyl(domain)
    if c._CylinderMain.LongStfObj is not None:
        c.set_longitudinal_stiffener()
    if c._CylinderMain.RingFrameObj is not None:
        c.set_ring_girder()
    return c


@pytest.mark.parametrize('setter, name, value', [
    ('set_material', 'material_factor', 0), ('set_material', 'poisson', 0.6),
    ('set_stresses', 'sasd', NAN), ('set_stresses', 'psd', INF),
    ('set_forces', 'Nsd', NAN), ('set_conical_forces', 'M2sd', INF), ('set_conical_stresses', 'shsd', NAN),
    ('set_shell_geometry', 'radius', 0), ('set_shell_geometry', 'thickness', -20),
    ('set_shell_geometry', 'distance_between_rings', 0), ('set_shell_geometry', 'tot_length_of_shell', -1),
    ('set_conical_shell_geometry', 'r1', 0), ('set_conical_shell_geometry', 'thickness', NAN),
    ('set_shell_buckling_parmeters', 'eff_buckling_length_factor', 0),
    ('set_shell_buckling_parmeters', 'eff_buckling_length_factor', -1),
    ('set_length_between_girder', 'val', -1), ('set_panel_spacing', 'val', NAN),
    ('set_imperfection', 'delta_0', NAN),
    ('set_longitudinal_stiffener', 'spacing', 0), ('set_ring_stiffener', 'spacing', -1),
    ('set_ring_girder', 'hw', NAN),
])
def test_b8_cylinder_setters_reject_invalid_input(setter, name, value):
    cyl = _ready_cyl('Ring Stiffened shell' if setter == 'set_ring_stiffener' else 'Orthogonally Stiffened shell')
    keywords = {name: value}
    if setter == 'set_shell_geometry':
        keywords = dict({'radius': 2000, 'thickness': 20, 'distance_between_rings': 3000}, **keywords)
    if setter == 'set_conical_shell_geometry':
        keywords = dict({'r1': 1000, 'r2': 2000, 'length': 3000, 'thickness': 20}, **keywords)
    with pytest.raises(ValueError, match=name):
        getattr(cyl, setter)(**keywords)


def test_b8_documented_zero_defaults_still_work():
    cyl = CylStru()
    cyl.set_panel_spacing()
    cyl.set_length_between_girder()
    cyl.set_shell_geometry(radius=2000, thickness=20, distance_between_rings=3000)
    assert cyl._CylinderMain.ShellObj.tot_cyl_length == pytest.approx(30.0)


# ---------------------------------------------------------------- B4 gamma_M with pressure

@pytest.mark.parametrize('domain', ['Flat plate, stiffened', 'Flat plate, unstiffened'])
def test_b4_pressure_is_not_scaled_by_gamma_m(domain):
    p = 0.2 if domain == 'Flat plate, stiffened' else 0.15
    result = _results(_flat(domain, p=p, x=150))
    # with gamma_M = 1 and yield fy/gamma_M the solver gives the design value directly
    design = _results(_flat(domain, p=p, x=150, fy=355 / 1.15, gm=1.0))
    assert design['available']
    for key in ('buckling', 'ultimate'):
        expected = max(result[key + ' UF raw'] * 1.15, design[key + ' UF raw'])
        assert result[key + ' UF'] == pytest.approx(expected, rel=1e-9)
    assert result['selected UF'] == result['ultimate UF']
    # raw keys keep their meaning: the solver result with the nominal yield stress
    nominal = _results(_flat(domain, p=p, x=150, gm=1.0))
    assert result['ultimate UF raw'] == nominal['ultimate UF raw']


def test_b4_refused_design_solve_makes_the_result_unavailable():
    design = _results(_flat(p=0.4, x=150, fy=355 / 1.15, gm=1.0))
    assert not design['available']
    result = _results(_flat(p=0.4, x=150))
    assert not result['available'] and result['valid prediction'] == 0
    assert result['ultimate UF'] == result['buckling UF'] == result['selected UF'] == INF
    assert design['error'] in result['error'] and 'fy/gamma_M' in result['error']


def test_b4_without_pressure_the_raw_factor_is_scaled():
    result = _results(_flat(x=150))
    assert result['ultimate UF'] == result['ultimate UF raw'] * 1.15
    assert result['buckling UF'] == result['buckling UF raw'] * 1.15


# ---------------------------------------------------------------- B6 plate bending under pressure

def test_b6_plate_lateral_pressure_check():
    s, t, span, p = 1000.0, 10.0, 3000.0, 0.15
    result = _results(_flat(s=s, t=t, span=span, x=1.0, p=p))
    # DNV-RP-C201 (5.1) with negligible in-plane stresses (psi_x = psi_y = 1 within 1e-4)
    resistance = 4.0 * 355.0 / 1.15 * (t / s) ** 2 * (1.0 + (s / span) ** 2)
    assert result['plate lateral pressure UF'] == pytest.approx(p / resistance, rel=1e-4)
    assert result['plate lateral pressure OK'] is False
    # separate check: not part of buckling/ultimate/selected UF
    assert result['selected UF'] == result['ultimate UF'] < result['plate lateral pressure UF']


def test_b6_no_pressure_and_yielded_plate():
    result = _results(_flat(x=100))
    assert result['plate lateral pressure UF'] == 0 and result['plate lateral pressure OK'] is True
    # von Mises stress above yield leaves no lateral pressure resistance (psi = 0)
    result = _results(_flat(x=400, p=0.01))
    assert result['plate lateral pressure UF'] == INF and result['plate lateral pressure OK'] is False


# ---------------------------------------------------------------- review round 1: omitted parameters keep their value

def _pressurised(method=SA, factor=2.0):
    panel = _flat(x=120, p=0.10, method=method)
    panel.set_buckling_parameters(load_factor_pressure=factor)
    return panel


def test_r1_switching_method_keeps_the_load_factors():
    panel = _pressurised()
    expected = _results(panel)
    panel.set_buckling_parameters(calculation_method=RP)
    panel.set_buckling_parameters(calculation_method=SA)
    assert panel._FlatStructure._lat_load_factor == 2.0
    assert _results(panel) == expected


@pytest.mark.parametrize('name, value, attribute, stored', [
    ('load_factor_pressure', 2.0, '_lat_load_factor', 2.0),
    ('load_factor_stresses', 1.3, '_stress_load_factor', 1.3),
    ('pressure_side', 'plate side', '_overpressure_side', 'plate side'),
    ('stf_dist_between_lateral_supp', 900.0, '_stf_dist_between_lateral_supp', 900.0),
    ('girder_dist_between_lateral_supp', 2000.0, '_girder_dist_between_lateral_supp', 2000.0),
    ('buckling_length_factor_stf', 1.5, '_buckling_length_factor_stf', 1.5),
    ('buckling_length_factor_girder', 1.4, '_buckling_length_factor_girder', 1.4),
    ('panel_length_Lp', 8000.0, '_panel_length_Lp', 8000.0),
    ('min_lat_press_adj_span', 0.02, '_min_lat_press_adj_span', 0.02),
    ('stiffened_plate_effective_aginst_sigy', False, '_stiffened_plate_effective_aginst_sigy',
     'All sigma y to girder'),
    ('fabrication_method_stiffener', 'cold formed', '_fab_method_stiffener', 'cold formed'),
    ('fabrication_method_girder', 'cold formed', '_fab_method_girder', 'cold formed'),
])
def test_r1_omitted_buckling_parameter_is_kept(name, value, attribute, stored):
    panel = _flat(method=RP)
    panel.set_buckling_parameters(**{name: value})
    panel.set_buckling_parameters()
    assert getattr(panel._FlatStructure, attribute) == stored


@pytest.mark.parametrize('name, attribute', [
    ('stf_dist_between_lateral_supp', '_stf_dist_between_lateral_supp'),
    ('buckling_length_factor_stf', '_buckling_length_factor_stf'),
    ('panel_length_Lp', '_panel_length_Lp'),
    ('min_lat_press_adj_span', '_min_lat_press_adj_span'),
])
def test_r1_explicit_none_restores_automatic(name, attribute):
    panel = _flat(method=RP)
    panel.set_buckling_parameters(**{name: 1.2})
    panel.set_buckling_parameters(**{name: None})
    assert getattr(panel._FlatStructure, attribute) is None


def test_r1_first_use_defaults_are_unchanged():
    flat = _flat(method=RP)._FlatStructure
    assert (flat._lat_load_factor, flat._stress_load_factor, flat._overpressure_side, flat._fab_method_stiffener,
            flat._fab_method_girder, flat._panel_length_Lp) == (1, 1, 'both sides', 'welded', 'welded', None)


def test_r1_puls_parameters_are_kept():
    panel = _flat()
    panel.set_puls_parameters(sp_or_up='UP', puls_boundary='GL', up_boundary='SCSC')
    panel.set_puls_parameters()
    plate = panel.Plate
    assert (plate.get_puls_sp_or_up(), plate.get_puls_boundary(), plate.get_puls_up_boundary()) == \
        ('UP', 'GL', 'SCSC')
    panel.set_puls_parameters(sp_or_up=None)  # None: automatic, from the calculation domain
    assert plate.get_puls_sp_or_up() == 'SP'


def test_r1_fixation_parameters_are_kept():
    panel = _flat()
    panel.set_fixation_parameters(kpp=0.5, km2=20)
    panel.set_fixation_parameters(kps=0.9)
    plate = panel.Plate
    assert (plate._plate_kpp, plate._stf_kps, plate._km1, plate._km2, plate._km3) == (0.5, 0.9, 12, 20, 12)


def test_r1_flat_material_is_kept():
    panel = _flat()
    panel.set_material(material_factor=1.3, poisson=0.29, emodule=200000, mat_yield=300)
    panel.set_material(mat_yield=420)
    for obj in (panel.Plate, panel.Stiffeners):
        assert (obj.mat_factor, obj.v, obj.E, obj.mat_yield) == (1.3, 0.29, 200000e6, 420e6)


def test_r1_cylinder_settings_are_kept():
    cyl = CylStru()
    cyl.set_material(material_factor=1.3, poisson=0.29, emodule=200000, mat_yield=300)
    cyl.set_material(mat_yield=420)
    cyl.set_imperfection(0.01)
    cyl.set_imperfection()
    cyl.set_fabrication_method(stiffener='Cold formed')
    cyl.set_fabrication_method(girder='Cold formed')
    cyl.set_uls_or_als('ALS')
    cyl.set_uls_or_als()
    with pytest.warns(UserWarning):
        cyl.set_end_cap_pressure_included_in_stress(True)
    cyl.set_end_cap_pressure_included_in_stress()
    cyl.set_shell_buckling_parmeters(2.0)
    cyl.set_shell_buckling_parmeters()
    main = cyl._CylinderMain
    assert (main.mat_factor, main.v, main.E, main.mat_yield) == (1.3, 0.29, 200000e6, 420e6)
    assert (main.delta0, main.fab_method_ring_stf, main.fab_method_ring_girder) == \
        (0.01, 'Cold formed', 'Cold formed')
    assert (main.uls_or_als, main.end_cap_pressure_included, main.ShellObj.k_factor) == ('ALS', True, 2.0)


def test_r1_cylinder_settings_first_use_defaults():
    cyl = CylStru()
    cyl.set_material()
    cyl.set_imperfection()
    cyl.set_fabrication_method()
    cyl.set_uls_or_als()
    cyl.set_end_cap_pressure_included_in_stress()
    cyl.set_shell_buckling_parmeters()
    main = cyl._CylinderMain
    assert (main.mat_factor, main.v, main.delta0, main.fab_method_ring_stf, main.fab_method_ring_girder,
            main.uls_or_als, main.end_cap_pressure_included, main.ShellObj.k_factor) == \
        (1.15, 0.3, 0.005, 'Fabricated', 'Fabricated', 'ULS', False, 1.0)


# ---------------------------------------------------------------- review round 1: None load factors

@pytest.mark.parametrize('method', [SA, RP])
@pytest.mark.parametrize('name', ['load_factor_pressure', 'load_factor_stresses'])
def test_r2_none_load_factor_means_one(name, method):
    panel = _flat(x=120, p=0.10, method=method)
    panel.set_buckling_parameters(**{name: 1.4})
    panel.set_buckling_parameters(**{name: None})
    result = _results(panel)
    assert result == _results(_flat(x=120, p=0.10, method=method))
    if method == SA:
        assert result['available'] and result['plate lateral pressure UF'] < INF


# ---------------------------------------------------------------- review round 1: call order

def _ordered(order, domain='Flat plate, stiffened with girder', method=RP, spacing=True):
    panel = FlatStru(domain)
    calls = dict(
        material=lambda: panel.set_material(355, 210000, 1.15, 0.3),
        geometry=lambda: panel.set_plate_geometry(700, 12, 3000),
        loads=lambda: panel.set_stresses(0.05, 80, 80, 30, 30, 10),
        stiffener=lambda: panel.set_stiffener(250, 10, 100, 15, 'T', **({'spacing': 700} if spacing else {})),
        girder=lambda: panel.set_girder(500, 15, 200, 25, 'T', span=9000),
        parameters=lambda: panel.set_buckling_parameters(calculation_method=method))
    for name in order:
        calls[name]()
    return panel


ORDERS = [('stiffener', 'girder', 'geometry', 'material', 'loads', 'parameters'),
          ('parameters', 'geometry', 'stiffener', 'girder', 'loads', 'material'),
          ('material', 'geometry', 'stiffener', 'girder', 'parameters', 'loads'),
          ('girder', 'loads', 'stiffener', 'material', 'parameters', 'geometry')]


@pytest.mark.parametrize('order', ORDERS)
@pytest.mark.parametrize('method', [SA, RP])
@pytest.mark.parametrize('spacing', [True, False])
def test_r3_flat_setters_work_in_any_order(order, method, spacing):
    reference = _ordered(('material', 'geometry', 'loads', 'stiffener', 'girder', 'parameters'), method=method)
    panel = _ordered(order, method=method, spacing=spacing)
    assert _results(panel) == _results(reference)
    panel.set_fixation_parameters()
    reference.set_fixation_parameters()
    assert panel.get_special_provisions_results() == reference.get_special_provisions_results()


@pytest.mark.parametrize('left_out, named', [
    ('material', 'set_material'), ('geometry', 'set_plate_geometry'), ('loads', 'set_stresses'),
    ('stiffener', 'set_stiffener'), ('girder', 'set_girder')])
def test_r3_missing_flat_input_is_named(left_out, named):
    order = [n for n in ('material', 'geometry', 'loads', 'stiffener', 'girder', 'parameters') if n != left_out]
    with pytest.raises(ValueError, match=named):
        _ordered(order).get_buckling_results()


def _ordered_cyl(order, domain):
    cyl = CylStru(domain)

    def stiffeners():
        main = cyl._CylinderMain
        if main.LongStfObj is not None:
            cyl.set_longitudinal_stiffener(200, 12, 90, 20, 'T', 700)
        if main.RingStfObj is not None:
            cyl.set_ring_stiffener(200, 12, 90, 20, 'T', 700)
        if main.RingFrameObj is not None:
            cyl.set_ring_girder(500, 15, 200, 25, 'T', 3000)

    def settings():
        cyl.set_imperfection()
        cyl.set_fabrication_method()
        cyl.set_uls_or_als()
        cyl.set_end_cap_pressure_included_in_stress()
        cyl.set_length_between_girder(3000)
        cyl.set_panel_spacing(700)
        cyl.set_shell_buckling_parmeters()

    calls = dict(material=lambda: cyl.set_material(355, 210000, 1.15, 0.3),
                 geometry=lambda: cyl.set_shell_geometry(2000, 20, 3000, 18000),
                 loads=lambda: cyl.set_forces(**LOADS), stiffeners=stiffeners, settings=settings)
    for name in order:
        calls[name]()
    return cyl


CYL_DOMAINS = ['Longitudinal Stiffened shell', 'Ring Stiffened shell', 'Orthogonally Stiffened shell']


@pytest.mark.parametrize('domain', CYL_DOMAINS)
def test_r3_cylinder_stiffeners_before_shell_geometry(domain):
    cyl = _ordered_cyl(('stiffeners', 'loads', 'settings', 'material', 'geometry'), domain)
    reference = _ordered_cyl(('material', 'geometry', 'stiffeners', 'loads', 'settings'), domain)
    assert cyl.get_buckling_results() == reference.get_buckling_results()


@pytest.mark.parametrize('domain, left_out, named', [
    ('Longitudinal Stiffened shell', 'material', 'set_material'),
    ('Longitudinal Stiffened shell', 'geometry', 'set_shell_geometry'),
    ('Longitudinal Stiffened shell', 'loads', 'set_stresses or set_forces'),
    ('Longitudinal Stiffened shell', 'stiffeners', 'set_longitudinal_stiffener'),
    ('Ring Stiffened shell', 'stiffeners', 'set_ring_stiffener'),
    ('Orthogonally Stiffened shell', 'stiffeners', 'set_ring_girder'),
])
def test_r3_missing_cylinder_input_is_named(domain, left_out, named):
    order = [n for n in ('material', 'geometry', 'stiffeners', 'loads', 'settings') if n != left_out]
    with pytest.raises(ValueError, match=named):
        _ordered_cyl(order, domain).get_buckling_results()


# ---------------------------------------------------------------- review round 1: stiffener section .t in mm

@pytest.mark.parametrize('order', [('material', 'geometry', 'stiffeners', 'loads', 'settings'),
                                   ('stiffeners', 'material', 'geometry', 'loads', 'settings')])
def test_r4_cylinder_stiffener_plate_thickness_is_in_mm(order):
    for domain in CYL_DOMAINS:
        cyl = _ordered_cyl(order, domain)
        cyl.get_buckling_results()
        main = cyl._CylinderMain
        for obj in (main.LongStfObj, main.RingStfObj, main.RingFrameObj):
            if obj is not None:
                assert obj.t == pytest.approx(20)


# ---------------------------------------------------------------- review round 2: ring pitch

def _ringed(domain, setter, pitch):
    cyl = _cyl(domain, r=5000)
    if cyl._CylinderMain.LongStfObj is not None:
        cyl.set_longitudinal_stiffener(200, 12, 90, 20, 'T', 700)
    getattr(cyl, setter)(200, 12, 0, 0, 'FB', **pitch)
    cyl.set_forces(Nsd=-10000, psd=-0.05)
    return cyl


RINGS = [('Ring Stiffened shell', 'set_ring_stiffener'), ('Orthogonally Stiffened shell', 'set_ring_girder')]


@pytest.mark.parametrize('domain, setter', RINGS)
def test_r5_differing_ring_pitch_warns_and_keeps_the_result(domain, setter):
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        expected = _ringed(domain, setter, {}).get_buckling_results()
        assert _ringed(domain, setter, {'spacing': 3000}).get_buckling_results() == expected
    cyl = _ringed(domain, setter, {'spacing': 680})
    with pytest.warns(UserWarning, match=r'680.*3000.*3000') as record:
        assert cyl.get_buckling_results() == expected
    assert len([w for w in record if issubclass(w.category, UserWarning)]) == 1


# ---------------------------------------------------------------- review round 2: explicit None

def test_r6_explicit_none_restores_the_automatic_girder_span():
    panel = _flat('Flat plate, stiffened with girder', method=RP)
    panel.set_girder(span=6000)
    panel.set_girder()
    assert panel.Girder.girder_lg == 6
    with pytest.warns(UserWarning, match='10 m placeholder'):
        panel.set_girder(span=None)
    assert panel.Girder.girder_lg == 10
    with pytest.warns(UserWarning, match='10 m placeholder'):
        panel.set_girder()
    assert panel.Girder.girder_lg == 10


@pytest.mark.parametrize('setter, name', [('set_buckling_parameters', 'stiffener_support'),
                                          ('set_buckling_parameters', 'girder_support'),
                                          ('set_puls_parameters', 'stiffener_end')])
def test_r6_explicit_none_support_is_not_read_as_omitted(setter, name):
    panel = _flat()
    with pytest.raises(AssertionError, match=name):
        getattr(panel, setter)(**{name: None})


@pytest.mark.parametrize('setter, name', [
    ('flat.set_stresses', n) for n in ('pressure', 'sigma_x1', 'sigma_x2', 'sigma_y1', 'sigma_y2', 'tau_xy')] + [
    ('cyl.set_stresses', n) for n in ('sasd', 'smsd', 'tTsd', 'tQsd', 'psd', 'shsd')] + [
    ('cyl.set_forces', n) for n in ('Nsd', 'Msd', 'Tsd', 'Qsd', 'psd')] + [
    ('cone.set_conical_forces', n) for n in ('Nsd', 'M1sd', 'M2sd', 'Tsd', 'Q1sd', 'Q2sd', 'psd')] + [
    ('cone.set_conical_stresses', n) for n in ('sasd', 'smsd', 'tTsd', 'tQsd', 'psd', 'shsd')])
def test_r7_none_load_is_rejected(setter, name):
    kind, method = setter.split('.')
    target = {'flat': _flat, 'cyl': _cyl, 'cone': _cone}[kind]()
    with pytest.raises(ValueError, match=name):
        getattr(target, method)(**{name: None})


def test_r8_shell_resize_updates_the_section_thickness_at_once():
    cyl = _cyl('Longitudinal Stiffened shell')
    cyl.set_longitudinal_stiffener()
    cyl.set_shell_geometry(2000, 10, 3000, 18000)
    assert cyl._CylinderMain.LongStfObj.t == pytest.approx(10)


# ---------------------------------------------------------------- review round 3

def test_r7_ring_pitch_warning_stays_while_an_excluded_ring_is_checked():
    cyl = _ringed('Ring Stiffened shell', 'set_ring_stiffener', {'spacing': 680})
    with pytest.warns(UserWarning, match='distance_between_rings'):
        expected = cyl.get_buckling_results()
    cyl.set_exclude_ring_stiffener(True)
    with pytest.warns(UserWarning, match='distance_between_rings'):
        assert cyl.get_buckling_results() == expected


def test_r7_omitted_longitudinal_stiffener_spacing_is_announced():
    '''A 1600 mm wide panel passes with the default 680 mm; the user must be told which spacing was used.'''
    def panel(**spacing):
        cyl = _cyl('Longitudinal Stiffened panel')
        cyl.set_panel_spacing(1600)
        cyl.set_longitudinal_stiffener(200, 12, 90, 20, 'T', **spacing)
        cyl.set_stresses(sasd=-220, psd=-0.05)
        return cyl.get_buckling_results()
    with pytest.warns(UserWarning, match='set_longitudinal_stiffener.*spacing.*680 mm'):
        omitted = panel()
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        assert panel(spacing=680) == omitted
        assert panel(spacing=1600) != omitted
